"""Jobs: one run of a project's DQL over its dataset, in a background thread.

Rows stream in from Hugging Face. Kept rows stream out: when the project names an output dataset on the
Hub, every 1,000 kept rows go up as one Parquet shard while the run goes on, straight from memory, so the
results never pile up on this server. Without an output dataset, up to 5,000 kept rows are kept here, to
download or push to the Hub later.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
import traceback
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

import db
import dql
from config import CHUNK, JOBS_DIR, LOCAL_RESULT_ROWS, SHARD_ROWS
from data_io import normalise, stream_rows, to_json_row
from decision import REGISTRY
from engine import Runner

_running: dict[str, "Job"] = {}

# One run at a time: the machine has one GPU, and runs share it badly. Later runs wait their turn, first come first served.
_turn = threading.Condition()
_line: list[str] = []          # runs waiting, in order
_active: list[str] = []        # the run going now (at most one)


def queue_info(jid: str) -> dict | None:
    """For a waiting run: its place in line (1 = next) and about how long until it starts, in seconds."""
    with _turn:
        if jid not in _line:
            return None
        ahead = _active + _line[:_line.index(jid)]
    wait = 0.0
    for a in ahead:
        j = db.one("SELECT j.rows_total, j.rows_done, j.started, j.timeline, p.source FROM jobs j JOIN projects p ON p.id = j.project_id "
                   "WHERE j.id = ?", (a,)) or {}
        total, done = j.get("rows_total") or 0, j.get("rows_done") or 0
        rate = done / max(1.0, time.time() - (j.get("started") or time.time())) if done and a in _active else 0
        rate = rate or _recent_rate()
        left = max(0, total - done) / rate if rate else 0
        # a project that stops its runs after a set time is waited on for that long at most
        try:
            limit = (json.loads(j["source"]) if isinstance(j.get("source"), str) else j.get("source") or {}).get("max_seconds")
        except ValueError:
            limit = None
        if limit:   # counted from the end of calibration, which takes about 20 minutes
            tl = j.get("timeline") or []
            tl = json.loads(tl) if isinstance(tl, str) else tl
            since = next((p["t"] for p in tl if p.get("calibrated")), None) if a in _active else None
            left = min(left, max(0, limit - (time.time() - since)) if since else 1200 + limit)
        wait += left
    return {"position": _line.index(jid) + 1 if jid in _line else 1, "wait_seconds": int(wait)}


def _recent_rate() -> float:
    """Rows a second of the last finished runs, to guess how long a waiting run will take."""
    rs = db.q("SELECT rows_done, started, finished FROM jobs WHERE status = 'done' AND started AND finished "
              "AND rows_done > 0 ORDER BY finished DESC LIMIT 5")
    rates = [r["rows_done"] / max(1.0, r["finished"] - r["started"]) for r in rs]
    return sum(rates) / len(rates) if rates else 5.0
PREVIEW_ROWS = 300
FACT_CHUNK = 16
MAX_RESUMES = 100          # a run that keeps stopping the server is left interrupted after this many restarts


def job_dir(jid: str) -> Path:
    d = JOBS_DIR / jid
    d.mkdir(parents=True, exist_ok=True)
    return d


def output_path(jid: str) -> Path:
    return job_dir(jid) / "output.parquet"


class Job(threading.Thread):
    def __init__(self, job: dict, project: dict):
        super().__init__(daemon=True)
        self.job, self.project = job, project
        self.cancelled = False
        self.loop: asyncio.AbstractEventLoop | None = None
        self.task: asyncio.Task | None = None
        self.out: Output | None = None
        self.preview: list = []

    def stop(self):
        """Stop now, also in the middle of a batch: the rows already finished are kept."""
        self.cancelled = True
        if self.loop and self.task:
            self.loop.call_soon_threadsafe(self.task.cancel)

    def run(self):
        jid = self.job["id"]
        with _turn:
            _line.append(jid)
            while not self.cancelled and (_active or _line[0] != jid):
                _turn.wait(1)
            _line.remove(jid)
            if self.cancelled:
                db.update("jobs", jid, status="cancelled", finished=time.time())
                _running.pop(jid, None)
                _turn.notify_all()
                return
            _active.append(jid)
        self.loop = asyncio.new_event_loop()
        try:
            self.task = self.loop.create_task(self.main())
            self.loop.run_until_complete(self.task)
        except asyncio.CancelledError:
            try:
                (job_dir(jid) / "preview.json").write_text(json.dumps(self.preview))
                if self.out:
                    self.loop.run_until_complete(self.out.close())
            except Exception:
                traceback.print_exc()
            db.update("jobs", jid, status="cancelled", finished=time.time(), **(self.out.fields() if self.out else {}))
        except Exception as e:
            traceback.print_exc()
            db.update("jobs", jid, status="failed", error=str(e)[:2000], finished=time.time())
        finally:
            self.loop.close()
            REGISTRY.flush()
            _running.pop(jid, None)
            with _turn:
                if jid in _active:
                    _active.remove(jid)
                _turn.notify_all()

    async def main(self):
        jid, pid, aid = self.job["id"], self.project["id"], self.project["account_id"]
        prog = dql.parse(self.job["dql"])
        runner = Runner(prog, self.project["schema"], pid, batch_api=self.job["mode"] == "batch")
        total = self.job["rows_total"] or self.project["rows"]
        # a run the server stopped picks up after the last batch it finished
        done, kept = self.job.get("rows_done") or 0, self.job.get("kept") or 0
        resumed = done > 0
        started = (self.job.get("started") if resumed else None) or time.time()
        db.update("jobs", jid, status="running", program=prog.to_json(),
                  **({} if resumed else {"started": started}))
        vec = job_dir(jid) / "dedup.f16"
        if not resumed:
            vec.unlink(missing_ok=True)
        runner.start_dedup(vec, kept)
        out = Output(jid, self.project, resume_at=(self.job.get("shards") or 0) if resumed else None)
        self.out = out
        preview, timeline = self.preview, []
        if resumed:
            timeline = self.job.get("timeline") or []
            try:
                preview.extend(json.loads((job_dir(jid) / "preview.json").read_text()))
            except (OSError, ValueError):
                pass
            s = self.job.get("stats") or {}
            for k in ("rows_in", "kept", "dropped", "model_decisions", "gemini_decisions", "audits", "audit_agree", "duplicates"):
                setattr(runner.c, k, s.get(k) or 0)
        out_schema = runner.output_schema()
        last = {k: 0 for k in ("model", "gemini", "req", "tin", "tout", "cost", "akp")}
        # fact checks take seconds a row: smaller steps, so progress (and a restart) loses little
        slow = any(n["type"] == "factual" for n in (dql.walk(prog.filter) if prog.filter else [])) \
            or any(d["value"]["type"] == "factual" for d in prog.derives)
        chunks = stream_rows(self.project["source"], self.project.get("hf_token"), total, FACT_CHUNK if slow else CHUNK, skip=done)
        last.update(m=runner.c.model_decisions, g=runner.c.gemini_decisions)
        counts = {"done": done, "kept": kept}

        async def emit(chunk: list[dict], st: dict, i: int):
            """Stage two of a batch: its new columns, then its rows written out and its progress recorded, in order."""
            results = await runner.finish(st)
            kept_rows = [r["row"] for r in results if r["keep"]]
            await out.add(kept_rows)
            counts["done"] += len(chunk)
            counts["kept"] += len(kept_rows)
            for row, res in zip(chunk, results):
                if len(preview) >= PREVIEW_ROWS:
                    break
                preview.append({"input": to_json_row(row, self.project["schema"]), "keep": res["keep"],
                                "output": to_json_row(res["row"], out_schema) if res["row"] else None,
                                "why": {k: [v[0] if not isinstance(v[0], (dict, bytes)) else None, "rule" if v[1] == "rule" else "decided"]
                                        for k, v in res["why"].items()}})
            dm, dg = runner.c.model_decisions - last["m"], runner.c.gemini_decisions - last["g"]
            timeline.append({"rows": counts["done"], "t": round(time.time(), 1), "model": dm, "gemini": dg,
                             "gemini_share": round(dg / (dm + dg), 4) if dm + dg else None, "kept": counts["kept"]})
            # the batch where calibration ended: most of the last batches' answers came from the rules' own models
            if counts["done"] >= 256 and not any(p.get("calibrated") for p in timeline):
                tail = timeline[-3:]
                slow_n, fast_n = sum(p.get("gemini", 0) for p in tail), sum(p.get("model", 0) for p in tail)
                if slow_n <= 0.3 * max(1, slow_n + fast_n):
                    timeline[-1]["calibrated"] = True
            u = runner.teacher.usage
            db.add_usage(aid, pid, rows_in=len(chunk), kept=len(kept_rows), dropped=len(chunk) - len(kept_rows),
                         model_decisions=dm, gemini_decisions=dg,
                         gemini_requests=u.requests - last["req"], tokens_in=u.tokens_in - last["tin"],
                         tokens_out=u.tokens_out - last["tout"], cost=u.cost - last["cost"],
                         akp_checks=u.akp_checks - last["akp"])
            last.update(req=u.requests, tin=u.tokens_in, tout=u.tokens_out, cost=u.cost, akp=u.akp_checks,
                        m=runner.c.model_decisions, g=runner.c.gemini_decisions)
            out.save_buffer()
            db.update("jobs", jid, rows_done=counts["done"], kept=counts["kept"], timeline=timeline,
                      stats=self.stats(runner), **out.fields())
            if i % 4 == 0:
                (job_dir(jid) / "preview.json").write_text(json.dumps(preview))
                REGISTRY.flush(wait=0)

        # two stages: while stage two makes the new columns of one batch, stage one is
        # already filtering the next. Batches still finish, and are written, in order.
        pending: asyncio.Task | None = None
        i = -1
        try:
            while True:
                chunk = await asyncio.to_thread(next, chunks, None)
                if chunk is None:
                    break
                i += 1
                if self.cancelled:
                    if pending:
                        await pending
                    await out.close()
                    db.update("jobs", jid, status="cancelled", finished=time.time(), **out.fields())
                    return
                if self.over_budget():
                    if pending:
                        await pending
                    (job_dir(jid) / "preview.json").write_text(json.dumps(preview))
                    await out.close()
                    db.update("jobs", jid, status="done", finished=time.time(), stats=self.stats(runner), **out.fields(),
                              error="Stopped early: this guest account reached today's limit.")
                    return
                # a project may set how long its runs go at most (source.max_seconds), counted from the end of
                # calibration; the run stops there, done
                limit = (self.project.get("source") or {}).get("max_seconds")
                since = next((p["t"] for p in timeline if p.get("calibrated")), None)
                if limit and since and time.time() - since >= limit:
                    if pending:
                        await pending
                    (job_dir(jid) / "preview.json").write_text(json.dumps(preview))
                    await out.close()
                    db.update("jobs", jid, status="done", finished=time.time(), stats=self.stats(runner), **out.fields(),
                              rows_total=counts["done"],
                              error=f"Stopped {limit / 3600:g} hours after calibration, as set for this project: "
                                    f"{counts['done']:,} rows processed.")
                    return
                st = await runner.select(chunk)
                if pending:
                    await pending
                pending = asyncio.ensure_future(emit(chunk, st, i))
            if pending:
                await pending
        finally:
            if pending and not pending.done():
                pending.cancel()
        done = counts["done"]
        (job_dir(jid) / "preview.json").write_text(json.dumps(preview))
        await out.close()
        note = None
        if out.truncated:
            note = (f"Only the first {LOCAL_RESULT_ROWS:,} kept rows are stored on this server. Name an output dataset "
                    "on Hugging Face in the project's settings to keep every row.")
        db.update("jobs", jid, status="done", finished=time.time(), stats=self.stats(runner), error=note,
                  rows_total=done, **out.fields())

    def over_budget(self) -> bool:
        from config import JUDGE_DAILY_ROWS, JUDGE_DAILY_USD, JUDGE_POOL_DAILY_USD
        acc = db.one("SELECT role FROM accounts WHERE id = ?", (self.project["account_id"],)) or {}
        if acc.get("role") != "judge":
            return False
        if (self.project.get("source") or {}).get("no_limits"):
            return False   # a project the owner set up without the guest limits
        return (db.rows_today(self.project["account_id"]) >= JUDGE_DAILY_ROWS
                or db.spent_today(self.project["account_id"]) >= JUDGE_DAILY_USD
                or db.spent_today(role="judge") >= JUDGE_POOL_DAILY_USD)

    @staticmethod
    def stats(runner: Runner) -> dict:
        u = runner.teacher.usage
        c = runner.c
        concepts = []
        for nid, s in runner.per_concept.items():
            m = runner.concepts[nid].model
            concepts.append({**s, "node_id": nid, "status": m.status() if m else "gemini only",
                             "agreement": m.agreement() if m else None, "labels_seen": m.n_labels if m else 0})
        total = c.model_decisions + c.gemini_decisions
        return {"rows_in": c.rows_in, "kept": c.kept, "dropped": c.dropped, "model_decisions": c.model_decisions,
                "gemini_decisions": c.gemini_decisions, "model_share": round(c.model_decisions / total, 4) if total else 0,
                "audits": c.audits, "audit_agree": c.audit_agree, "gemini_requests": u.requests,
                "tokens_in": u.tokens_in, "tokens_out": u.tokens_out, "cost": round(u.cost, 5),
                "akp_checks": u.akp_checks, "akp_skipped": u.akp_skipped, "duplicates": c.duplicates, "concepts": concepts}


class Output:
    """Where kept rows go: Parquet shards uploaded to the project's Hugging Face dataset as the run goes,
    or, without one, a capped local copy."""

    def __init__(self, jid: str, project: dict, resume_at: int | None = None):
        self.jid = jid
        self.repo = (project.get("hf_repo") or "").strip() or None
        self.token = project.get("hf_token")
        self.private = bool(project.get("hf_private", 1))
        self.buf: list[dict] = []
        self.shards = 0
        self.local = 0
        self.truncated = False
        self.pending: asyncio.Task | None = None
        self.url = f"https://huggingface.co/datasets/{self.repo}" if self.repo else None
        self.api = None
        if self.repo:
            if not self.token:
                raise ValueError("The project sends results to Hugging Face but has no token. Add one with write access in Settings.")
            from huggingface_hub import HfApi
            self.api = HfApi(token=self.token)
            self.api.create_repo(self.repo, repo_type="dataset", private=self.private, exist_ok=True)
        parts = job_dir(jid) / "parts"
        parts.mkdir(exist_ok=True)
        if resume_at is not None:   # resuming: what was written after the last recorded batch is written again
            self.shards = resume_at
            for f in parts.glob("*.parquet"):
                if int(f.stem) >= resume_at:
                    f.unlink()
            self.local = sum(pq.ParquetFile(f).metadata.num_rows for f in parts.glob("*.parquet"))
            if self.repo and self.buffer_file.exists():
                self.buf = pq.read_table(self.buffer_file).to_pylist()
        elif self.buffer_file.exists():
            self.buffer_file.unlink()

    @property
    def buffer_file(self) -> Path:
        return job_dir(self.jid) / "buffer.parquet"

    def save_buffer(self):
        """Kept rows not yet sent to the Hub, on disk, so a restarted run still sends them."""
        if not self.repo:
            return
        if self.buf:
            pq.write_table(pa.Table.from_pylist(self.buf), self.buffer_file)
        elif self.buffer_file.exists():
            self.buffer_file.unlink()

    def fields(self) -> dict:
        return {"hf_url": self.url, "shards": self.shards}

    async def add(self, rows: list[dict]):
        if not rows:
            return
        rows = [{k: normalise(v) for k, v in r.items()} for r in rows]
        if self.repo:
            self.buf.extend(rows)
            while len(self.buf) >= SHARD_ROWS:
                await self._ship(self.buf[:SHARD_ROWS])
                self.buf = self.buf[SHARD_ROWS:]
            return
        room = LOCAL_RESULT_ROWS - self.local
        if room <= 0:
            self.truncated = True
            return
        if len(rows) > room:
            rows, self.truncated = rows[:room], True
        pq.write_table(pa.Table.from_pylist(rows), job_dir(self.jid) / "parts" / f"{self.shards:06d}.parquet")
        self.shards += 1
        self.local += len(rows)

    async def _ship(self, rows: list[dict]):
        if self.pending:
            await self.pending
        n = self.shards
        self.shards += 1
        sink = pa.BufferOutputStream()
        pq.write_table(pa.Table.from_pylist(rows), sink)
        data = sink.getvalue().to_pybytes()
        self.pending = asyncio.create_task(asyncio.to_thread(
            self.api.upload_file, path_or_fileobj=data, path_in_repo=f"data/{self.jid}/part-{n:05d}.parquet",
            repo_id=self.repo, repo_type="dataset", commit_message=f"VectorRelay run {self.jid}: shard {n}"))

    async def close(self):
        if self.repo and self.buf:
            await self._ship(self.buf)
            self.buf = []
        if self.pending:
            await self.pending
            self.pending = None
        if self.buffer_file.exists():
            self.buffer_file.unlink()
        if not self.repo:
            merge_parts(self.jid)


def merge_parts(jid: str):
    parts = sorted((job_dir(jid) / "parts").glob("*.parquet"))
    out = output_path(jid)
    if not parts:
        pq.write_table(pa.table({}), out)
        return
    tables = [pq.read_table(p) for p in parts]
    pq.write_table(pa.concat_tables(tables, promote_options="permissive"), out)


def read_output(jid: str, offset: int, limit: int) -> list[dict]:
    """Kept rows of a job, also while it is still running."""
    out = output_path(jid)
    files = [out] if out.exists() else sorted((job_dir(jid) / "parts").glob("*.parquet"))
    rows, seen = [], 0
    for f in files:
        n = pq.ParquetFile(f).metadata.num_rows
        if seen + n <= offset:
            seen += n
            continue
        t = pq.read_table(f).to_pylist()
        start = max(0, offset - seen)
        rows.extend(t[start:])
        seen += n
        if len(rows) >= limit:
            break
    return rows[:limit]


def start(job: dict, project: dict) -> Job:
    j = Job(job, project)
    _running[job["id"]] = j
    j.start()
    return j


def resume(jid: str) -> bool:
    """Start an interrupted run again by hand, where it left off."""
    if jid in _running:
        return False
    j = db.one("SELECT * FROM jobs WHERE id = ?", (jid,))
    p = db.one("SELECT * FROM projects WHERE id = ?", (j["project_id"],)) if j else None
    if not j or not p or j["status"] != "interrupted":
        return False
    db.update("jobs", jid, status="queued", error=None, finished=None, resumes=1)
    start({**j, "status": "queued", "resumes": 1}, p)
    return True


def cancel(jid: str) -> bool:
    j = _running.get(jid)
    if j:
        j.stop()
        return True
    return False


def push_to_hub(jid: str, repo: str, token: str, private: bool = True) -> str:
    """Upload a run's locally kept rows (a run without an output dataset) to the Hub."""
    from datasets import Dataset
    out = output_path(jid)
    if not out.exists():
        merge_parts(jid)
    ds = Dataset.from_parquet(str(out))
    ds.push_to_hub(repo, token=token, private=private)
    return f"https://huggingface.co/datasets/{repo}"


def recover():
    """Runs the server stopped (a restart, a crash) start again where they left off, including runs of the
    last week left interrupted before runs could resume."""
    week = time.time() - 7 * 86400
    for j in db.q("SELECT * FROM jobs WHERE status IN ('queued', 'running') OR (status = 'interrupted' AND resumes = 0 "
                  "AND created > ?) ORDER BY created", (week,)):
        p = db.one("SELECT * FROM projects WHERE id = ?", (j["project_id"],))
        if not p or (j.get("resumes") or 0) >= MAX_RESUMES:
            db.update("jobs", j["id"], status="interrupted", finished=time.time())
            continue
        db.update("jobs", j["id"], resumes=(j.get("resumes") or 0) + 1)
        print(f"resuming job {j['id']} at row {j.get('rows_done') or 0}", flush=True)
        start({**j, "resumes": (j.get("resumes") or 0) + 1}, p)
