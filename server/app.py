"""VectorRelay's HTTP API and website."""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import io
import json
import re
import secrets
import threading
import time
from collections import defaultdict, deque

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config
import db
import dql
import jobs
from compiler import compile_constitution
from data_io import from_json_row, hf_check, infer_schema, inspect_hf, label_names, read_rows, sample_path, to_json_row, write_rows
from decision import REGISTRY
from engine import Runner

app = FastAPI(title="VectorRelay", version="0.1.0", docs_url="/api/docs", openapi_url="/api/openapi.json")
SESSION = config.session_secret()
COOKIE = "vr_session"
SESSION_DAYS = 14


@app.on_event("startup")
def _cap_gpu():
    import local_llm
    local_llm.cap_memory()


@app.on_event("startup")
def _startup():
    # only when the server starts, never on a plain import
    jobs.recover()
    import seed
    seed.prepare()


# ---------------------------------------------------------------- auth
def sign(account_id: str) -> str:
    ts = str(int(time.time()))
    mac = hmac.new(SESSION, f"{account_id}.{ts}".encode(), hashlib.sha256).hexdigest()
    return f"{account_id}.{ts}.{mac}"


def unsign(token: str) -> str | None:
    try:
        aid, ts, mac = token.split(".")
    except (AttributeError, ValueError):
        return None
    good = hmac.new(SESSION, f"{aid}.{ts}".encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(good, mac) or time.time() - int(ts) > SESSION_DAYS * 86400:
        return None
    return aid


def key_hash(k: str) -> str:
    return hashlib.sha256(k.encode()).hexdigest()


def account_from(token: str | None, auth: str | None) -> dict | None:
    if auth and auth.lower().startswith("bearer "):
        k = auth.split(" ", 1)[1].strip()
        row = db.one("SELECT * FROM api_keys WHERE hash = ?", (key_hash(k),))
        if row:
            db.run("UPDATE api_keys SET last_used = ? WHERE id = ?", (time.time(), row["id"]))
            return db.one("SELECT * FROM accounts WHERE id = ?", (row["account_id"],))
        return None
    aid = unsign(token) if token else None
    return db.one("SELECT * FROM accounts WHERE id = ?", (aid,)) if aid else None


def account(request: Request) -> dict:
    a = account_from(request.cookies.get(COOKIE), request.headers.get("authorization"))
    if not a:
        raise HTTPException(401, "Sign in first, or send an API key as a Bearer token.")
    return a


_attempts: dict[str, deque] = defaultdict(deque)


def throttle(request: Request, limit: int = 10, window: int = 300):
    ip = request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "?")
    q = _attempts[ip]
    now = time.time()
    while q and now - q[0] > window:
        q.popleft()
    if len(q) >= limit:
        raise HTTPException(429, "Too many attempts. Try again in a few minutes.")
    q.append(now)


class Login(BaseModel):
    email: str
    password: str
    name: str | None = None


@app.post("/api/auth/login")
def login(body: Login, request: Request):
    throttle(request)
    owner_pw, judge_pw = config.secret("VECTOR_RELAY_PASSWORD"), config.secret("VECTOR_RELAY_JUDGE_PASSWORD")
    if not owner_pw and not judge_pw:
        raise HTTPException(503, "Sign-in is not set up on this server.")
    pw = body.password.encode()
    if owner_pw and hmac.compare_digest(pw, owner_pw.encode()):
        role = "owner"
    elif judge_pw and hmac.compare_digest(pw, judge_pw.encode()):
        role = "judge"
    else:
        raise HTTPException(401, "That access password is not right.")
    email = body.email.strip().lower()
    if "@" not in email or len(email) > 200:
        raise HTTPException(400, "Enter an email address.")
    a = db.one("SELECT * FROM accounts WHERE email = ?", (email,))
    if not a:
        db.insert("accounts", id=db.new_id("acc"), email=email, name=(body.name or email.split("@")[0])[:80],
                  created=time.time(), role=role)
        a = db.one("SELECT * FROM accounts WHERE email = ?", (email,))
        import seed
        seed.give_starter_projects(a)
    elif a.get("role") != role:
        raise HTTPException(401, "That access password is not right for this account.")
    resp = JSONResponse({"account": a})
    resp.set_cookie(COOKIE, sign(a["id"]), max_age=SESSION_DAYS * 86400, httponly=True, samesite="lax",
                    secure=request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https")
    return resp


@app.post("/api/auth/logout")
def logout():
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(COOKIE)
    return resp


@app.get("/api/auth/me")
def me(a: dict = Depends(account)):
    return {"account": a}


# ---------------------------------------------------------------- API keys
class NewKey(BaseModel):
    name: str = "default"


@app.get("/api/keys")
def list_keys(a: dict = Depends(account)):
    return {"keys": db.q("SELECT id, name, prefix, created, last_used FROM api_keys WHERE account_id = ? ORDER BY created DESC", (a["id"],))}


@app.post("/api/keys")
def create_key(body: NewKey, a: dict = Depends(account)):
    k = "vr_" + secrets.token_urlsafe(30)
    db.insert("api_keys", id=db.new_id("key"), account_id=a["id"], name=body.name[:60], prefix=k[:9],
              hash=key_hash(k), created=time.time())
    return {"key": k, "note": "Shown once. Store it somewhere safe."}


@app.delete("/api/keys/{kid}")
def delete_key(kid: str, a: dict = Depends(account)):
    db.run("DELETE FROM api_keys WHERE id = ? AND account_id = ?", (kid, a["id"]))
    return {"ok": True}


# ---------------------------------------------------------------- projects
def check_budget(a: dict):
    """Judge accounts stop calling Gemini once they reach their daily limit."""
    if a.get("role") != "judge":
        return
    if db.rows_today(a["id"]) >= config.JUDGE_DAILY_ROWS or db.spent_today(a["id"]) >= config.JUDGE_DAILY_USD or db.spent_today(role="judge") >= config.JUDGE_POOL_DAILY_USD:
        raise HTTPException(429, "This guest account has reached today's limit. It resets at midnight UTC.")


def row_cap(a: dict) -> int:
    return min(config.MAX_ROWS, config.JUDGE_MAX_ROWS) if a.get("role") == "judge" else config.MAX_ROWS


def too_many(a: dict) -> str:
    return f"A project can process at most {row_cap(a):,} rows on this server."


def own_project(pid: str, a: dict) -> dict:
    p = db.one("SELECT * FROM projects WHERE id = ? AND account_id = ?", (pid, a["id"]))
    if not p:
        raise HTTPException(404, "No such project.")
    return p


def public_project(p: dict) -> dict:
    p = dict(p)
    p["hf_token_set"] = bool(p.pop("hf_token", None))
    p["hf_private"] = bool(p.get("hf_private", 1))
    return p


@app.get("/api/projects")
def projects(a: dict = Depends(account)):
    rows = db.q("SELECT * FROM projects WHERE account_id = ? ORDER BY updated DESC", (a["id"],))
    use = {u["project_id"]: u for u in db.q(
        "SELECT project_id, SUM(rows_in) AS rows_in, SUM(kept) AS kept FROM usage WHERE account_id = ? GROUP BY project_id", (a["id"],))}
    out = []
    for p in rows:
        last = db.one("SELECT id, status, rows_done, kept, created FROM jobs WHERE project_id = ? ORDER BY created DESC LIMIT 1", (p["id"],))
        p["last_job"] = last
        q = public_project(p)
        # every row the project's runs and live streams processed, and how many they kept
        q["rows_processed"] = (use.get(p["id"]) or {}).get("rows_in") or 0
        q["rows_kept"] = (use.get(p["id"]) or {}).get("kept") or 0
        out.append(q)
    return {"projects": out}


class NewProject(BaseModel):
    name: str
    description: str = ""
    dataset: str                      # a Hugging Face dataset: "owner/name" or its URL
    config: str | None = None
    split: str = "train"
    max_rows: int = 1000
    hf_token: str | None = None       # to read a private dataset, and to write results
    output: str | None = None         # a Hugging Face dataset to send kept rows to, as they are found
    private: bool = True


def dataset_name(s: str) -> str:
    s = s.strip().removeprefix("https://huggingface.co/").removeprefix("datasets/").strip("/")
    return "/".join(s.split("/")[:2]) if s.count("/") >= 1 else s


def load_source(pid: str, src: dict, token: str | None, max_rows: int):
    """Read the dataset's columns, size and first rows from Hugging Face, in the background."""
    try:
        schema, total, sample = inspect_hf(src, token)
        write_rows(sample_path(pid), sample)
        rows = min(max_rows, total) if total else max_rows
        db.update("projects", pid, schema=schema, rows=rows, dataset_rows=total, status="ready", error=None, updated=time.time())
    except Exception as e:
        db.update("projects", pid, status="failed", error=str(e)[:1000], updated=time.time())


@app.post("/api/projects")
async def create_project(body: NewProject, a: dict = Depends(account)):
    name = dataset_name(body.dataset)
    if not name:
        raise HTTPException(400, "Give a Hugging Face dataset, e.g. Yelp/yelp_review_full.")
    max_rows = max(1, body.max_rows or config.MAX_ROWS)
    if max_rows > row_cap(a):
        raise HTTPException(400, too_many(a))
    output = dataset_name(body.output or "") or None
    token = (body.hf_token or "").strip() or None
    if output and not token:
        raise HTTPException(400, "Sending results to Hugging Face needs a token with write access.")
    try:
        await asyncio.to_thread(hf_check, name, (body.config or "").strip() or None, body.split.strip() or "train", token)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception:
        pass   # the Hub didn't answer: the first read will say
    pid = db.new_id("prj")
    now = time.time()
    src = {"type": "hf", "name": name, "config": (body.config or "").strip() or None, "split": body.split.strip() or "train",
           "max_rows": max_rows}
    db.insert("projects", id=pid, account_id=a["id"], name=body.name.strip()[:120] or name, description=body.description[:1000],
              source=src, schema={}, rows=0, constitution="", dql="", hf_token=token, hf_repo=output,
              hf_private=1 if body.private else 0, status="importing", created=now, updated=now)
    threading.Thread(target=load_source, args=(pid, src, token, max_rows), daemon=True).start()
    return {"project": public_project(db.one("SELECT * FROM projects WHERE id = ?", (pid,)))}


class SourceCheck(BaseModel):
    dataset: str
    config: str | None = None
    split: str | None = None
    hf_token: str | None = None


@app.post("/api/hf/check")
async def check_source(body: SourceCheck, a: dict = Depends(account)):
    """For the new-project form: does the dataset, configuration and split exist, and which are there."""
    name = dataset_name(body.dataset)
    try:
        info = await asyncio.to_thread(hf_check, name, (body.config or "").strip() or None, (body.split or "").strip() or None,
                                       (body.hf_token or "").strip() or None)
        return {"ok": True, "name": name, **info}
    except ValueError as e:
        return {"ok": False, "name": name, "error": str(e)}
    except Exception:
        return {"ok": True, "name": name, "configs": {}}


def project_sample(pid: str, limit: int = 25) -> list[dict]:
    return read_rows(sample_path(pid), 0, limit) if sample_path(pid).exists() else []


@app.get("/api/projects/{pid}")
def project(pid: str, a: dict = Depends(account)):
    p = own_project(pid, a)
    return {"project": public_project(p), "sample": [to_json_row(r, p["schema"]) for r in project_sample(pid)]}


class ProjectPatch(BaseModel):
    name: str | None = None
    description: str | None = None
    constitution: str | None = None
    dql: str | None = None
    hf_token: str | None = None
    hf_repo: str | None = None
    hf_private: bool | None = None
    max_rows: int | None = None


@app.patch("/api/projects/{pid}")
def patch_project(pid: str, body: ProjectPatch, a: dict = Depends(account)):
    own_project(pid, a)
    vals = {k: v for k, v in body.model_dump().items() if v is not None}
    if "hf_token" in vals:
        vals["hf_token"] = vals["hf_token"].strip() or None
    if "hf_repo" in vals:
        vals["hf_repo"] = dataset_name(vals["hf_repo"]) or None
    if "hf_private" in vals:
        vals["hf_private"] = 1 if vals["hf_private"] else 0
    if "max_rows" in vals:
        p = own_project(pid, a)
        n = max(1, int(vals.pop("max_rows")))
        if n > row_cap(a):
            raise HTTPException(400, too_many(a))
        vals["rows"] = min(n, p["dataset_rows"]) if p.get("dataset_rows") else n
        vals["source"] = {**p["source"], "max_rows": n}
    if vals:
        db.update("projects", pid, **vals, updated=time.time())
    return {"project": public_project(own_project(pid, a))}


@app.delete("/api/projects/{pid}")
def delete_project(pid: str, a: dict = Depends(account)):
    own_project(pid, a)
    import shutil
    for j in db.q("SELECT id FROM jobs WHERE project_id = ?", (pid,)):
        jobs.cancel(j["id"])
        shutil.rmtree(jobs.job_dir(j["id"]), ignore_errors=True)
    db.run("DELETE FROM jobs WHERE project_id = ?", (pid,))
    db.run("DELETE FROM projects WHERE id = ?", (pid,))
    shutil.rmtree(config.PROJECTS_DIR / pid, ignore_errors=True)
    return {"ok": True}


# ---------------------------------------------------------------- DQL
@app.get("/api/dql/help")
def dql_help():
    return {"help": dql.HELP}


class ParseReq(BaseModel):
    dql: str
    project_id: str | None = None


@app.post("/api/dql/parse")
def parse_dql(body: ParseReq, a: dict = Depends(account)):
    try:
        prog = dql.parse(body.dql)
    except dql.DQLError as e:
        return {"ok": False, "error": str(e), "line": e.line, "col": e.col}
    problems = []
    if body.project_id:
        problems = dql.validate(prog, own_project(body.project_id, a)["schema"])
    return {"ok": not problems, "program": prog.to_json(), "problems": problems}


class CompileReq(BaseModel):
    constitution: str


@app.post("/api/projects/{pid}/compile")
async def compile_(pid: str, body: CompileReq, a: dict = Depends(account)):
    p = own_project(pid, a)
    if not body.constitution.strip():
        raise HTTPException(400, "Write what you want to keep and how to change it.")
    check_budget(a)
    sample = project_sample(pid, 25)
    try:
        src = json.loads(p["source"]) if isinstance(p.get("source"), str) else (p.get("source") or {})
        labels = await asyncio.to_thread(label_names, pid, src, p.get("hf_token")) if src.get("name") else {}
        out = await compile_constitution(body.constitution, p["schema"], sample, labels)
    except Exception as e:
        raise HTTPException(422, str(e))
    u = out.pop("usage")
    db.add_usage(a["id"], pid, gemini_requests=1, tokens_in=u["tokens_in"], tokens_out=u["tokens_out"],
                 cost=(u["tokens_in"] * config.PRICE_IN + u["tokens_out"] * config.PRICE_OUT) / 1e6)
    db.update("projects", pid, constitution=body.constitution, dql=out["dql"], updated=time.time())
    return out


# ---------------------------------------------------------------- live data, from Python
# A live project has no dataset: the Python library sends rows as they arrive (vr.Live), and gets back the kept,
# transformed rows. It shows on the dashboard like any project, with its own usage.
class LiveOpen(BaseModel):
    name: str
    constitution: str | None = None
    dql: str | None = None
    sample: list[dict] = []
    types: dict[str, str] = {}      # column types the sample can't show: {"clip": "video", "call": "audio"}


class LiveRows(BaseModel):
    dql: str
    rows: list[dict]


_LIVE: dict[tuple[str, str], Runner] = {}


def source_of(p: dict) -> dict:
    s = p.get("source")
    return (json.loads(s) if isinstance(s, str) else s) or {}


@app.post("/api/live")
async def live_open(body: LiveOpen, a: dict = Depends(account)):
    """Find or create the account's live project of this name; compile its constitution if no DQL is given."""
    name = body.name.strip()[:120]
    if not name:
        raise HTTPException(400, "Give the live stream a name.")
    sample = [from_json_row(r) for r in body.sample[:25]]
    now = time.time()
    p = next((p for p in db.q("SELECT * FROM projects WHERE account_id = ? AND name = ?", (a["id"], name))
              if source_of(p).get("type") == "live"), None)
    schema = infer_schema(sample) if sample else (p or {}).get("schema") or {}
    schema.update({k: v for k, v in body.types.items() if v in ("text", "number", "boolean", "image", "audio", "video")})
    if p is None:
        pid = db.new_id("prj")
        db.insert("projects", id=pid, account_id=a["id"], name=name, description="Live data from the Python library.",
                  source={"type": "live", "name": name}, schema=schema, rows=0, constitution="", dql="", hf_token=None,
                  hf_repo=None, hf_private=1, status="ready", created=now, updated=now)
        p = db.one("SELECT * FROM projects WHERE id = ?", (pid,))
    elif sample:
        db.update("projects", p["id"], schema=schema, updated=now)
    if sample:
        write_rows(sample_path(p["id"]), sample)
    src = (body.dql or "").strip()
    if not src and (body.constitution or "").strip():
        check_budget(a)
        if not schema:
            raise HTTPException(400, "Send a few sample rows, so the constitution can name their columns.")
        try:
            out = await compile_constitution(body.constitution, schema, sample, {})
        except Exception as e:
            raise HTTPException(422, str(e))
        u = out.pop("usage")
        db.add_usage(a["id"], p["id"], gemini_requests=1, tokens_in=u["tokens_in"], tokens_out=u["tokens_out"],
                     cost=(u["tokens_in"] * config.PRICE_IN + u["tokens_out"] * config.PRICE_OUT) / 1e6)
        src = out["dql"]
    src = src or p.get("dql") or ""
    try:
        dql.parse(src)
    except dql.DQLError as e:
        raise HTTPException(422, str(e))
    db.update("projects", p["id"], dql=src, constitution=(body.constitution or p.get("constitution") or "").strip(),
              updated=now)
    return {"project": public_project(db.one("SELECT * FROM projects WHERE id = ?", (p["id"],))), "dql": src}


@app.post("/api/live/{pid}/rows")
async def live_rows(pid: str, body: LiveRows, a: dict = Depends(account)):
    """Filter and transform one batch of live rows. Returns one result per row, in order, and the stream's totals."""
    p = own_project(pid, a)
    if source_of(p).get("type") != "live":
        raise HTTPException(400, "Not a live project.")
    check_budget(a)
    try:
        prog = dql.parse(body.dql)
    except dql.DQLError as e:
        raise HTTPException(422, str(e))
    done = p.get("rows") or 0
    if done + len(body.rows) > row_cap(a):
        left = max(0, row_cap(a) - done)
        raise HTTPException(403, f"This live stream has processed {done:,} rows, and a project can process at most "
                                 f"{row_cap(a):,} on this server" + (f": {left:,} more rows can be sent." if left else "."))
    rows = [from_json_row(r) for r in body.rows[:2000]]
    key = (pid, hashlib.sha1(body.dql.encode()).hexdigest())
    runner = _LIVE.get(key)
    if runner is None:
        runner = _LIVE[key] = Runner(prog, p["schema"] or infer_schema(rows), pid)
    c, u = runner.c, runner.teacher.usage
    before = (c.model_decisions, c.gemini_decisions, u.requests, u.tokens_in, u.tokens_out, u.cost)
    results = await runner.process(rows)
    kept = sum(r["keep"] for r in results)
    db.add_usage(a["id"], pid, rows_in=len(rows), kept=kept, dropped=len(rows) - kept,
                 model_decisions=c.model_decisions - before[0], gemini_decisions=c.gemini_decisions - before[1],
                 gemini_requests=u.requests - before[2], tokens_in=u.tokens_in - before[3],
                 tokens_out=u.tokens_out - before[4], cost=u.cost - before[5])
    db.update("projects", pid, rows=(p.get("rows") or 0) + len(rows), updated=time.time())
    if c.rows_in // 64 % 8 == 0:
        REGISTRY.flush(wait=0)   # what the stream's models learned survives a restart
    return {"results": [{"keep": r["keep"], "row": to_json_row(r["row"], {}, full=True) if r["row"] else None}
                        for r in results],
            "stats": {"rows": c.rows_in, "kept": c.kept, "dropped": c.dropped},
            # still calibrating: most of this batch's answers took the slow path, not the rules' own models
            "calibrating": live_calibrating(runner, c.model_decisions - before[0], c.gemini_decisions - before[1])}


# ---------------------------------------------------------------- jobs
class JobReq(BaseModel):
    mode: str = "live"
    dql: str | None = None


# What the website shows customers: results, never how they are decided. Only the owner account sees the
# internals (which model or Gemini decided, audits, tokens, cost); for everyone else those fields are left out.
_INTERNAL = re.compile(r"gemini|model|audit|agree|concept|token|backbone|cost|akp|teacher", re.I)
_PROVIDER_ERROR = re.compile(r"gemini|genai|google|resource_exhausted|api key|quota|429|503", re.I)


def for_customer(obj, a: dict):
    if a.get("role") == "owner":
        return obj
    if isinstance(obj, dict):
        return {k: for_customer(v, a) for k, v in obj.items() if not _INTERNAL.search(k)}
    if isinstance(obj, list):
        return [for_customer(v, a) for v in obj]
    return obj


def eta(j: dict) -> int | None:
    """Seconds left at the speed of the last few minutes of the run (timeline points carry the time they were made)."""
    tl = j.get("timeline")
    if isinstance(tl, str):
        try:
            tl = json.loads(tl)
        except ValueError:
            return None
    pts = [p for p in (tl or []) if p.get("t")]
    total, done = j.get("rows_total") or 0, j.get("rows_done") or 0
    if len(pts) < 2 or not total:
        return None
    recent = [p for p in pts if p["t"] >= pts[-1]["t"] - 300] or pts[-2:]
    a, b = (recent[0], recent[-1]) if len(recent) > 1 else (pts[-2], pts[-1])
    rate = (b["rows"] - a["rows"]) / max(1.0, b["t"] - a["t"])
    return int(max(0, total - done) / rate) if rate > 0 else None


def live_calibrating(runner, fast: int, slow: int) -> bool:
    recent = runner.__dict__.setdefault("recent_paths", [])   # (fast, slow) answers of the stream's last batches
    recent[:] = (recent + [(fast, slow)])[-3:]
    f, s = sum(a for a, _ in recent), sum(b for _, b in recent)
    return runner.c.rows_in < 256 or s > 0.3 * max(1, f + s)


def calibrating(j: dict) -> bool:
    """Still calibrating: the first rows, or most of the last batches' answers came from the slow path rather than
    the rules' own models."""
    tl = j.get("timeline")
    if isinstance(tl, str):
        try:
            tl = json.loads(tl)
        except ValueError:
            tl = None
    if (j.get("rows_done") or 0) < 256 or not tl:
        return True
    last = tl[-3:]
    slow, fast = sum(p.get("gemini", 0) for p in last), sum(p.get("model", 0) for p in last)
    return slow > 0.3 * max(1, slow + fast)


def public_job(j: dict, a: dict) -> dict:
    j = dict(j)
    j["running"] = j["id"] in jobs._running
    if j.get("status") == "running":
        j["eta_seconds"] = eta(j)
        j["calibrating"] = calibrating(j)
    q = jobs.queue_info(j["id"])
    if q:   # waiting for another run to finish
        j["queue"] = q
    tl = j.get("timeline")
    if isinstance(tl, str):
        try:
            tl = json.loads(tl)
        except ValueError:
            tl = None
    if isinstance(tl, list):   # the cost of each stretch of rows, as a share of what the first rows cost
        j["timeline"] = [{**t, "price": round(100 * t.get("gemini", 0) / ((t.get("gemini", 0) + t.get("model", 0)) or 1), 2)}
                         for t in tl]
        # processing speed: rows a second over the last few batches at each point (a gap, such as a restart, is left out)
        pts = j["timeline"]
        for k, p in enumerate(pts):
            if not p.get("t"):
                continue
            lo = k
            while lo > max(0, k - 4) and pts[lo - 1].get("t") and pts[lo]["t"] - pts[lo - 1]["t"] < 120:
                lo -= 1
            if lo < k and p["t"] > pts[lo]["t"]:
                p["speed"] = round((p["rows"] - pts[lo]["rows"]) / (p["t"] - pts[lo]["t"]), 1)
        speeds = [p["speed"] for p in pts if "speed" in p]
        if speeds and j.get("status") == "running":
            j["rows_per_second"] = speeds[-1]
    if a.get("role") != "owner" and j.get("error") and _PROVIDER_ERROR.search(str(j["error"])):
        print(f"job {j['id']} error, shown to the customer as a generic message: {str(j['error'])[:300]}")
        j["error"] = "Processing is busy right now, so the run stopped early. Try again in a few minutes."
    return for_customer(j, a)


@app.post("/api/projects/{pid}/jobs")
def create_job(pid: str, body: JobReq, a: dict = Depends(account)):
    p = own_project(pid, a)
    if p["status"] != "ready":
        raise HTTPException(409, "The dataset is not ready yet.")
    src = (body.dql if body.dql is not None else p["dql"]) or ""
    try:
        prog = dql.parse(src)
    except dql.DQLError as e:
        raise HTTPException(422, str(e))
    problems = dql.validate(prog, p["schema"])
    if problems:
        raise HTTPException(422, "; ".join(problems))
    if not config.secret("GEMINI_API_KEY"):
        raise HTTPException(503, "Processing is not set up on this server.")
    if p.get("hf_repo") and not p.get("hf_token"):
        raise HTTPException(400, "Results go to a Hugging Face dataset, but the project has no token. Add one in Settings.")
    check_budget(a)
    jid = db.new_id("job")
    db.insert("jobs", id=jid, project_id=pid, account_id=a["id"], status="queued",
              mode="live", dql=src, program=prog.to_json(),
              rows_total=p["rows"], created=time.time())
    if body.dql is not None:
        db.update("projects", pid, dql=src, updated=time.time())
    job = db.one("SELECT * FROM jobs WHERE id = ?", (jid,))
    jobs.start(job, p)
    return {"job": public_job(job, a)}


@app.get("/api/projects/{pid}/jobs")
def project_jobs(pid: str, a: dict = Depends(account)):
    own_project(pid, a)
    return {"jobs": [public_job(j, a) for j in db.q("SELECT * FROM jobs WHERE project_id = ? ORDER BY created DESC", (pid,))]}


def own_job(jid: str, a: dict) -> dict:
    j = db.one("SELECT * FROM jobs WHERE id = ? AND account_id = ?", (jid, a["id"]))
    if not j:
        raise HTTPException(404, "No such job.")
    return j


@app.get("/api/jobs/{jid}")
def job(jid: str, a: dict = Depends(account)):
    return {"job": public_job(own_job(jid, a), a)}


@app.post("/api/jobs/{jid}/resume")
def resume_job(jid: str, a: dict = Depends(account)):
    own_job(jid, a)
    check_budget(a)
    if not jobs.resume(jid):
        raise HTTPException(409, "Only an interrupted run can be resumed.")
    return {"ok": True}


@app.post("/api/jobs/{jid}/cancel")
def cancel_job(jid: str, a: dict = Depends(account)):
    own_job(jid, a)
    return {"ok": jobs.cancel(jid)}


@app.get("/api/jobs/{jid}/preview")
def job_preview(jid: str, a: dict = Depends(account)):
    own_job(jid, a)
    f = jobs.job_dir(jid) / "preview.json"
    return {"rows": json.loads(f.read_text()) if f.exists() else []}


@app.get("/api/jobs/{jid}/rows")
def job_rows(jid: str, offset: int = 0, limit: int = 100, a: dict = Depends(account)):
    """Kept rows, for the Python library. Images come as data URLs."""
    j = own_job(jid, a)
    limit = max(1, min(limit, 1000))
    rows = jobs.read_output(jid, offset, limit)
    return {"rows": [to_json_row(r, {}, full=True) for r in rows], "offset": offset, "status": j["status"], "kept": j["kept"]}


@app.get("/api/jobs/{jid}/download")
def download(jid: str, format: str = "parquet", a: dict = Depends(account)):
    j = own_job(jid, a)
    if j["status"] != "done":
        raise HTTPException(409, "The job has not finished.")
    out = jobs.output_path(jid)
    if format == "jsonl":
        def gen():
            import pyarrow.parquet as pq
            for batch in pq.ParquetFile(out).iter_batches(batch_size=500):
                for r in batch.to_pylist():
                    yield json.dumps(to_json_row(r, {}, full=True), ensure_ascii=False, default=str) + "\n"
        return StreamingResponse(gen(), media_type="application/x-ndjson",
                                 headers={"Content-Disposition": f'attachment; filename="{jid}.jsonl"'})
    return FileResponse(out, filename=f"{jid}.parquet", media_type="application/octet-stream")


class PushReq(BaseModel):
    repo: str
    private: bool = True
    token: str | None = None


@app.post("/api/jobs/{jid}/push")
async def push(jid: str, body: PushReq, a: dict = Depends(account)):
    j = own_job(jid, a)
    p = own_project(j["project_id"], a)
    token = (body.token or "").strip() or p.get("hf_token")
    if not token:
        raise HTTPException(400, "Add a Hugging Face token with write access in the project's settings.")
    if j["status"] != "done":
        raise HTTPException(409, "The job has not finished.")
    try:
        url = await asyncio.to_thread(jobs.push_to_hub, jid, body.repo.strip(), token, body.private)
    except Exception as e:
        raise HTTPException(400, f"Hugging Face refused the upload: {e}")
    db.update("jobs", jid, hf_url=url)
    db.update("projects", p["id"], hf_repo=body.repo.strip(), updated=time.time())
    return {"url": url}


# ---------------------------------------------------------------- decision models
@app.get("/api/models")
def models(a: dict = Depends(account)):
    if a.get("role") != "owner":
        raise HTTPException(404, "Not found.")
    ms = sorted((m.summary() for m in REGISTRY.all()), key=lambda s: -s["updated"])
    return {"models": ms}


# ---------------------------------------------------------------- analytics
@app.get("/api/analytics")
def analytics(project_id: str | None = None, days: int = 30, a: dict = Depends(account)):
    days = max(1, min(days, 365))
    where, args = "account_id = ?", [a["id"]]
    if project_id:
        own_project(project_id, a)
        where += " AND project_id = ?"
        args.append(project_id)
    cols = ", ".join(f"SUM({f}) AS {f}" for f in db.USAGE_FIELDS)
    daily = db.q(f"SELECT day, {cols} FROM usage WHERE {where} GROUP BY day ORDER BY day DESC LIMIT ?", (*args, days))
    daily.reverse()
    totals = db.one(f"SELECT {cols} FROM usage WHERE {where}", tuple(args)) or {}
    totals = {k: (v or 0) for k, v in totals.items()}
    dec = totals.get("model_decisions", 0) + totals.get("gemini_decisions", 0)
    totals["model_share"] = round(totals.get("model_decisions", 0) / dec, 4) if dec else 0
    # what the same decisions would have cost if Gemini had made every one of them
    gem = totals.get("gemini_decisions", 0)
    totals["cost_all_gemini"] = round(totals.get("cost", 0) * dec / gem, 4) if gem else totals.get("cost", 0)
    by_project = db.q(f"SELECT project_id, {cols} FROM usage WHERE account_id = ? GROUP BY project_id", (a["id"],))
    names = {p["id"]: p["name"] for p in db.q("SELECT id, name FROM projects WHERE account_id = ?", (a["id"],))}
    for b in by_project:
        b["name"] = names.get(b["project_id"], "(deleted)")
    counts = {
        "projects": db.one("SELECT COUNT(*) AS n FROM projects WHERE account_id = ?", (a["id"],))["n"],
        "jobs": db.one("SELECT COUNT(*) AS n FROM jobs WHERE account_id = ?", (a["id"],))["n"],
        "models": len(REGISTRY.all()),
    }
    return for_customer({"daily": daily, "totals": totals, "by_project": by_project, "counts": counts}, a)


# ---------------------------------------------------------------- contact
class Contact(BaseModel):
    name: str
    email: str
    subject: str = ""
    message: str


@app.post("/api/contact")
def contact(body: Contact, request: Request):
    throttle(request, limit=5, window=3600)
    if not body.message.strip() or "@" not in body.email:
        raise HTTPException(400, "Add your email address and a message.")
    db.insert("messages", id=db.new_id("msg"), name=body.name[:120], email=body.email[:200],
              subject=body.subject[:200], body=body.message[:5000], created=time.time())
    threading.Thread(target=email_message, args=(body,), daemon=True).start()
    return {"ok": True}


def email_message(body: "Contact"):
    """Forward a contact message by email through Resend, when a Resend key and a recipient are set.
    The message is saved first, so nothing is lost if sending fails."""
    key, to = config.secret("RESEND_API_KEY"), config.secret("VECTOR_RELAY_CONTACT_TO")
    if not key or not to:
        return
    import html as _html
    import httpx
    subject = body.subject.strip() or "A message from the VectorRelay website"
    text = f"From: {body.name} <{body.email}>\n\n{body.message}"
    try:
        r = httpx.post("https://api.resend.com/emails", timeout=20, headers={"Authorization": f"Bearer {key}"}, json={
            "from": config.CONTACT_FROM, "to": [to], "reply_to": body.email.strip(),
            "subject": f"[VectorRelay] {subject[:150]}", "text": text,
            "html": "<pre style='font-family:inherit;white-space:pre-wrap'>" + _html.escape(text) + "</pre>"})
        if r.status_code >= 300:
            print(f"contact email not sent: {r.status_code} {r.text[:300]}")
    except Exception as e:
        print(f"contact email not sent: {e}")


@app.get("/api/messages")
def messages(a: dict = Depends(account)):
    return {"messages": db.q("SELECT * FROM messages ORDER BY created DESC LIMIT 200")}


@app.get("/api/health")
def health():
    return {"ok": True, "gemini": bool(config.secret("GEMINI_API_KEY")), "model": config.gemini_model()}


@app.get("/api/limits")
def limits(a: dict = Depends(account)):
    if a.get("role") != "judge":
        return {"role": a.get("role") or "owner", "max_rows": row_cap(a)}
    return {"role": "judge", "max_rows": row_cap(a), "daily_rows": config.JUDGE_DAILY_ROWS,
            "rows_today": db.rows_today(a["id"])}


# ---------------------------------------------------------------- website
if config.WEB_DIST.exists():
    app.mount("/assets", StaticFiles(directory=config.WEB_DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(404)
        f = config.WEB_DIST / path
        # files kept under a fixed name (the promo video, the page itself) are checked again on every visit, so a new
        # one shows up at once instead of after the cache expires; hashed /assets files stay cached
        fresh = {"Cache-Control": "no-cache"}
        if path and f.is_file():
            return FileResponse(f, headers=fresh)
        return FileResponse(config.WEB_DIST / "index.html", headers=fresh)
