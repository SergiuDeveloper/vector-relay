"""The teacher: Gemini labels rows that the decision models are not yet sure of.

Rows are packed many to a request (one concept per request), with structured JSON output. In batch
mode the packed requests of a step go to the Gemini Batch API as one job, at half the price.
FACTUAL and SUPPORTED checks are answered by Gemini with the Agent Knowledge Protocol's MCP server
as its tools: Gemini searches AKP for the text's entities and proves or refutes its claims there.
"""
from __future__ import annotations

import asyncio
import logging
import base64
import hashlib
import json
import time
import random
import re
from dataclasses import dataclass, field

from google import genai
from google.genai import types

import config
import local_llm
from encoders import as_text, image_bytes

_client: genai.Client | None = None

log = logging.getLogger("vector_relay.teacher")
BATCH_REFUSED = False      # set once the Batch API refuses this key


def client() -> genai.Client:
    global _client
    if _client is None:
        key = config.secret("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("No Gemini API key: set GEMINI_API_KEY or add it to the Keychain.")
        _client = genai.Client(api_key=key)
    return _client


@dataclass
class Usage:
    requests: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float = 0.0
    akp_checks: int = 0
    akp_skipped: int = 0         # rows whose fact check was skipped because AKP was down
    local: int = 0               # rows the local language model answered while Gemini was rate-limited

    def add(self, resp, batch: bool = False):
        self.requests += 1
        u = getattr(resp, "usage_metadata", None)
        if not u:
            return
        tin = u.prompt_token_count or 0
        tout = (u.candidates_token_count or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
        self.tokens_in += tin
        self.tokens_out += tout
        self.cost += (tin * config.PRICE_IN + tout * config.PRICE_OUT) / 1e6 * (config.BATCH_DISCOUNT if batch else 1)


@dataclass
class Task:
    """One concept to label on some rows."""
    kind: str                 # binary | multiclass | regression | text
    instruction: str          # the sentence or description, with {column} names
    columns: list[str]
    column_types: list[str]
    labels: list[str] = field(default_factory=list)


SYSTEM = """You label records for a dataset filter. You receive a task and numbered records.
Judge every record only from its own fields. Answer for every record id, in JSON.
For a statement, answer true only when it clearly holds for the record, and false otherwise."""


def task_text(t: Task) -> str:
    desc = t.instruction
    if t.kind == "binary":
        return f'Task: is this statement true of the record?\nStatement: "{desc}"'
    if t.kind == "multiclass":
        return f'Task: choose exactly one label for the record.\nWhat to label: "{desc}"\nLabels: {json.dumps(t.labels, ensure_ascii=False)}'
    if t.kind == "regression":
        return f'Task: give a number for the record.\nWhat to measure: "{desc}"'
    return f'Task: write the requested text for the record. Write only the text itself.\nWhat to write: "{desc}"'


def value_schema(t: Task) -> dict:
    if t.kind == "binary":
        return {"type": "boolean"}
    if t.kind == "multiclass":
        return {"type": "string", "enum": t.labels}
    if t.kind == "regression":
        return {"type": "number"}
    return {"type": "string"}


def build_contents(t: Task, rows: list[dict], ids: list[str]) -> list[types.Part]:
    parts = [types.Part.from_text(text=task_text(t) + "\n\nRecords:")]
    for rid, row in zip(ids, rows):
        parts.append(types.Part.from_text(text=f"\n--- record {rid}"))
        for c, k in zip(t.columns, t.column_types):
            v = row.get(c)
            if k == "video":
                # frames, each with what is said over it, so what is shown and what is said line up
                import speech
                line = speech.video_timeline(v)
                if not line:
                    parts.append(types.Part.from_text(text=f"[{c}]: (no video)"))
                    continue
                parts.append(types.Part.from_text(text=f"[{c}]: video, {len(line)} frames in order, each with the speech around it:"))
                for t_, jpg, said in line:
                    parts.append(types.Part.from_text(text=f"\n  at {speech.clock(t_)}, speech: {said or '(none)'}"))
                    parts.append(types.Part.from_bytes(data=jpg, mime_type="image/jpeg"))
                continue
            if k in ("image", "audio"):
                b = image_bytes(v)
                if b and len(b) <= config.MAX_INLINE_BYTES:
                    parts.append(types.Part.from_text(text=f"[{c}]: ({k} follows)"))
                    parts.append(types.Part.from_bytes(data=b, mime_type=sniff_mime(b, k)))
                else:
                    parts.append(types.Part.from_text(text=f"[{c}]: (no {k}, or too large to send)"))
            else:
                parts.append(types.Part.from_text(text=f"[{c}]: {as_text(v)[:3000]}"))
    return parts


def sniff_mime(b: bytes, kind: str = "image") -> str:
    """The media type of image, audio or video bytes, from their first bytes."""
    if b[:4] == b"RIFF" and b[8:12] == b"WAVE":
        return "audio/wav"
    if b[:4] == b"fLaC":
        return "audio/flac"
    if b[:4] == b"OggS":
        return "audio/ogg"
    if b[:3] == b"ID3" or b[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
        return "audio/mp3"
    if b[4:8] == b"ftyp":
        return "audio/mp4" if kind == "audio" or b[8:11] == b"M4A" else "video/mp4"
    if b[:4] == b"\x1a\x45\xdf\xa3":
        return "audio/webm" if kind == "audio" else "video/webm"
    if kind == "audio":
        return "audio/wav"
    if kind == "video":
        return "video/mp4"
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if b[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if b[:4] == b"RIFF" and b[8:12] == b"WEBP":
        return "image/webp"
    if b[:3] == b"GIF":
        return "image/gif"
    return "image/jpeg"


def request_config(t: Task) -> types.GenerateContentConfig:
    schema = {"type": "object", "properties": {"labels": {"type": "array", "items": {
        "type": "object", "properties": {"id": {"type": "string"}, "value": value_schema(t)},
        "required": ["id", "value"]}}}, "required": ["labels"]}
    return types.GenerateContentConfig(
        system_instruction=SYSTEM, temperature=0, response_mime_type="application/json",
        response_json_schema=schema, thinking_config=types.ThinkingConfig(thinking_level="MINIMAL"))


def parse_labels(text: str, ids: list[str]) -> dict[str, object]:
    data = {}
    for cand in (text or "{}", (re.search(r"\{.*\}", text or "", re.S) or [None])[0]):
        try:
            data = json.loads(cand) if cand else {}
            break
        except ValueError:
            continue
    else:   # broken or cut-off JSON: keep the items that did come out whole, skip the rest
        out = {}
        for m in re.finditer(r'\{\s*"id"\s*:\s*"([^"]+)"\s*,\s*"value"\s*:\s*("(?:[^"\\]|\\.)*"|true|false|-?[\d.]+)\s*\}', text or ""):
            try:
                if m.group(1) in ids:
                    out[m.group(1)] = json.loads(m.group(2))
            except ValueError:
                pass
        return out
    out = {}
    labels = data.get("labels", []) if isinstance(data, dict) else []
    if isinstance(labels, dict):   # {"r0": true, ...}: the local model's way of writing it
        return {str(k): v for k, v in labels.items() if str(k) in ids}
    for item in labels:
        if isinstance(item, dict) and str(item.get("id")) in ids:
            out[str(item["id"])] = item.get("value")
    return out


class RateLimited(RuntimeError):
    """Gemini refused a request for its rate limit. Raised at once, without waiting, where the caller can answer the
    rows another way (the rule's own model)."""


class QuotaExhausted(RateLimited):
    """The Gemini key's daily quota is used up: waiting minutes will not help."""


def retry_delay(msg: str) -> float | None:
    """The wait Gemini asks for in a 429 (RetryInfo.retryDelay, e.g. "37s"), if it gave one."""
    m = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", msg)
    return float(m.group(1)) if m else None


async def with_backoff(fn, tries: int = 10, fail_fast: bool = False):
    for attempt in range(tries):
        try:
            return await fn()
        except Exception as e:  # 429 / 503: back off with jitter, as the Gemini guide asks
            msg = str(e)
            transient = any(s in msg for s in ("429", "503", "500", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "overloaded", "deadline"))
            if not transient:
                raise
            if fail_fast and ("429" in msg or "RESOURCE_EXHAUSTED" in msg):
                raise (QuotaExhausted if ("PerDay" in msg or "per day" in msg.lower()) else RateLimited)(msg[:200]) from e
            if "PerDay" in msg or "per day" in msg.lower():
                # this model's daily quota: switch to the next model, if one is left (fn asks for the model anew)
                if config.quota_used_up(config.gemini_model(), retry_delay(msg)):
                    log.warning("daily quota used up; switching to %s", config.gemini_model())
                    continue
                raise QuotaExhausted("The daily processing quota is used up. Runs can continue tomorrow.") from e
            wait = retry_delay(msg)
            if ("429" in msg or "RESOURCE_EXHAUSTED" in msg) and config.quota_used_up(config.gemini_model(), wait or 60):
                # this model's per-minute limit: the other model has its own, so go on there at once
                log.info("per-minute limit; switching to %s for now", config.gemini_model())
                continue
            if attempt == tries - 1:
                raise
            await asyncio.sleep(min(90, wait + random.random() * 2) if wait else min(60, 2 ** attempt + random.random() * 2))


class Teacher:
    def __init__(self, batch: bool = False):
        self.batch = batch
        self.usage = Usage()
        self.sem = asyncio.Semaphore(config.CONCURRENCY)
        self.factual_cache: dict[str, dict] = {}
        self.limited: set[int] = set()   # rows of the last label() call Gemini refused for its rate limit

    def packs(self, t: Task, n: int) -> list[range]:
        size = config.IMAGE_ROWS_PER_REQUEST if set(t.column_types) & {"image", "audio", "video"} else config.ROWS_PER_REQUEST
        if t.kind == "text":
            size = max(1, size // 2)
        return [range(i, min(n, i + size)) for i in range(0, n, size)]

    async def label(self, t: Task, rows: list[dict], patient: bool = False) -> list:
        """One answer per row (None where Gemini gave none)."""
        if not rows:
            return []
        packs = self.packs(t, len(rows))
        results: list = [None] * len(rows)
        self.limited = set()
        self.answered_locally: set[int] = set()   # rows of this call the local language model answered
        self.patient = patient
        cfg = request_config(t)
        global BATCH_REFUSED
        if self.batch and not BATCH_REFUSED and len(packs) > 1:
            try:
                await self._batch(t, rows, packs, cfg, results)
            except Exception as e:
                if "FAILED_PRECONDITION" not in str(e) and "PERMISSION_DENIED" not in str(e):
                    raise
                # the Batch API is not open to this key (the free tier): answer live, from now on
                log.warning("Batch API refused (%s); runs in batch mode use live requests", str(e)[:120])
                BATCH_REFUSED = True
                results[:] = [None] * len(rows)
                await asyncio.gather(*(self._one(t, rows, p, cfg, results) for p in packs))
        else:
            await asyncio.gather(*(self._one(t, rows, p, cfg, results) for p in packs))
        # anything Gemini skipped is asked again, one row at a time (not rows refused for the rate limit)
        missing = [i for i, v in enumerate(results) if v is None and i not in self.limited]
        if missing and len(missing) < len(rows):
            await asyncio.gather(*(self._one(t, rows, range(i, i + 1), cfg, results) for i in missing[:20]))
        return results

    async def _one(self, t: Task, rows, pack: range, cfg, results):
        ids = [f"r{i}" for i in pack]
        contents = build_contents(t, [rows[i] for i in pack], ids)

        async def call():
            async with self.sem:
                return await client().aio.models.generate_content(model=config.gemini_model(), contents=contents, config=cfg)
        # Nothing waits out a rate limit. A rule with a model of its own hands those rows back, and its model answers
        # them (see Runner.resolve); what is left (no model yet, new text columns) goes to the local language model.
        hand_back = t.kind != "text" and not getattr(self, "patient", False)
        text_only = not set(t.column_types) & {"image", "audio", "video"}
        local_ok = local_llm.available() if text_only else local_llm.vision_available()
        try:
            resp = await with_backoff(call, fail_fast=hand_back or local_ok)
        except RateLimited:
            if hand_back:
                self.limited.update(pack)
                return
            # one record per request: packed, the local model's answers drift (8 to a pack said yes to 7 of 40 reviews
            # where one at a time said 20)
            got = {}
            for i, rid in zip(pack, ids):
                got.update(await self._local(t, build_contents(t, [rows[i]], [rid]), [rid]))
            self.usage.local += len(ids)
            self.answered_locally.update(pack)
            for i, rid in zip(pack, ids):
                results[i] = got.get(rid)
            return
        except Exception as e:
            if "thinking" in str(e).lower():
                cfg.thinking_config = None
                resp = await with_backoff(call)
            else:
                raise
        self.usage.add(resp)
        got = parse_labels(resp.text, ids)
        for i, rid in zip(pack, ids):
            results[i] = got.get(rid)

    async def _local(self, t: Task, contents: list, ids: list[str]) -> dict:
        """The same packed request, answered by the local language model."""
        text = "".join(p.text or "" for p in contents if p.text)
        images = [p.inline_data.data for p in contents if getattr(p, "inline_data", None) and
                  (p.inline_data.mime_type or "").startswith("image/")]
        example = json.dumps({"labels": [{"id": ids[0], "value": "..."}]})
        kind = {"binary": "true or false", "multiclass": "one of the labels, exactly as written", "regression": "a number",
                "text": "the text"}[t.kind]
        text += f"\n\nReply with JSON only, like {example}, with one item for each record id; each value is {kind}."
        try:
            if set(t.column_types) & {"image", "video"}:
                reply = await asyncio.to_thread(local_llm.see, SYSTEM, text, images, (256 if t.kind == "text" else 96) * len(ids) + 64)
            else:
                reply = await asyncio.to_thread(local_llm.generate, SYSTEM, [("user", text)], (256 if t.kind == "text" else 96) * len(ids) + 64)
        except Exception:
            log.exception("local language model failed")
            return {}
        got = parse_labels(reply, ids)
        if t.kind == "binary":
            got = {k: (v if isinstance(v, bool) else str(v).strip().lower() == "true") for k, v in got.items()}
        elif t.kind == "multiclass":
            got = {k: v for k, v in got.items() if v in t.labels}
        elif t.kind == "regression":
            got = {k: float(v) for k, v in got.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        return got

    async def _batch(self, t: Task, rows, packs, cfg, results):
        """Send all packed requests of this step as one Gemini Batch API job (50% off)."""
        reqs, idss = [], []
        for p in packs:
            ids = [f"r{i}" for i in p]
            idss.append((p, ids))
            reqs.append({"contents": [{"role": "user", "parts": [part.model_dump(exclude_none=True) for part in build_contents(t, [rows[i] for i in p], ids)]}],
                         "config": cfg.model_dump(exclude_none=True)})
        c = client()
        job = await asyncio.to_thread(c.batches.create, model=config.gemini_model(), src=reqs,
                                      config={"display_name": "vector-relay-step"})
        delay = 5
        while True:
            job = await asyncio.to_thread(c.batches.get, name=job.name)
            state = str(job.state)
            if "SUCCEEDED" in state:
                break
            if any(s in state for s in ("FAILED", "CANCELLED", "EXPIRED")):
                raise RuntimeError(f"Gemini batch job ended in {state}")
            await asyncio.sleep(delay)
            delay = min(30, delay + 5)
        for (p, ids), r in zip(idss, job.dest.inlined_responses or []):
            if r.response is None:
                continue
            self.usage.add(r.response, batch=True)
            got = parse_labels(r.response.text, ids)
            for i, rid in zip(p, ids):
                results[i] = got.get(rid)

    # ---------- FACTUAL / SUPPORTED through the Agent Knowledge Protocol
    # Texts are checked in packs: one Gemini request lists each text's claims and what they are about, AKP is read
    # directly (search, then every fact about each thing), and one more request judges each text from those facts.
    # Two requests per pack, however many texts and claims it holds.
    FACT_PACK = 10

    _akp_down_until = 0.0      # shared by every run: after AKP fails, it is skipped until then

    async def factual(self, texts: list[str], mode: str) -> list:
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client
        out: list = [None] * len(texts)
        todo = []
        for i, txt in enumerate(texts):
            h = hashlib.sha1(txt.encode()).hexdigest()
            if h in self.factual_cache:
                out[i] = self.factual_cache[h].get(mode)
            else:
                todo.append((i, h, txt))
        if not todo:
            return out
        packs = [todo[k:k + self.FACT_PACK] for k in range(0, len(todo), self.FACT_PACK)]
        # AKP down, slow or failing: the fact check is skipped for these rows (they pass it) instead of the run
        # waiting or failing, and AKP is left alone for a few minutes before it is tried again
        skip = [i for i, _, _ in todo]
        if time.time() < Teacher._akp_down_until:
            self.usage.akp_skipped += len(skip)
            for i in skip:
                out[i] = True
            return out
        try:
            async def run():
                async with streamable_http_client(config.AKP_MCP_URL) as streams:
                    async with ClientSession(streams[0], streams[1]) as session:
                        await session.initialize()
                        akp = Akp(session)
                        await asyncio.gather(*(self._check_pack(akp, pack, mode, out) for pack in packs))
            await asyncio.wait_for(run(), config.AKP_TIMEOUT)
        except Exception as e:
            Teacher._akp_down_until = time.time() + config.AKP_RETRY_AFTER
            log.warning("AKP failed (%s): fact checks skipped for %ss", type(e).__name__, config.AKP_RETRY_AFTER)
            for i in skip:
                if out[i] is None:
                    out[i] = True
            self.usage.akp_skipped += len(skip)
        return out

    async def _json(self, prompt: str) -> dict:
        cfg = types.GenerateContentConfig(temperature=0, response_mime_type="application/json",
                                          thinking_config=types.ThinkingConfig(thinking_level="LOW"))

        async def call():
            async with self.sem:
                return await client().aio.models.generate_content(model=config.gemini_model(), contents=prompt, config=cfg)
        resp = await with_backoff(call)
        self.usage.add(resp)
        try:
            return json.loads(resp.text or "{}")
        except ValueError:
            m = re.search(r"\{.*\}", resp.text or "", re.S)
            return json.loads(m.group()) if m else {}

    async def _check_pack(self, akp: "Akp", pack: list, mode: str, out: list):
        try:
            listed = await self._json(CLAIMS_PROMPT + "\n\nTEXTS:\n" + json.dumps(
                [{"i": k, "text": txt[:1500]} for k, (_, _, txt) in enumerate(pack)], ensure_ascii=False))
            claims = {r.get("i"): (r.get("claims") or [])[:2] for r in listed.get("rows", []) if isinstance(r, dict)}
            # Gemini is certain of every claim: no lookup. SUPPORTED means proved by AKP, so it always looks up.
            sure = {}
            if mode == "factual":
                for k, cs in claims.items():
                    vs = [str(c.get("verdict", "unsure")).lower() for c in cs]
                    if cs and "false" in vs:
                        sure[k] = {"contradicted": True, "conflicting_fact": "(a plain error)", "note": "A claim is plainly false."}
                    elif cs and all(v == "true" for v in vs):
                        sure[k] = {"contradicted": False, "supported": False, "note": "Every claim is a well-known fact."}
                claims_left = {k: cs for k, cs in claims.items() if k not in sure}
            else:
                claims_left = claims
            about = lambda cs: sorted({str(a).strip().lower() for c in cs for a in (c.get("about") or [])[:2] if str(a).strip()})
            things = sorted({a for cs in claims_left.values() for a in about(cs)})
            facts = dict(zip(things, await asyncio.gather(*(akp.facts_about(t) for t in things))))
            ask = [{"i": k, "claims": [c.get("claim", "") for c in claims_left[k]],
                    "facts": [f for a in about(claims_left[k]) for f in facts.get(a, [])][:60]}
                   for k in range(len(pack)) if claims_left.get(k)]
            verdicts = dict(sure)
            self.usage.akp_checks += len(ask)
            if ask:
                judged = await self._json(VERDICT_PROMPT + "\n\nROWS:\n" + json.dumps(ask, ensure_ascii=False))
                verdicts.update({r.get("i"): r for r in judged.get("rows", []) if isinstance(r, dict)})
        except Exception as e:
            log.warning("fact check failed: %s", e)
            return
        for k, (i, h, _) in enumerate(pack):
            v = verdicts.get(k) or {}
            # a contradiction must point at the AKP fact it rests on
            contradicted = bool(v.get("contradicted")) and bool(str(v.get("conflicting_fact") or "").strip())
            res = {"factual": not contradicted,
                   "supported": bool(claims.get(k)) and bool(v.get("supported", False)), "note": v.get("note", "")}
            self.factual_cache[h] = res
            out[i] = res[mode]


class Akp:
    """AKP read directly: what is known about a thing, in short statements. Each thing is looked up once."""

    def __init__(self, session):
        self.s = session
        self.sem = asyncio.Semaphore(12)
        self.cache: dict[str, list[str]] = {}

    async def call(self, tool: str, args: dict) -> dict:
        async with self.sem:
            r = await self.s.call_tool(tool, {**args, "model": config.gemini_model()})
        try:
            return json.loads(r.content[0].text)
        except (ValueError, IndexError, AttributeError):
            return {}

    LOOKUP_SECONDS = 8   # AKP reads an unknown thing's article on demand (up to a minute): not worth the wait here

    async def facts_about(self, thing: str) -> list[str]:
        if thing in self.cache:
            return self.cache[thing]
        try:
            out = await asyncio.wait_for(self._facts_about(thing), self.LOOKUP_SECONDS)
        except (asyncio.TimeoutError, Exception):
            out = []
        self.cache[thing] = out
        return out

    async def _facts_about(self, thing: str) -> list[str]:
        found = (await self.call("search", {"q": thing, "limit": 5})).get("concepts") or []
        want = re.sub(r"[^a-z0-9]+", "_", thing).strip("_")
        best = sorted(found, key=lambda c: (c.get("id") != want, -(c.get("facts") or 0)))[:1]
        out = []
        for c in best:
            for f in (await self.call("find_facts", {"subject": c["id"], "limit": 40})).get("facts") or []:
                if f.get("statement"):
                    out.append(f["statement"])
        return out


CLAIMS_PROMPT = """For each text below, list its two most important claims of fact about real things that a
knowledge base could check (who did what, when, where, what something is, what causes or treats what). Skip
opinions, fiction and instructions. For each claim give the things it is about: one or two short names, as a
person would search for them (e.g. "madrid", "lisinopril", "world war ii"), and your own verdict: "true" or
"false" only when you are certain (a well-known fact, or a plain error), otherwise "unsure".
Reply with JSON only: {"rows": [{"i": 0, "claims": [{"claim": "...", "about": ["...", "..."], "verdict": "true" | "false" | "unsure"}]}, ...]}
A text with no such claims has "claims": []."""

VERDICT_PROMPT = """For each row, judge its claims using only the facts listed with it, which come from the Agent
Knowledge Protocol. A claim is contradicted when a fact states something incompatible with it (e.g. a different
capital, date or cause). A claim is supported when the facts state it. A claim the facts say nothing about is
neither: never use your own knowledge.
Missing information never contradicts anything.
Reply with JSON only: {"rows": [{"i": 0, "contradicted": true or false, "conflicting_fact": "the listed fact that
contradicts a claim, copied exactly, or empty", "supported": true when every claim is supported, "note": "one short
sentence"}, ...]}"""


def b64(b: bytes) -> str:
    return base64.b64encode(b).decode()
