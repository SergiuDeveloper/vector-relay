"""The compiler: a constitution in free text becomes a DQL program, written by Gemini and checked by
the DQL parser. When the parser or the schema check rejects it, the error goes back to Gemini."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import tempfile
import re

from google.genai import types

import config
import dql
import local_llm
from data_io import to_json_row
from teacher import RateLimited, client, with_backoff

log = logging.getLogger("vector_relay.compiler")

SYSTEM = f"""You translate a data curator's constitution, written in plain language, into DQL.

{dql.HELP}

Rules for writing DQL:
- Use only the dataset's columns and columns you DERIVE. Name columns exactly, in braces.
- Write each condition as one short, clear sentence about named columns, in English, true or false
  for one row. Split compound requirements into separate sentences joined with AND / OR / NOT.
- Use comparisons, LENGTH and WORDS for anything measurable from the data itself, instead of a sentence.
- When a column holds a few fixed values (a rating, a label, a language code; the column list shows them), select
  rows with a comparison on that column, never with a sentence. Values that carry a number ("1 star" to "5 stars",
  "grade 3") compare as that number: "three stars or more" is {{label}} >= 3. Otherwise use = or IN over the
  exact values, including every value that qualifies.
- Conditions on the data itself (comparisons, LENGTH, WORDS) are free and run first; sentences are slow. Put them
  first in an AND, then the sentences.
- Use FACTUAL({{column}}) only when the constitution asks for factual, accurate or true content, and
  SUPPORTED({{column}}) only when it asks for claims that are proved or verified. Both work on text columns only,
  and are slow: never add them unasked, put them last in an AND, after every cheaper condition.
- Use DERIVE for every new column the constitution asks for, and DROP or KEEP for columns it removes.
- Use DEDUP {{column}} only when the constitution asks to remove duplicates or near-duplicates (same content, reworded
  or repeated). Add ABOVE with a similarity from 0.5 to 1 only if it says how close counts as a duplicate; the default
  is 0.95. Dedup the column that holds the content (the text, image, audio or video), and only once.
- Put a short comment line (--) above each statement saying which part of the constitution it serves.
- Reply with the DQL program only, with no Markdown fences and no explanation."""


def schema_text(schema: dict, sample: list[dict], labels: dict | None = None) -> str:
    lines = []
    for k, v in schema.items():
        line = f"- {k} ({v})"
        vals = {str(r.get(k)) for r in sample if r.get(k) is not None and not isinstance(r.get(k), dict)}
        if labels and labels.get(k):   # a label column: every value it can take
            line += "; its values, all of them: " + ", ".join(repr(x) for x in labels[k])
        elif v in ("text", "number", "boolean") and vals and len(vals) <= 12 and all(len(x) <= 40 for x in vals) \
                and len(vals) < max(2, len(sample)):
            line += "; values seen in a sample (there may be others): " + ", ".join(repr(x) for x in sorted(vals))
        lines.append(line)
    cols = "\n".join(lines)
    rows = []
    for r in sample[:3]:
        jr = to_json_row(r, schema)
        rows.append(json.dumps({k: (f"<{schema[k]}>" if schema.get(k) in ("image", "audio", "video") else (str(v)[:300] if v is not None else None))
                                for k, v in jr.items()}, ensure_ascii=False))
    return f"Columns:\n{cols}\n\nSample rows:\n" + "\n".join(rows)


def clean(text: str) -> str:
    text = (text or "").strip()
    m = re.match(r"^```[a-zA-Z]*\n(.*?)\n```$", text, re.S)
    return (m.group(1) if m else text).strip()


async def claude_code(msgs: list[tuple[str, str]]) -> str | None:
    """Ask the Claude Code CLI on this machine (`claude -p`, no tools) to write the program. None if it isn't
    installed, is turned off (VECTOR_RELAY_CLAUDE=off) or fails."""
    exe = shutil.which("claude")
    if not exe or os.environ.get("VECTOR_RELAY_CLAUDE", "") == "off":
        return None
    convo = "\n\n".join(f"{'Request' if r == 'user' else 'Your earlier reply'}:\n{t}" for r, t in msgs)
    try:
        proc = await asyncio.create_subprocess_exec(
            exe, "-p", "--model", os.environ.get("VECTOR_RELAY_CLAUDE_MODEL", "sonnet"), "--tools", "",
            "--system-prompt", SYSTEM + "\nReply with the DQL program only, no explanation and no code fences.",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            cwd=tempfile.gettempdir())
        out, err = await asyncio.wait_for(proc.communicate(convo.encode()), 180)
    except Exception:
        log.exception("claude code failed")
        return None
    if proc.returncode != 0 or not out.strip():
        log.warning("claude code exited %s: %s", proc.returncode, err.decode()[:300])
        return None
    return out.decode()


def name_the_column(src: str, schema: dict) -> str:
    """Mend two slips a smaller model makes. A new column's description that names no column, when the data has just
    one text column, is about that one:
    'TEXT("a summary of the review")' becomes 'TEXT("a summary of the review ({text})")'."""
    # TEXT given a list of choices is a CATEGORY
    src = re.sub(r'AS\s+TEXT(\s*\(\s*"[^"]*"\s*,\s*\[)', r'AS CATEGORY\1', src)
    # and a CATEGORY's labels are written in single quotes
    src = re.sub(r'(AS\s+CATEGORY\s*\(\s*"[^"]*"\s*,\s*)\[([^\]]*)\]',
                 lambda m: m.group(1) + "[" + re.sub(r'"([^"\']*)"', r"'\1'", m.group(2)) + "]", src)
    text_cols = [c for c, t in schema.items() if t == "text"]
    if len(text_cols) != 1:
        return src
    col = text_cols[0]

    def fix(m):
        desc = m.group(2)
        return m.group(0) if "{" in desc else f'{m.group(1)}"{desc} ({{{col}}})"'
    return re.sub(r'(AS\s+(?:TEXT|CATEGORY|BOOLEAN|NUMBER)\s*\(\s*)"([^"]*)"', fix, src)


async def compile_constitution(constitution: str, schema: dict, sample: list[dict], labels: dict | None = None) -> dict:
    prompt = f"{schema_text(schema, sample, labels)}\n\nConstitution:\n{constitution.strip()}"
    history = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]
    cfg = types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0.1,
                                      thinking_config=types.ThinkingConfig(thinking_level="LOW"))
    last_err = None
    usage = {"tokens_in": 0, "tokens_out": 0}
    for _ in range(3):
        try:
            resp = await with_backoff(lambda: client().aio.models.generate_content(model=config.gemini_model(), contents=history, config=cfg),
                                      tries=4, fail_fast=local_llm.available())
            if resp.usage_metadata:
                usage["tokens_in"] += resp.usage_metadata.prompt_token_count or 0
                usage["tokens_out"] += (resp.usage_metadata.candidates_token_count or 0) + (resp.usage_metadata.thoughts_token_count or 0)
            reply = resp.text
        except RateLimited:
            # Gemini is rate-limited: Claude Code writes the program, or, without it, the local language model. The
            # parser checks either the same way.
            msgs = [("user" if c.role == "user" else "assistant", "".join(p.text or "" for p in c.parts)) for c in history]
            reply = await claude_code(msgs)
            if reply is None:
                reply = await asyncio.to_thread(local_llm.generate, SYSTEM, msgs, 768)
        src = name_the_column(clean(reply), schema)
        try:
            prog = dql.parse(src)
            problems = dql.validate(prog, schema)
            if not problems:
                return {"dql": src, "program": prog.to_json(), "usage": usage}
            last_err = "; ".join(problems)
        except dql.DQLError as e:
            last_err = str(e)
        history.append(types.Content(role="model", parts=[types.Part.from_text(text=src)]))
        history.append(types.Content(role="user", parts=[types.Part.from_text(
            text=f"That program is not valid: {last_err}. Reply with the corrected DQL program only.")]))
    raise ValueError(f"Could not write a valid program: {last_err}")
