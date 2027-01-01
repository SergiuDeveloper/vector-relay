"""Sharing decision models by meaning, not only by wording.

Every decision model is already shared by every project and account: a rule's model is found by its wording (the
sentence with its columns replaced by slots). This module also finds one for a rule worded differently that means the
same thing, so "{text} is an ad" starts where "{text} is an advertisement" already got to.

A new rule is compared with the rules that already have a model of the same kind (same backbone, answer type, column
types and labels). The closest wordings by the text encoder are shortlisted, and a language model is asked whether
the two keep exactly the same rows. Embeddings alone would match "is an ad" with "is not an ad". Only a yes makes the
new rule use the existing model; every answer is remembered, so each pair is asked once.
"""
from __future__ import annotations

import json
import logging
import re
import threading

import numpy as np

import config
from config import MODELS_DIR

log = logging.getLogger("vector_relay.sharing")

SHORTLIST = 3          # candidates asked about per new rule
MIN_SIMILARITY = 0.88  # cosine of the two wordings by the text encoder, before a language model is asked
ALIASES = MODELS_DIR / "aliases.json"   # {"same": {new key: model key}, "asked": ["key|key", ...]}
_lock = threading.Lock()

ASK = """Two filtering rules are applied to a record. In each, {{0}} stands for the same column of the record.

Rule A: "{a}"
Rule B: "{b}"

Would the two rules give the same answer for every record (both true, or both false)? Wording may differ; meaning
may not: a negation, a stricter or looser condition, or a different subject means "no".
Reply with JSON only: {{"same": true}} or {{"same": false}}."""


def _read() -> dict:
    try:
        d = json.loads(ALIASES.read_text())
        return {"same": dict(d.get("same") or {}), "asked": set(d.get("asked") or [])}
    except (OSError, ValueError):
        return {"same": {}, "asked": set()}


def _write(d: dict):
    tmp = ALIASES.with_suffix(".tmp")
    tmp.write_text(json.dumps({"same": d["same"], "asked": sorted(d["asked"])}))
    tmp.replace(ALIASES)


def _comparable(a: dict, b: dict) -> bool:
    return all(a.get(k) == b.get(k) for k in ("kind", "type", "backbone", "slot_types")) \
        and sorted(a.get("labels") or []) == sorted(b.get("labels") or [])


def _models() -> list[tuple[str, dict, int]]:
    out = []
    for d in MODELS_DIR.iterdir():
        try:
            meta = json.loads((d / "meta.json").read_text())
        except (OSError, ValueError):
            continue
        out.append((d.name, meta.get("spec") or {}, int(meta.get("n_labels") or 0)))
    return out


def _same_meaning(a: str, b: str) -> bool | None:
    """A language model's answer to whether the two rule templates mean the same; None if none could answer."""
    prompt = ASK.format(a=a, b=b)
    reply = None
    try:
        from google.genai import types
        import teacher
        cfg = types.GenerateContentConfig(temperature=0, response_mime_type="application/json",
                                          thinking_config=types.ThinkingConfig(thinking_level="LOW"))
        reply = teacher.client().models.generate_content(model=config.gemini_model(), contents=prompt, config=cfg).text
    except Exception as e:   # quota, network: the local language model answers instead
        log.info("sharing: Gemini could not compare two rules (%s); asking the local model", type(e).__name__)
        try:
            import local_llm
            if local_llm.available():
                reply = local_llm.generate("You compare the meaning of two rules.", [("user", prompt)], 32)
        except Exception:
            log.exception("sharing: the local language model could not compare two rules")
    if not reply:
        return None
    m = re.search(r'"same"\s*:\s*(true|false)', reply, re.I)
    return (m.group(1).lower() == "true") if m else None


def shared_key(key: str, spec: dict) -> str:
    """The key of the model this rule should use: its own if it has one (or no other rule means the same), else that
    of an existing rule with the same meaning."""
    if (MODELS_DIR / key / "meta.json").exists():
        return key
    with _lock:
        d = _read()
        if key in d["same"] and (MODELS_DIR / d["same"][key] / "meta.json").exists():
            return d["same"][key]
        others = [(k, s) for k, s, n in _models() if k != key and n > 0 and _comparable(s, spec)]
        others = [(k, s) for k, s in others if f"{key}|{k}" not in d["asked"]]
        if not others:
            return key
        try:
            from encoders import encode
            E = encode("text", [spec["template"]] + [s.get("template", "") for _, s in others])
        except Exception:
            log.exception("sharing: could not embed rule wordings")
            return key
        E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
        sims = E[1:] @ E[0]
        order = [i for i in np.argsort(-sims)[:SHORTLIST] if sims[i] >= MIN_SIMILARITY]
        for i in order:
            k, s = others[i]
            same = _same_meaning(spec["template"], s.get("template", ""))
            if same is None:        # nobody could answer: ask again another time
                continue
            d["asked"].add(f"{key}|{k}")
            if same:
                d["same"][key] = k
                _write(d)
                log.info("sharing: %r uses the model of %r", spec["template"][:60], s.get("template", "")[:60])
                return k
        _write(d)
        return key
