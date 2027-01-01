"""The loop: filter and transform rows with decision models, and Gemini where they are unsure.

There is no separate training phase. The same pass over the dataset trains the decision models and
uses them: at the start Gemini answers almost everything, and as each model earns trust it takes
over its concept, so Gemini's share falls as the run goes on.

The filter is evaluated in three-valued logic. Cheap leaves (comparisons) are computed first, then
every model leaf's confident answers; a row whose result is already settled sends nothing to
Gemini, and leaves are resolved one at a time, so an AND whose first sentence is false never asks
about the second.
"""
from __future__ import annotations

import asyncio
import io
import logging
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

import dql
import sharing
from decision import REGISTRY, TRAINER, DecisionModel, choose_backbone, kev_fits
from encoders import as_text, features, image_bytes, slot_dim, to_pil
from teacher import Task, Teacher

log = logging.getLogger("vector_relay.engine")

CLAIMS = ("{{{col}}} states specific facts about real things that could be checked against a knowledge base "
          "(who did what, when, where, what something is or causes), not only opinions, fiction, instructions or chat")

KIND_OF = {"boolean": "binary", "category": "multiclass", "number": "regression", "text": "text"}


@dataclass
class Concept:
    node_id: str
    kind: str                    # binary | multiclass | regression | text
    type: str                    # sentence | factual | derive
    text: str                    # the sentence as written, with column names
    columns: list[str]
    column_types: list[str]
    labels: list[str] = field(default_factory=list)
    mode: str | None = None      # factual | supported
    model: DecisionModel | None = None
    fallback: tuple | None = None   # (key, spec) of a Kev model, for a rule the encoder can't learn well enough

    @property
    def task(self) -> Task:
        return Task(self.kind, self.text, self.columns, self.column_types, self.labels)


@dataclass
class Counters:
    rows_in: int = 0
    kept: int = 0
    dropped: int = 0
    model_decisions: int = 0
    gemini_decisions: int = 0
    audits: int = 0
    audit_agree: int = 0
    fact_checks: int = 0         # rows sent to AKP
    fact_skipped: int = 0        # rows with no checkable facts, not sent
    rate_limited: int = 0        # rows Gemini refused for its rate limit, answered by the rule's own model
    duplicates: int = 0          # rows DEDUP dropped as near-duplicates of a kept row


class Runner:
    """Runs one DQL program over batches of rows, for a job."""

    def __init__(self, program: dql.Program, schema: dict[str, str], project_id: str, batch_api: bool = False):
        self.p = program
        self.schema = dict(schema)
        self.project_id = project_id
        self.teacher = Teacher(batch=batch_api)
        self.c = Counters()
        self.per_concept: dict[str, dict] = {}
        self.concepts: dict[str, Concept] = {}
        self.dedup = None   # a Deduper, set by start_dedup() when the program has DEDUP
        self.calibrated: dict[str, int] = {}   # rows the local language model has labelled per rule in this run
        # audio is read as the speech in it: rules on an audio column see its transcript, as text
        self.audio = [c for c, t in schema.items() if t == "audio"]
        types_ = {c: ("text" if t == "audio" else t) for c, t in schema.items()}
        for d in program.derives:
            v = d["value"]
            if v["type"] == "model":
                self._concept(v["id"], KIND_OF[v["kind"]], "derive", v["text"], v["columns"], types_, v.get("labels"))
            elif v["type"] == "factual":
                self._concept(v["id"], "binary", "factual", v["column"], [v["column"]], types_, mode=v["mode"])
            types_[d["name"]] = dql.derive_type(v, types_)
        self.types = types_
        if program.filter:
            for n in dql.walk(program.filter):
                if n["type"] == "sentence":
                    self._concept(n["id"], "binary", "sentence", n["text"], n["columns"], types_)
                elif n["type"] == "factual":
                    self._concept(n["id"], "binary", "factual", n["column"], [n["column"]], types_, mode=n["mode"])
        # derives the filter needs are computed first; the rest only for rows that are kept
        need = dql.referenced_columns(program.filter) if program.filter else set()
        self.pre, self.post = [], []
        names = {d["name"] for d in program.derives}
        for d in reversed(program.derives):
            if d["name"] in need:
                self.pre.append(d)
                need |= set(dql.value_columns(d["value"])) & names
            else:
                self.post.append(d)
        self.pre.reverse()
        self.post.reverse()

    def _concept(self, node_id, kind, type_, text, columns, types_, labels=None, mode=None):
        ctypes = [(types_.get(c) if types_.get(c) in ("image", "audio", "video", "number") else "text") for c in columns]
        c = Concept(node_id, kind, type_, text, columns, ctypes, labels or [], mode)
        if kind != "text":
            if type_ == "factual":
                # Kev answers this question itself once it has learned it, so only rows it is unsure of are checked
                template = ("{0} states nothing false about real things" if mode == "factual"
                            else "every factual claim in {0} is a well-established fact")
                title = f"{mode.upper()}: checked with the Agent Knowledge Protocol"
            else:
                template, title = dql.concept_template(text), dql.concept_template(text)
            backbone = choose_backbone(type_, kind, ctypes)
            key = dql.concept_key(f"{backbone}:{type_}:{kind}", template, ctypes, labels)
            spec = {"kind": kind, "type": type_, "template": template, "title": title, "slot_types": ctypes,
                    "labels": labels or [], "backbone": backbone, "dim": sum(slot_dim(t) for t in ctypes)}
            # a rule worded differently that means the same as one already learned uses that rule's model
            key = sharing.shared_key(key, spec)
            c.model = REGISTRY.get(key, spec)
            with c.model.lock:
                c.model.projects.add(self.project_id)
            if backbone == "mlp" and kev_fits(kind, ctypes):
                kkey = dql.concept_key(f"kev:{type_}:{kind}", template, ctypes, labels)
                kspec = {**spec, "backbone": "kev", "dim": 0}
                c.fallback = (sharing.shared_key(kkey, kspec), kspec)
        self.concepts[node_id] = c
        if type_ == "factual":
            # Most text can't be fact-checked at all (a poem, an opinion, a recipe), and a check through AKP is slow.
            # A rule of its own decides first whether the row states checkable facts; only those rows are checked.
            self._concept(node_id + ":claims", "binary", "sentence", CLAIMS.format(col=columns[0]), columns, types_)
        self.per_concept.setdefault(node_id, {"title": text, "type": type_, "kind": kind, "model": c.model.key if c.model else None,
                                              "model_decisions": 0, "gemini_decisions": 0, "audits": 0, "audit_agree": 0})

    # ---------- deciding one concept on some rows
    def use_fallback(self, c: Concept):
        key, spec = c.fallback
        c.model, c.fallback = REGISTRY.get(key, spec), None
        with c.model.lock:
            c.model.projects.add(self.project_id)
        self.per_concept[c.node_id]["model"] = c.model.key if c.node_id in self.per_concept else None
        log.info("rule %r moves to Kev: the encoder could not learn it well enough", c.text[:60])

    def fast(self, c: Concept, rows: list[dict]):
        """The decision model's answers: (values, sure mask, use mask, features, audit mask).
        `sure` is where the model is confident; `use` is where it is also trusted to answer."""
        n = len(rows)
        if c.model is not None and c.fallback and c.model.status() == "benched":
            self.use_fallback(c)
        if c.model is None or not rows or not c.model.trusted():
            # a model not yet trusted is never waited on: Gemini answers, and the model learns in the background
            z = np.zeros(n, bool)
            return [None] * n, z, z, None, z
        X = c.model.featurize(rows, c.columns, c.column_types)
        vals, _, sure = c.model.predict(X)
        use = sure & c.model.trusted()
        rate = c.model.audit_rate()
        audit = np.array([bool(u and random.random() < rate) for u in use], dtype=bool)
        return vals, sure, use, X, audit

    def calibrate(self, c: Concept, rows: list[dict], labels: list):
        """Teach the rule's model a calibration sample, and wait for the round, so it can answer the next rows."""
        pairs = [(r, v) for r, v in zip(rows, labels) if v is not None]
        if not pairs:
            return
        X = c.model.featurize([r for r, _ in pairs], c.columns, c.column_types)
        c.model.learn(X, [v for _, v in pairs])
        TRAINER.idle(60)
        c.model.refit()   # a model that answers its calibration rows badly trains again before it answers

    def local_answers(self, c: Concept, rows: list[dict]) -> list:
        """The rule's model's best answer for each row, however sure it is (None if it has learned nothing yet)."""
        try:
            # a model not yet trusted answers unchecked here, so it must at least answer its own labels well
            if not c.model.trusted() and not c.model.refit():
                log.warning("rule %r: its model does not fit its labels yet, so the local language model answers", c.text[:60])
                return [None] * len(rows)
            X = c.model.featurize(rows, c.columns, c.column_types)
            vals, _, _ = c.model.predict(X)
            return list(vals) if len(vals) else [None] * len(rows)
        except Exception:
            log.exception("local answers failed for %s", c.model.key)
            return [None] * len(rows)

    def fast_on(self, c: Concept, rows: list[dict], idx: list[int]):
        """fast() on the rows at idx only, spread back over all rows; the last item says which rows were read."""
        n = len(rows)
        vals, sure, use, audit, have = [None] * n, np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
        X = None
        if idx:
            v, s_, u, x, a = self.fast(c, [rows[i] for i in idx])
            for j, i in enumerate(idx):
                vals[i] = v[j]
            sure[idx], use[idx], audit[idx], have[idx] = s_, u, a, True
            if x is not None:
                X = np.zeros((n,) + x.shape[1:], x.dtype)
                X[idx] = x
        return vals, sure, use, X, audit, have

    async def teach(self, c: Concept, rows: list[dict]) -> list:
        if c.type == "factual":
            return await self.check_facts(c, rows)
        return await self.teacher.label(c.task, rows)

    async def check_facts(self, c: Concept, rows: list[dict]) -> list:
        """FACTUAL / SUPPORTED on rows: only rows that state checkable facts go to AKP. A row with none has nothing
        contradicted (FACTUAL is true) and nothing proved (SUPPORTED is false)."""
        gate = self.concepts.get(c.node_id + ":claims")
        claims = (await self.resolve(gate, rows))[0] if gate else [True] * len(rows)
        out = [c.mode == "factual"] * len(rows)
        check = [i for i, v in enumerate(claims) if v is not False]   # unsure: check it
        self.c.fact_checks += len(check)
        self.c.fact_skipped += len(rows) - len(check)
        if check:
            got = await self.teacher.factual([as_text(rows[i].get(c.columns[0])) for i in check], c.mode)
            for i, v in zip(check, got):
                out[i] = v
        return out

    async def resolve(self, c: Concept, rows: list[dict], needed: list[int] | None = None,
                      fast_cache: dict | None = None) -> tuple[list, list[str]]:
        """Values for the rows at `needed` (all rows by default) and where each came from."""
        idx = list(range(len(rows))) if needed is None else needed
        if not idx:
            return [None] * len(rows), [""] * len(rows)
        sub = [rows[i] for i in idx]
        if fast_cache is not None and c.node_id in fast_cache:
            vals_all, sure_all, use_all, X_all, audit_all, have = fast_cache[c.node_id]
            missing = [i for i in idx if not have[i]]
            if missing:   # rows the model has not read yet (audits of rows decided later): read them now
                m = await asyncio.to_thread(self.fast_on, c, rows, missing)
                for i in missing:
                    vals_all[i] = m[0][i]
                sure_all[missing], use_all[missing], audit_all[missing], have[missing] = m[1][missing], m[2][missing], m[4][missing], True
                if m[3] is not None:
                    if X_all is None:
                        X_all = np.zeros_like(m[3])
                        fast_cache[c.node_id] = (vals_all, sure_all, use_all, X_all, audit_all, have)
                    X_all[missing] = m[3][missing]
            vals = [vals_all[i] for i in idx]
            sure, use, audit = sure_all[idx], use_all[idx], audit_all[idx]
            X = X_all[idx] if X_all is not None else None
        else:
            vals, sure, use, X, audit = await asyncio.to_thread(self.fast, c, sub)
        ask = [j for j in range(len(sub)) if not use[j] or audit[j]]
        teacher_vals = await self.teach(c, [sub[j] for j in ask]) if ask else []
        # the local language model's answers are used, but never teach a model or count toward its trust
        untaught = {ask[k] for k in getattr(self.teacher, "answered_locally", set()) if k < len(ask)}
        local = set()
        if ask and c.type != "factual" and self.teacher.limited:
            # Gemini refused these rows for its rate limit: the rule's own model answers them at once, sure or not,
            # rather than the run waiting. They teach the model nothing, since no one checked them.
            lim = [ask[k] for k in sorted(self.teacher.limited) if k < len(ask)]
            self.teacher.limited = set()
            if c.model is not None and lim:
                m_vals = await asyncio.to_thread(self.local_answers, c, [sub[j] for j in lim])
                for j, v in zip(lim, m_vals):
                    if v is not None:
                        vals[j] = v
                        local.add(j)
                self.c.rate_limited += len(local)
            # The local language model is slow, so it is not asked for every row: it calibrates each rule on its first
            # rate-limited rows, up to CALIBRATION_ROWS, and from then on the rule's model answers alone.
            done = max(self.calibrated.get(c.node_id, 0), min(CALIBRATION_ROWS, c.model.n_labels if c.model else 0))
            wait = lim if done < CALIBRATION_ROWS else [j for j in lim if j not in local]
            if wait and c.model is not None:
                pos = {j: k for k, j in enumerate(ask)}
                # a model that has already learned this many rows (an earlier run, or before a restart) is calibrated
                self.calibrated.setdefault(c.node_id, min(CALIBRATION_ROWS, c.model.n_labels))
                left = CALIBRATION_ROWS - self.calibrated.get(c.node_id, 0)
                if left > 0:
                    sample = wait[:left]
                    self.calibrated[c.node_id] = self.calibrated.get(c.node_id, 0) + len(sample)
                    got = await self.teacher.label(c.task, [sub[j] for j in sample], patient=True)
                    for j, v in zip(sample, got):
                        teacher_vals[pos[j]] = v
                    untaught |= set(sample)   # taught here, directly; trust is still only earned against Gemini
                    local -= set(sample)       # while calibrating, the local language model's answer is the one used
                    await asyncio.to_thread(self.calibrate, c, [sub[j] for j in sample], got)
                    wait = [j for j in wait if j not in sample]
                if wait:
                    m_vals = await asyncio.to_thread(self.local_answers, c, [sub[j] for j in wait])
                    for j, v in zip(wait, m_vals):
                        if v is not None:
                            vals[j] = v
                            local.add(j)
                    self.c.rate_limited += sum(1 for v in m_vals if v is not None)
                    # rows the rule's model could not answer go to the local language model: slow, but right
                    rest = [j for j, v in zip(wait, m_vals) if v is None]
                    if rest:
                        got = await self.teacher.label(c.task, [sub[j] for j in rest], patient=True)
                        for j, v in zip(rest, got):
                            teacher_vals[pos[j]] = v
                        untaught |= set(rest)
        out_vals, out_src = [None] * len(rows), [""] * len(rows)
        stats = self.per_concept[c.node_id]
        tv_by_j = dict(zip(ask, teacher_vals))
        for j, i in enumerate(idx):
            if (use[j] and not audit[j]) or j in local:
                out_vals[i], out_src[i] = vals[j], "model"
            else:
                out_vals[i], out_src[i] = tv_by_j.get(j), "gemini"
                if audit[j]:
                    stats["audits"] += 1
                    self.c.audits += 1
                    if tv_by_j.get(j) == vals[j]:
                        stats["audit_agree"] += 1
                        self.c.audit_agree += 1
        n_model = sum(1 for s in out_src if s == "model")
        n_gem = sum(1 for i in idx if out_src[i] == "gemini")
        stats["model_decisions"] += n_model
        stats["gemini_decisions"] += n_gem
        self.c.model_decisions += n_model
        self.c.gemini_decisions += n_gem
        taught = [None if j in untaught or j in local else v for j, v in zip(ask, teacher_vals)]
        if c.model is not None and ask and X is None:
            learn_later(c, [sub[j] for j in ask], taught)
        elif c.model is not None and ask:
            Xa = X[ask]
            c.model.record_shadow([vals[j] for j in ask], sure[ask], taught)
            c.model.learn(Xa, taught)
            with c.model.lock:
                c.model.gemini += n_gem
                c.model.decisions += n_model
                c.model.audits += int(audit.sum())
        elif c.model is not None:
            with c.model.lock:
                c.model.decisions += n_model
        return out_vals, out_src

    # ---------- deterministic values
    def value(self, v: dict, row: dict):
        t = v["type"]
        if t == "literal":
            return v["value"]
        if t == "column":
            return row.get(v["name"])
        if t == "func":
            x = row.get(v["column"])
            if v["fn"] == "length":
                return len(as_text(x))
            if v["fn"] == "words":
                return len(as_text(x).split())
            if v["fn"] in ("width", "height"):
                try:
                    im = to_pil(x)
                    return im.width if v["fn"] == "width" else im.height
                except Exception:
                    return None
        return None

    def compare(self, n: dict, row: dict):
        a, b = self.value(n["left"], row), self.value(n["right"], row)
        op = n["op"]
        if a is None or b is None:
            return None
        try:
            if op == "IN":
                return a in b or as_text(a).lower() in [as_text(x).lower() for x in b]
            if op == "CONTAINS":
                return as_text(b).lower() in as_text(a).lower()
            if isinstance(a, str) and isinstance(b, str) and op in ("=", "!="):
                eq = a.strip().lower() == b.strip().lower()
                return eq if op == "=" else not eq
            if isinstance(a, bool) or isinstance(b, bool):
                eq = bool(a) == bool(b)
                return eq if op == "=" else not eq
            if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
                a, b = as_number(a), as_number(b)   # "4 stars" >= 3: the label's number
                if a is None or b is None:
                    return None
            return {"=": a == b, "!=": a != b, "<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[op]
        except (TypeError, ValueError):
            return None

    @staticmethod
    def kleene(n: dict, leaf: dict):
        t = n["type"]
        if t == "and":
            vals = [Runner.kleene(k, leaf) for k in n["children"]]
            return False if False in vals else (None if None in vals else True)
        if t == "or":
            vals = [Runner.kleene(k, leaf) for k in n["children"]]
            return True if True in vals else (None if None in vals else False)
        if t == "not":
            v = Runner.kleene(n["child"], leaf)
            return None if v is None else not v
        if t == "const":
            return n["value"]
        return leaf.get(n["id"])

    # ---------- derives
    async def derive(self, d: dict, rows: list[dict], sources: list[dict]):
        v, name = d["value"], d["name"]
        if v["type"] in ("model", "factual"):
            vals, src = await self.resolve(self.concepts[v["id"]], rows)
            for r, s, x, w in zip(rows, sources, vals, src):
                r[name] = x
                s[name] = w
        elif v["type"] == "image_op":
            for r in rows:
                r[name] = image_op(r.get(v["column"]), v)
        else:
            for r in rows:
                r[name] = self.value(v, r)

    # ---------- one batch
    async def process(self, rows: list[dict]) -> list[dict]:
        """Filter and transform a batch. Returns one result per input row:
        {"keep": bool, "row": transformed row or None, "why": {node_id: [value, source]}}."""
        return await self.finish(await self.select(rows))

    async def select(self, rows: list[dict]) -> dict:
        """Stage one: decide which rows are kept. A run does this a batch ahead of stage two (finish), which
        makes the new columns of the kept rows, so filtering never waits for column making."""
        rows = [dict(r) for r in rows]
        n = len(rows)
        self.c.rows_in += n
        if self.audio:
            await self.transcribe(rows)
        sources = [dict() for _ in rows]
        for d in self.pre:
            await self.derive(d, rows, sources)
        why = [dict() for _ in rows]
        keep = [True] * n
        if self.p.filter:
            leaf = [dict() for _ in rows]
            model_leaves = []
            for node in dql.walk(self.p.filter):
                if node["type"] == "compare":
                    for i, r in enumerate(rows):
                        leaf[i][node["id"]] = self.compare(node, r)
                        why[i][node["id"]] = [leaf[i][node["id"]], "rule"]
                elif node["type"] in ("sentence", "factual"):
                    model_leaves.append(node)
            # every decision model's confident answers first, only on rows still undecided: a row a cheap rule
            # (a column comparison, or an earlier model) has already settled is never read by the next model
            fast_cache = {}
            for node in model_leaves:
                c = self.concepts[node["id"]]
                open_ = [i for i in range(n) if self.kleene(self.p.filter, leaf[i]) is None]
                fast_cache[node["id"]] = await asyncio.to_thread(self.fast_on, c, rows, open_)
                vals, sure, use, X, audit, _ = fast_cache[node["id"]]
                for i in open_:
                    if use[i]:
                        leaf[i][node["id"]] = vals[i]
            # then Gemini, one leaf at a time, only where the row is still undecided
            model_leaves.sort(key=lambda nd: 1 if nd["type"] == "factual" else 0)
            for node in model_leaves:
                c = self.concepts[node["id"]]
                vals, _, use, X, audit, _ = fast_cache[node["id"]]
                undecided = [i for i in range(n) if self.kleene(self.p.filter, leaf[i]) is None]
                need = set(i for i in undecided if node["id"] not in leaf[i]) | set(i for i in range(n) if audit[i])
                # while a rule calibrates, it is also asked on rows the other rules already settled, so every rule
                # gets its calibration rows from the same first batch instead of waiting for rows that reach it
                done = max(self.calibrated.get(c.node_id, 0), min(CALIBRATION_ROWS, c.model.n_labels if c.model else 0))
                if done < CALIBRATION_ROWS:
                    extra = [i for i in range(n) if i not in need and node["id"] not in leaf[i]]
                    need |= set(extra[:max(0, CALIBRATION_ROWS - done - len(need))])
                need = sorted(need)
                if need:
                    got, src = await self.resolve(c, rows, need, fast_cache)
                    for i in need:
                        if got[i] is not None:
                            leaf[i][node["id"]] = bool(got[i])
                        why[i][node["id"]] = [got[i], src[i]]
                for i in range(n):
                    if use[i] and node["id"] not in why[i]:
                        why[i][node["id"]] = [vals[i], "model"]
                        self.per_concept[node["id"]]["model_decisions"] += 1
                        self.c.model_decisions += 1
                        if c.model is not None:
                            with c.model.lock:
                                c.model.decisions += 1
            for i in range(n):
                keep[i] = self.kleene(self.p.filter, leaf[i]) is True
        return {"rows": rows, "sources": sources, "keep": keep, "why": why}

    async def transcribe(self, rows: list[dict]):
        """Put each audio column's transcript in its place for deciding; the audio itself comes back in the output."""
        import speech
        cells = [(r, c) for r in rows for c in self.audio if r.get(c) is not None]
        texts = await asyncio.gather(*(asyncio.to_thread(speech.speech_text, r[c]) for r, c in cells))
        for (r, c), t in zip(cells, texts):
            r.setdefault("__audio", {})[c] = r[c]
            r[c] = t

    async def drop_duplicates(self, keep: list, why: list, kept_rows: list[dict]):
        """DEDUP on the rows about to be kept: near-duplicates of a row kept before are dropped (audio is compared
        by the speech in it). Returns keep, why and kept_rows without them."""
        col = self.p.dedup["column"]
        dup = await asyncio.to_thread(self.dedup.check, [r.get(col) for r in kept_rows])
        self.c.duplicates += sum(dup)
        keep, why = list(keep), list(why)
        k = 0
        for i in range(len(keep)):
            if keep[i]:
                if dup[k]:
                    keep[i] = False
                    why[i] = {**why[i], "near-duplicate of a kept row": (True, "rule")}
                k += 1
        return keep, why, [r for r, d in zip(kept_rows, dup) if not d]

    async def finish(self, st: dict) -> list[dict]:
        """Stage two: make the new columns of the kept rows, and shape the results."""
        rows, sources, keep, why = st["rows"], st["sources"], st["keep"], st["why"]
        n = len(rows)
        kept_rows = [r for r, k in zip(rows, keep) if k]
        # DEDUP before making new columns, so none are made for a duplicate; after, if it compares a new column
        late = self.dedup is not None and self.p.dedup["column"] in {d["name"] for d in self.post}
        if self.dedup is not None and not late and kept_rows:
            keep, why, kept_rows = await self.drop_duplicates(keep, why, kept_rows)
        kept_src = [s for s, k in zip(sources, keep) if k]
        # new columns that use only the row's own columns are made at the same time; one that uses another waits for it
        todo = list(self.post)
        while todo:
            names = {d["name"] for d in todo}
            ready = [d for d in todo if not (set(dql.value_columns(d["value"])) & (names - {d["name"]}))] or todo[:1]
            await asyncio.gather(*(self.derive(d, kept_rows, kept_src) for d in ready))
            todo = [d for d in todo if d not in ready]
        if late and kept_rows:
            keep, why, kept_rows = await self.drop_duplicates(keep, why, kept_rows)
        out, j = [], 0
        for i in range(n):
            if keep[i]:
                r = shape({**kept_rows[j], **kept_rows[j].pop("__audio", {})}, self.p)
                j += 1
                out.append({"keep": True, "row": r, "why": why[i]})
            else:
                out.append({"keep": False, "row": None, "why": why[i]})
        self.c.kept += sum(keep)
        self.c.dropped += n - sum(keep)
        return out

    def start_dedup(self, path, kept: int = 0):
        """Turn on DEDUP for this run; `path` keeps the kept rows' vectors, so a resumed run remembers them."""
        from dedup import Deduper
        if self.p.dedup:
            kind = self.types.get(self.p.dedup["column"], "text")
            self.dedup = Deduper(path, kind if kind in ("image", "video") else "text", self.p.dedup["above"], kept)

    def output_schema(self) -> dict[str, str]:
        cols = {c: ("audio" if c in self.audio else t) for c, t in self.types.items()}
        if self.p.keep:
            cols = {k: v for k, v in cols.items() if k in self.p.keep}
        for c in self.p.drop:
            cols.pop(c, None)
        return cols


CALIBRATION_ROWS = 128           # rows the local language model labels per rule (one batch), while Gemini is
                                 # rate-limited; after that the rule's model answers alone

# ---------- learning off the run's path
LEARN_SAMPLE = 48                 # rows a model not yet trusted reads per batch, to learn and to be scored
_LEARNER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="learn")
_PENDING: dict[str, int] = {}
_PENDING_LOCK = threading.Lock()


def learn_later(c, rows: list[dict], labels: list):
    """Teach a model Gemini's answers without the run waiting: it reads a sample of the rows in the background.
    Each row is scored before the model learns it, so its agreement is measured on rows it has not seen: the
    held-out check that decides when it is trusted to answer."""
    pairs = [(r, v) for r, v in zip(rows, labels) if v is not None]
    if not pairs:
        return
    m = c.model
    with _PENDING_LOCK:
        if _PENDING.get(m.key, 0) >= 2:   # already behind: skip this batch rather than pile up work
            return
        _PENDING[m.key] = _PENDING.get(m.key, 0) + 1
    if len(pairs) > LEARN_SAMPLE:
        pairs = random.sample(pairs, LEARN_SAMPLE)

    def work():
        try:
            X = m.featurize([r for r, _ in pairs], c.columns, c.column_types)
            vals, _, sure = m.predict(X)
            if len(vals):
                m.record_shadow(vals, sure, [v for _, v in pairs])
            m.learn(X, [v for _, v in pairs])
        except Exception:
            log.exception("background learning failed for %s", m.key)
        finally:
            with _PENDING_LOCK:
                _PENDING[m.key] -= 1
    _LEARNER.submit(work)


_NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")


def as_number(x):
    """A value as a number: numbers as they are, text by its first number ("4 stars" is 4, "$1,200" is 1200)."""
    if isinstance(x, bool):
        return float(x)
    if isinstance(x, (int, float)):
        return x
    m = _NUM.search(str(x).replace(",", ""))
    return float(m.group()) if m else None


def shape(row: dict, p: dql.Program) -> dict:
    if p.keep:
        row = {k: v for k, v in row.items() if k in p.keep}
    for c in p.drop:
        row.pop(c, None)
    return row


def image_op(v, node: dict):
    try:
        im = to_pil(v)
    except Exception:
        return None
    from PIL import Image
    if node["op"] == "grayscale":
        im = im.convert("L")
    elif node["op"] == "resize":
        s = node.get("size", 256)
        im.thumbnail((s, s), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return {"bytes": buf.getvalue(), "path": None}


def run_sync(coro):
    return asyncio.run(coro)


__all__ = ["Runner", "image_bytes"]
