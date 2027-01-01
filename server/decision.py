"""Decision models: one small, fast model per concept, shared by every project and account.

A concept is a sentence ("{0} is written in Romanian"), a FACTUAL check, or a model-made column
(a BOOLEAN, CATEGORY or NUMBER DERIVE). Each concept has exactly one decision model, a singleton:
two projects that ask whether text is Romanian train and use the same model.

Text rules (yes/no checks and labels over text and numbers) are fine-tuned copies of Kev-0.8B's decision
head: Kev (an open Jev-style decision model) reads the row and the question once, and each rule trains its
own pointer head over Kev's hidden states, starting from Kev's own, so it can answer from the first row.
Rules over media, numeric outputs and fact checks use an ensemble of three small MLP heads on frozen encoder
features (CLIP for images and video frames, CLAP for audio, multilingual-e5 for text). A model answers only when
it is confident and when it has earned trust: its answers on rows that Gemini also labelled must
agree with Gemini often enough. Otherwise Gemini answers, and the label trains the model. Trusted
models still send a few of their answers to Gemini as audits, which keeps measuring them and keeps
them learning; a model whose agreement drops is benched until it recovers.

Fine-tuning never slows a run down. Every model keeps two copies of its heads: the run reads only the serving
copy, while a background trainer fine-tunes the other one on the labels the run hands over, then swaps its
weights into the serving copy. Handing labels over is only a list append.
"""
from __future__ import annotations

import copy
import json
import math
import queue
import os
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from config import CONFIDENCE, MIN_LABELS, MODELS_DIR, TRUST_ACCURACY, TRUST_EVIDENCE

HEADS = 3
BUFFER_MAX = 20_000
torch.set_num_threads(max(1, min(4, torch.get_num_threads())))


def make_head(d_in: int, d_out: int) -> nn.Module:
    return nn.Sequential(nn.Linear(d_in, 96), nn.GELU(), nn.Dropout(0.1), nn.Linear(96, d_out))


class DecisionModel:
    LR = 2e-3
    BUFFER = BUFFER_MAX

    def _make_heads(self) -> nn.ModuleList:
        return nn.ModuleList([make_head(self.dim, self.out) for _ in range(HEADS)])

    def featurize(self, rows: list[dict], columns: list[str], kinds: list[str]) -> np.ndarray:
        from encoders import features
        return features(rows, columns, kinds)

    def __init__(self, key: str, spec: dict):
        self.key = key
        self.spec = spec  # kind: binary|multiclass|regression, template, slot_types, labels, dim, title
        self.kind = spec["kind"]
        self.labels = spec.get("labels") or []
        self.dim = spec["dim"]
        self.out = {"binary": 1, "multiclass": len(self.labels), "regression": 1}[self.kind]
        self.lock = threading.RLock()
        self.heads = self._make_heads()                  # the training copy: only the trainer thread touches it
        self.opt = torch.optim.AdamW(self.heads.parameters(), lr=self.LR, weight_decay=1e-4)
        self.serve = copy.deepcopy(self.heads).eval()    # the serving copy: what runs read
        self.serve_lock = threading.Lock()
        self.serve_stats = (0.0, 1.0)                    # y_mean, y_std the serving copy was trained with
        self.served_labels = 0                           # labels the serving copy has learned from
        self.train_lock = threading.Lock()
        self.new_labels = 0                              # labels handed over since the last training round
        self.X = np.zeros((0, self.dim), np.float16)
        self.y = np.zeros((0,), np.float32)
        self.shadow = deque(maxlen=300)   # agreement with Gemini on rows the model was sure of
        self.by_class: dict[str, deque] = {}   # the same, split by Gemini's answer: a rule that mostly says no must
                                               # also be right when the answer is yes before it is trusted
        self.n_labels = 0
        self.decisions = 0                # answers given by the model
        self.gemini = 0                   # answers given by Gemini
        self.audits = 0
        self.projects = set()
        self.created = time.time()
        self.updated = self.created
        self.y_mean, self.y_std = 0.0, 1.0
        self.dirty = False

    # ---------- persistence
    @property
    def dir(self) -> Path:
        return MODELS_DIR / self.key

    def save(self):
        with self.lock:
            self.dir.mkdir(parents=True, exist_ok=True)
            with self.serve_lock:
                heads = copy.deepcopy(self.serve.state_dict())
            torch.save({"heads": heads, "X": torch.from_numpy(self.X), "y": torch.from_numpy(self.y)},
                       self.dir / "model.pt.tmp")
            (self.dir / "model.pt.tmp").replace(self.dir / "model.pt")
            meta = {"spec": self.spec, "shadow": list(self.shadow), "by_class": {k: list(v) for k, v in self.by_class.items()}, "n_labels": self.n_labels,
                    "decisions": self.decisions, "gemini": self.gemini, "audits": self.audits,
                    "projects": sorted(self.projects), "created": self.created, "updated": self.updated,
                    "y_mean": self.y_mean, "y_std": self.y_std}
            (self.dir / "meta.json").write_text(json.dumps(meta))
            self.dirty = False

    @classmethod
    def load(cls, key: str) -> "DecisionModel | None":
        d = MODELS_DIR / key
        if not (d / "meta.json").exists():
            return None
        meta = json.loads((d / "meta.json").read_text())
        m = model_class(meta["spec"])(key, meta["spec"])
        for k in ("n_labels", "decisions", "gemini", "audits", "created", "updated", "y_mean", "y_std"):
            setattr(m, k, meta.get(k, getattr(m, k)))
        m.shadow.extend(meta.get("shadow", []))
        m.by_class = {k: deque(v, maxlen=100) for k, v in (meta.get("by_class") or {}).items()}
        m.projects = set(meta.get("projects", []))
        if (d / "model.pt").exists():
            blob = torch.load(d / "model.pt", weights_only=True)
            m.heads.load_state_dict(blob["heads"])
            m.serve.load_state_dict(blob["heads"])
            m.X, m.y = blob["X"].numpy(), blob["y"].numpy()
        m.served_labels = m.n_labels
        m.serve_stats = (m.y_mean, m.y_std)
        return m

    # ---------- trust
    def agreement(self) -> float | None:
        return (sum(self.shadow) / len(self.shadow)) if self.shadow else None

    def balanced(self) -> bool:
        """Right on every answer it has been checked on, not only the common one: each answer with 5 or more checks
        agrees at least 80% of the time, and a yes/no rule has been checked on at least 5 yeses."""
        if self.kind == "regression":
            return True
        seen = {k: v for k, v in self.by_class.items() if len(v) >= 5}
        if any(sum(v) / len(v) < 0.8 for v in seen.values()):
            return False
        if self.kind == "binary":
            return "True" in seen
        return len(seen) >= 2

    def failing_class(self) -> bool:
        return any(len(v) >= 5 and sum(v) / len(v) < 0.8 for v in self.by_class.values())

    def trusted(self) -> bool:
        acc = self.agreement()
        return (self.n_labels >= MIN_LABELS and len(self.shadow) >= TRUST_EVIDENCE
                and acc is not None and acc >= TRUST_ACCURACY and self.balanced())

    def status(self) -> str:
        if self.n_labels < MIN_LABELS or len(self.shadow) < TRUST_EVIDENCE:
            return "learning"
        acc = self.agreement() or 0
        if acc >= TRUST_ACCURACY and not self.balanced() and not self.failing_class():
            return "learning"   # right so far, but not yet checked on enough of each answer: not a reason to replace it
        return "trusted" if self.trusted() else "benched"

    def audit_rate(self) -> float:
        acc = self.agreement() or 0
        n = len(self.shadow)
        if n < 100:
            return 0.15
        return 0.03 if acc >= 0.97 else 0.08

    # ---------- inference
    def _forward(self, X: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(np.asarray(X, np.float32))
        with torch.no_grad():
            return torch.stack([h(t) for h in self.serve])  # (H, n, out)

    def predict(self, X: np.ndarray) -> tuple[list, np.ndarray, np.ndarray]:
        """Returns (values, confidence in 0..1, confident mask)."""
        with self.serve_lock:
            n = len(X)
            if n == 0:
                return [], np.zeros(0), np.zeros(0, bool)
            if self.served_labels == 0:
                return [None] * n, np.zeros(n), np.zeros(n, bool)
            z = self._forward(X)
            y_mean, y_std = self.serve_stats
            if self.kind == "binary":
                p = torch.sigmoid(z[..., 0])          # (H, n)
                mean, spread = p.mean(0), p.std(0)
                conf = torch.maximum(mean, 1 - mean)
                ok = (conf >= CONFIDENCE) & (spread <= 0.15)
                vals = [bool(v) for v in (mean >= 0.5).tolist()]
            elif self.kind == "multiclass":
                p = torch.softmax(z, -1).mean(0)        # (n, k)
                conf, idx = p.max(-1)
                ok = conf >= CONFIDENCE
                vals = [self.labels[i] for i in idx.tolist()]
            else:
                y = z[..., 0] * y_std + y_mean  # (H, n)
                mean, std = y.mean(0), y.std(0)
                tol = max(0.5, 0.1 * y_std)
                ok = std <= tol
                conf = torch.clamp(1 - std / (3 * tol), 0, 1)
                vals = [float(round(v, 3)) for v in mean.tolist()]
            return vals, conf.numpy(), ok.numpy()

    def fit_score(self) -> float:
        """How well the serving copy answers the labels it learned from: balanced accuracy for yes/no and labels (a
        model that says "yes" to everything scores 0.5), 1.0 for numbers. Used before a model not yet trusted answers
        unchecked, so a collapsed one is caught."""
        with self.lock:
            X, y, key = self.X, self.y, (self.served_labels, self.updated)
        if self.kind == "regression" or len(y) == 0:
            return 1.0
        if getattr(self, "_fit", (None,))[0] == key:
            return self._fit[1]
        vals, _, _ = self.predict(X.astype(np.float32))
        if self.kind == "binary":
            got, want = np.array([bool(v) for v in vals]), y > 0.5
        else:
            got, want = np.array([self.labels.index(v) for v in vals]), y.astype(int)
        recalls = [float((got[want == c] == c).mean()) for c in np.unique(want)]
        score = float(np.mean(recalls)) if recalls else 1.0
        self._fit = (key, score)
        return score

    def refit(self, rounds: int = 4, good: float = 0.8) -> bool:
        """Train again on everything learned so far until fit_score() reaches `good`; True if it does."""
        for r in range(rounds):
            if self.fit_score() >= good:
                return True
            with self.train_lock:
                if r:   # stuck (e.g. answering "yes" to everything): start the heads over
                    self.heads = self._make_heads()
                    self.opt = torch.optim.AdamW(self.heads.parameters(), lr=self.LR, weight_decay=1e-4)
            with self.lock:
                self.new_labels = len(self.y)
            self.min_steps = 150 * (r + 1)
            try:
                self.train_round()
            finally:
                self.min_steps = 0
        return self.fit_score() >= good

    # ---------- learning
    def encode_label(self, v) -> float | None:
        if self.kind == "binary":
            if isinstance(v, str):
                v = v.strip().lower() in {"true", "yes", "1"}
            return 1.0 if v else 0.0
        if self.kind == "multiclass":
            return float(self.labels.index(v)) if v in self.labels else None
        try:
            f = float(v)
            return f if math.isfinite(f) else None
        except (TypeError, ValueError):
            return None

    def record_shadow(self, model_vals: list, confident: np.ndarray, teacher_vals: list):
        """Score the model on rows Gemini labelled where the model was sure of its own answer."""
        with self.lock:
            for mv, ok, tv in zip(model_vals, confident, teacher_vals):
                if not ok or tv is None or mv is None:
                    continue
                if self.kind == "regression":
                    try:
                        good = abs(float(mv) - float(tv)) <= max(0.5, 0.1 * abs(float(tv)))
                    except (TypeError, ValueError):
                        continue
                else:
                    good = mv == tv
                    self.by_class.setdefault(str(tv), deque(maxlen=100)).append(1 if good else 0)
                self.shadow.append(1 if good else 0)

    def learn(self, X: np.ndarray, labels: list):
        with self.lock:
            ys, xs = [], []
            for x, v in zip(X, labels):
                e = self.encode_label(v)
                if e is not None:
                    xs.append(x)
                    ys.append(e)
            if not ys:
                return
            Xn, yn = np.asarray(xs, np.float32), np.asarray(ys, np.float32)
            self.X = np.concatenate([self.X, Xn.astype(np.float16)])[-self.BUFFER:]
            self.y = np.concatenate([self.y, yn])[-self.BUFFER:]
            self.n_labels += len(ys)
            self.new_labels += len(ys)
            if self.kind == "regression":
                self.y_mean = float(self.y.mean())
                self.y_std = float(self.y.std() or 1.0)
        TRAINER.request(self)

    def train_round(self):
        """One fine-tuning round on the training copy (in the trainer thread), then a swap into the serving copy."""
        with self.train_lock:
            with self.lock:
                if not self.new_labels:
                    return
                X, y, n_new = self.X.copy(), self.y.copy(), min(self.new_labels, len(self.y))
                n_labels, stats = self.n_labels, (self.y_mean, self.y_std)
                self.new_labels = 0
            self._train(X, y, n_new, stats)
            state = copy.deepcopy(self.heads.state_dict())
            with self.serve_lock:
                self.serve.load_state_dict(state)
                self.serve_stats, self.served_labels = stats, n_labels
            with self.lock:
                self.updated = time.time()
                self.dirty = True

    def _train(self, X: np.ndarray, y: np.ndarray, n_new: int, stats: tuple[float, float]):
        n_buf = len(y)
        y_mean, y_std = stats
        steps = max(getattr(self, "min_steps", 0), int(min(60, 8 + 2 * math.sqrt(n_new) + 4 * math.log1p(n_buf))))
        bs = min(64, n_buf)
        Xall = torch.from_numpy(X.astype(np.float32))
        yall = torch.from_numpy(y)
        if self.kind == "binary":
            pos = float(yall.mean())
            pos_weight = torch.tensor(min(10.0, max(0.1, (1 - pos) / max(pos, 1e-3))))
        self.heads.train()
        rng = np.random.default_rng()
        for _ in range(steps):
            self.opt.zero_grad()
            loss = 0
            for h in self.heads:
                # half from the newest labels, half replayed from everything the model has seen
                idx_new = rng.integers(n_buf - n_new, n_buf, size=max(1, bs // 2))
                idx_old = rng.integers(0, n_buf, size=max(1, bs - bs // 2))
                idx = torch.from_numpy(np.concatenate([idx_new, idx_old]))
                xb, yb = Xall[idx], yall[idx]
                z = h(xb)
                if self.kind == "binary":
                    loss = loss + nn.functional.binary_cross_entropy_with_logits(z[:, 0], yb, pos_weight=pos_weight)
                elif self.kind == "multiclass":
                    loss = loss + nn.functional.cross_entropy(z, yb.long())
                else:
                    loss = loss + nn.functional.smooth_l1_loss(z[:, 0], (yb - y_mean) / y_std)
            loss.backward()
            self.opt.step()

    def summary(self) -> dict:
        acc = self.agreement()
        total = self.decisions + self.gemini
        return {"key": self.key, "backbone": self.spec.get("backbone", "mlp"), "title": self.spec.get("title"), "template": self.spec.get("template"),
                "type": self.spec.get("type"), "kind": self.kind, "labels": self.labels,
                "slot_types": self.spec.get("slot_types"), "status": self.status(),
                "labels_seen": self.n_labels, "agreement": None if acc is None else round(acc, 4),
                "evidence": len(self.shadow), "decisions": self.decisions, "gemini": self.gemini,
                "audits": self.audits, "model_share": round(self.decisions / total, 4) if total else 0,
                "projects": len(self.projects), "created": self.created, "updated": self.updated}


def kev_fits(kind: str, slot_types: list[str]) -> bool:
    return os.environ.get("VECTOR_RELAY_KEV", "on") != "off" and kind in ("binary", "multiclass") \
        and all(t in ("text", "number") for t in slot_types)


def choose_backbone(type_: str, kind: str, slot_types: list[str]) -> str:
    """The first model a rule gets. Encoder heads first: the encoder reads a row once (about 4 ms) for every rule on
    it, where Kev reads it again for each rule (about 75 ms). Kev is the fallback for text rules the encoder can't
    learn well enough (see Runner.fast). Fact checks start on Kev, which answers their question itself."""
    if type_ == "factual" and kev_fits(kind, slot_types):
        return "kev"
    return "mlp"


class KevModel(DecisionModel):
    """A rule's own copy of Kev's pointer head, fine-tuned on Gemini's labels over Kev's hidden states."""
    LR = 5e-4
    BUFFER = 4000

    def __init__(self, key: str, spec: dict):
        from kev import kev
        self.kev = kev()
        self.K = 2 if spec["kind"] == "binary" else len(spec.get("labels") or [])
        spec = {**spec, "dim": (1 + self.K) * self.kev.d}
        super().__init__(key, spec)

    def _make_heads(self) -> nn.ModuleList:
        return nn.ModuleList([self.kev.head() for _ in range(HEADS)])

    def featurize(self, rows, columns, kinds):
        from kev import question, render_state
        instr, options = question(self.spec["template"], columns, self.kind, self.labels)
        return self.kev.features([render_state(r, columns) for r in rows], instr, options)

    def _logits(self, X: np.ndarray) -> torch.Tensor:
        hd, ho = self.kev.split(X, self.K)
        return torch.stack([h(hd, ho) for h in self.serve])   # (H, n, K)

    def predict(self, X):
        with self.serve_lock:
            n = len(X)
            if n == 0:
                return [], np.zeros(0), np.zeros(0, bool)
            with torch.no_grad():
                p = torch.softmax(self._logits(X) / self.kev.temperature, -1)   # (H, n, K)
            mean, spread = p.mean(0), p.std(0).max(-1).values
            conf, idx = mean.max(-1)
            ok = (conf >= CONFIDENCE) & (spread <= 0.15)
            vals = [bool(i) for i in idx.tolist()] if self.kind == "binary" else [self.labels[i] for i in idx.tolist()]
            return vals, conf.numpy(), ok.numpy()

    def _train(self, X, y, n_new, stats):
        n_buf = len(y)
        steps = max(getattr(self, "min_steps", 0), int(min(40, 6 + 2 * math.sqrt(n_new) + 3 * math.log1p(n_buf))))
        bs = min(32, n_buf)
        rng = np.random.default_rng()
        self.heads.train()
        for _ in range(steps):
            self.opt.zero_grad()
            loss = 0
            for h in self.heads:
                idx = np.concatenate([rng.integers(n_buf - n_new, n_buf, size=max(1, bs // 2)),
                                      rng.integers(0, n_buf, size=max(1, bs - bs // 2))])
                hd, ho = self.kev.split(X[idx], self.K)
                loss = loss + nn.functional.cross_entropy(h(hd, ho), torch.from_numpy(y[idx]).long())
            loss.backward()
            self.opt.step()


def model_class(spec: dict):
    return KevModel if spec.get("backbone") == "kev" else DecisionModel


class Trainer:
    """The background thread that fine-tunes decision models while runs go on. A model asked for twice before
    its round starts gets one round over all its new labels."""

    def __init__(self):
        self.q: queue.Queue = queue.Queue()
        self.waiting: set[str] = set()
        self.lock = threading.Lock()
        self.busy = 0
        threading.Thread(target=self.loop, daemon=True, name="vr-trainer").start()

    def request(self, m: "DecisionModel"):
        with self.lock:
            if m.key in self.waiting:
                return
            self.waiting.add(m.key)
            self.busy += 1
        self.q.put(m)

    def loop(self):
        while True:
            m = self.q.get()
            with self.lock:
                self.waiting.discard(m.key)
            try:
                m.train_round()
            except Exception:
                import traceback
                traceback.print_exc()
            finally:
                with self.lock:
                    self.busy -= 1

    def idle(self, timeout: float = 30.0) -> bool:
        """Wait until every requested round is done (for saving, and for tests)."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            with self.lock:
                if self.busy == 0:
                    return True
            time.sleep(0.05)
        return False


TRAINER = Trainer()


class Registry:
    """The singletons: one decision model per concept, for the whole server."""

    def __init__(self):
        self.models: dict[str, DecisionModel] = {}
        self.lock = threading.Lock()

    def get(self, key: str, spec: dict) -> DecisionModel:
        with self.lock:
            m = self.models.get(key) or load_model(key)
            if m is None:
                m = model_class(spec)(key, spec)
                m.save()
            self.models[key] = m
            return m

    def all(self) -> list[DecisionModel]:
        with self.lock:
            for d in MODELS_DIR.iterdir():
                if d.is_dir() and d.name not in self.models:
                    m = load_model(d.name)
                    if m:
                        self.models[d.name] = m
            return list(self.models.values())

    def flush(self, wait: float = 10.0):
        TRAINER.idle(wait)   # let a round in progress finish, so what is saved is what was learned
        for m in list(self.models.values()):
            if m.dirty:
                m.save()


def load_model(key: str) -> DecisionModel | None:
    return DecisionModel.load(key)


REGISTRY = Registry()
