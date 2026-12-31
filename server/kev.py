"""Kev-0.8B, an open Jev-style decision model, as the backbone of the text decision models.

Kev (github.com/jaredpalmer/kev, Apache-2.0, by Jared Palmer) is a LoRA adapter and a pointer head on
Qwen3.5-0.8B-Base. It reads a state and a typed question with its options and scores every option in one
forward pass, without generating text. This file loads it the way Kev's own `kev.model` does (the same
special tokens, the same encoding, the adapter merged into the base in fp32, the same row form for the
hybrid DeltaNet backbone) but only what VectorRelay needs, so it runs on the PyTorch this project uses.

What VectorRelay takes from Kev for each (row, question) is the hidden state at the <decide> token and at
the end of every option. Each rule's decision model starts from a copy of Kev's pointer head over those
states (so it can already answer before any training) and is fine-tuned on Gemini's labels.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn

KEV_REPO = os.environ.get("VECTOR_RELAY_KEV", "jaredpalmer/kev-0.8b")
KEV_REVISION = os.environ.get("VECTOR_RELAY_KEV_REVISION") or None
SPECIAL = ["<|fim_prefix|>", "<|fim_middle|>", "<|box_start|>", "<|box_end|>", "<|fim_suffix|>"]  # state, question, option, /option, decide
MAX_STATE = int(os.environ.get("VECTOR_RELAY_KEV_MAX_STATE", "768"))
BATCH = 8
_SPECIAL_RE = re.compile(r"<\|([A-Za-z0-9_]+)\|>")


class PointerHead(nn.Module):
    """Kev's head: two projections score each option's closing token against the question's <decide> token."""

    def __init__(self, d: int, dp: int = 256):
        super().__init__()
        self.q, self.k = nn.Linear(d, dp), nn.Linear(d, dp)
        self.scale = dp ** -0.5

    def forward(self, h_decide: torch.Tensor, h_opts: torch.Tensor) -> torch.Tensor:
        """[n, d], [n, K, d] -> logits [n, K]."""
        return torch.einsum("nkp,np->nk", self.k(h_opts), self.q(h_decide)) * self.scale


def use_mlx() -> bool:
    if os.environ.get("VECTOR_RELAY_KEV_BACKEND", "auto") == "torch":
        return False
    try:
        import mlx_lm  # noqa: F401
        return True
    except Exception:
        return False


def device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


class Kev:
    """The shared backbone: loaded once per server, used by every text rule of every project."""

    def __init__(self):
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        run = snapshot_download(KEV_REPO, revision=KEV_REVISION, allow_patterns=["*.json", "*.safetensors", "*.pt"])
        meta = torch.load(f"{run}/head.pt", map_location="cpu", weights_only=False)
        self.temperature = float(meta.get("temperature", 1.0))
        self.head_dim = int(meta.get("head_dim", 256))
        self.head_state = meta["head"]
        self.tok = AutoTokenizer.from_pretrained(run)
        self.mlx = use_mlx()
        if self.mlx:
            self._load_mlx(run, meta)
        else:
            self._load_torch(run, meta)
        self.ids = [self.tok.convert_tokens_to_ids(t) for t in SPECIAL]
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        self.lock = threading.Lock()
        self.cache: OrderedDict[str, np.ndarray] = OrderedDict()

    def _load_torch(self, run: str, meta: dict):
        from safetensors.torch import load_file
        from transformers import AutoModelForCausalLM
        self.dev = device()
        dtype = torch.bfloat16 if self.dev != "cpu" else torch.float32
        lm = AutoModelForCausalLM.from_pretrained(meta["base"], revision=meta.get("base_revision"),
                                                  dtype=torch.float32, attn_implementation="eager").model
        # fold the LoRA adapter into the base weights in fp32, then round once to the serving dtype
        cfg = json.load(open(f"{run}/adapter_config.json"))
        scale = cfg["lora_alpha"] / cfg["r"]
        w = load_file(f"{run}/adapter_model.safetensors")
        params = dict(lm.named_parameters())
        with torch.no_grad():
            for name, a in w.items():
                if not name.endswith(".lora_A.weight"):
                    continue
                stem = name[: -len(".lora_A.weight")]
                params[stem.removeprefix("base_model.model.") + ".weight"].add_((w[stem + ".lora_B.weight"].float() @ a.float()) * scale)
        self.lm = lm.to(self.dev, dtype=dtype).eval()
        self.d = self.lm.config.hidden_size

    def _load_mlx(self, run: str, meta: dict):
        """Apple Silicon: mlx-lm's Metal implementation of the hybrid DeltaNet backbone (PyTorch on MPS has no kernels
        for it and runs slow reference code), with the adapter folded in as kev.mlx_model.merge_lora does."""
        from pathlib import Path

        import mlx.core as mx
        from huggingface_hub import snapshot_download
        from mlx.utils import tree_flatten
        from mlx_lm.utils import load_model
        mx.set_cache_limit(1 << 30)
        base = snapshot_download(meta["base"], revision=meta.get("base_revision"), allow_patterns=["*.json", "*.safetensors", "*.txt"])
        lm = load_model(Path(base))[0]
        cfg = json.load(open(f"{run}/adapter_config.json"))
        alpha = cfg["lora_alpha"] / cfg["r"]
        weights = mx.load(f"{run}/adapter_model.safetensors")
        params = dict(tree_flatten(lm.parameters()))
        merged = {}
        with mx.stream(mx.cpu):
            for name, a in weights.items():
                if not name.endswith(".lora_A.weight"):
                    continue
                stem = name[: -len(".lora_A.weight")]
                target = stem.replace("base_model.model.", "language_model.model.", 1) + ".weight"
                b = params[target]
                delta = (weights[stem + ".lora_B.weight"].astype(mx.float32) @ a.astype(mx.float32)) * alpha
                merged[target] = (b.astype(mx.float32) + delta).astype(b.dtype)
                mx.eval(merged[target])
        lm.load_weights(list(merged.items()), strict=False)
        mx.eval(lm.parameters())
        del params, weights
        mx.clear_cache()
        self.lm, self.text, self.dev = lm, lm.language_model.model, "mlx"
        self.d = int(self.text.embed_tokens.weight.shape[1])

    def _hidden(self, rows: list[list[int]]):
        import gpu
        with gpu.hold():
            return self._hidden_locked(rows)

    def _hidden_locked(self, rows: list[list[int]]):
        """Last hidden states of right-padded token rows: an [N, L, d] float32 array (numpy on MLX, torch otherwise)."""
        L = max(len(r) for r in rows)
        if self.mlx:
            import mlx.core as mx
            h = self.text(mx.array([r + [self.pad] * (L - len(r)) for r in rows], dtype=mx.int32))
            return np.asarray(h.astype(mx.float32))
        ids = torch.full((len(rows), L), self.pad, dtype=torch.long)
        att = torch.zeros((len(rows), L), dtype=torch.long)
        for j, r in enumerate(rows):
            ids[j, : len(r)] = torch.tensor(r)
            att[j, : len(r)] = 1
        pos = torch.arange(L).expand(len(rows), L)
        return self.lm(input_ids=ids.to(self.dev), attention_mask=att.to(self.dev),
                       position_ids=pos.to(self.dev)).last_hidden_state.float().cpu().numpy()

    def head(self) -> PointerHead:
        """A fresh copy of Kev's pointer head, temperature included, to fine-tune for one rule."""
        h = PointerHead(self.d, self.head_dim)
        h.load_state_dict(self.head_state)
        return h

    # ---------- encoding, as kev.model.encode for one question
    def _user(self, text: str) -> list[int]:
        return self.tok(_SPECIAL_RE.sub(r"<¦\1¦>", text), add_special_tokens=False).input_ids

    def _row(self, state: str, instr: str, options: list[str]):
        s_id, q_id, o_id, c_id, d_id = self.ids
        ids = [s_id] + self._user(state)[: MAX_STATE - 1]
        ids += [q_id] + self._user(instr)
        ends = []
        for o in options:
            ids += [o_id] + self._user(o) + [c_id]
            ends.append(len(ids) - 1)
        ids.append(d_id)
        return ids, len(ids) - 1, ends

    # ---------- features
    @torch.no_grad()
    def features(self, states: list[str], instr: str, options: list[str]) -> np.ndarray:
        """-> [n, (1 + K) * d] float16: the <decide> hidden state, then each option's, per row."""
        K = len(options)
        out = np.zeros((len(states), (1 + K) * self.d), np.float16)
        todo = []
        for i, s in enumerate(states):
            key = hashlib.sha1(f"{instr}\x00{chr(1).join(options)}\x00{s}".encode()).hexdigest()
            hit = self.cache.get(key)
            if hit is not None:
                self.cache.move_to_end(key)
                out[i] = hit
            else:
                todo.append((i, key))
        # rows of similar length share a batch, so little time goes on padding
        lens = {i: len(states[i]) for i, _ in todo}
        todo.sort(key=lambda x: lens[x[0]])
        with self.lock:
            for b in range(0, len(todo), BATCH):
                part = todo[b: b + BATCH]
                rows = [self._row(states[i], instr, options) for i, _ in part]
                h = self._hidden([r[0] for r in rows])
                for j, ((i, key), (_, d, ends)) in enumerate(zip(part, rows)):
                    v = h[j, [d, *ends]].reshape(-1).astype(np.float16)
                    out[i] = v
                    self.cache[key] = v
                    if len(self.cache) > 100_000:
                        self.cache.popitem(last=False)
        return out

    def split(self, X: np.ndarray, K: int) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.from_numpy(np.asarray(X, np.float32)).reshape(len(X), 1 + K, self.d)
        return t[:, 0], t[:, 1:]


_KEV: Kev | None = None
_LOCK = threading.Lock()


def kev() -> Kev:
    global _KEV
    with _LOCK:
        if _KEV is None:
            import gpu
            with gpu.hold():
                _KEV = Kev()
        return _KEV


def render_state(row: dict, columns: list[str]) -> str:
    """The row's referenced columns as labelled text, the way Kev renders a JSON object."""
    from encoders import as_text
    # Kev reads at most MAX_STATE tokens: cut long values first, so a 30,000-character article is not tokenized whole
    return "\n".join(f"{c}: {as_text(row.get(c))[:4000]}" for c in columns)


def question(template: str, columns: list[str], kind: str, labels: list[str]) -> tuple[str, list[str]]:
    """A DQL sentence as a Kev question: a yes/no check ("noul") or a choice among the labels."""
    text = template
    for i, c in enumerate(columns):
        text = text.replace("{%d}" % i, f"the {c}")
    if kind == "binary":
        return f"Is the following true? {text}", ["no", "yes"]
    return f"Which fits best: {text}?", list(labels)
