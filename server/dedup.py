"""DEDUP: dropping rows that mean nearly the same as a row already kept, by embeddings.

Each kept row's column is embedded with the same encoders the rules use (multilingual-e5 for text and for the speech
in audio, CLIP for images, both for video), and compared with every row kept so far. A row whose closest kept row is
at least `above` similar (cosine) is a duplicate and is dropped; the first copy wins, so the result does not depend
on anything but the order of the dataset.

The kept rows' vectors are appended to a file next to the run, in float16, so a run that resumes after a restart
still knows what it kept. Comparison is exact (every kept row), in blocks, so memory stays flat: a million kept text
rows are 768 MB on disk and about 100 MB of memory at a time.
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

BLOCK = 65_536    # kept rows compared at a time


class Deduper:
    def __init__(self, path: Path | None, kind: str, above: float, kept: int = 0):
        self.path, self.kind, self.above = path, kind, float(above)
        self.lock = threading.Lock()
        self.vecs: np.ndarray | None = None   # (n, dim) float16, every kept row so far
        self.duplicates = 0
        if path is not None and path.exists():
            raw = np.fromfile(path, dtype=np.float16)
            dim = int(raw[0]) if raw.size else 0
            if dim and (raw.size - 1) % dim == 0:
                # every kept row left one vector; vectors past the rows the run recorded as kept come from a batch
                # that was not finished before a restart, and that batch runs again
                self.vecs = raw[1:].reshape(-1, dim)[:kept]
                np.concatenate([np.array([dim], np.float16), self.vecs.ravel()]).tofile(path)

    def embed(self, values: list) -> np.ndarray:
        from encoders import encode
        v = encode(self.kind, values).astype(np.float32)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)

    def best(self, q: np.ndarray) -> np.ndarray:
        """The highest similarity of each query to any kept row (-1 where nothing is kept yet)."""
        out = np.full(len(q), -1.0, np.float32)
        if self.vecs is None or not len(self.vecs):
            return out
        for s in range(0, len(self.vecs), BLOCK):
            block = self.vecs[s:s + BLOCK].astype(np.float32)
            out = np.maximum(out, (q @ block.T).max(1))
        return out

    def check(self, values: list) -> list[bool]:
        """For values of rows about to be kept, in order: True where the row duplicates one kept before it, in
        earlier batches or earlier in this one. The rest are remembered as kept."""
        if not values:
            return []
        with self.lock:
            q = self.embed(values)
            sims = self.best(q)
            dup, new = [], []
            for i in range(len(values)):
                s = sims[i]
                if new:   # also against rows kept earlier in this batch
                    s = max(s, float((q[new] @ q[i]).max()))
                if s >= self.above:
                    dup.append(True)
                else:
                    dup.append(False)
                    new.append(i)
            if new:
                add = q[new].astype(np.float16)
                self.vecs = add if self.vecs is None else np.concatenate([self.vecs, add])
                if self.path is not None:
                    fresh = not self.path.exists()
                    with open(self.path, "ab") as f:
                        if fresh:
                            np.array([add.shape[1]], np.float16).tofile(f)
                        add.tofile(f)
            self.duplicates += sum(dup)
            return dup
