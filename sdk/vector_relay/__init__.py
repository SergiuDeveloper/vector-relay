"""VectorRelay's Python library: run DQL filters, read results, and feed PyTorch.

    import vector_relay as vr
    client = vr.Client(api_key="vr_...", base_url="https://your-vector-relay-server")

    job = client.run("prj_123")                 # the project's saved DQL, over its dataset
    job.wait()
    for row in job.rows():                      # kept, transformed rows
        ...

    loader = torch.utils.data.DataLoader(job.torch(), batch_size=32)

    # live data: write what you want in plain language; rows are filtered as they arrive
    live = vr.Live(client, "support-tickets", "Keep tickets about billing, and add a column with their urgency.")
    for row in live.run(my_stream(), on_row=train_step):   # kept rows, with the new columns
        ...
"""
from __future__ import annotations

import base64
import io
import json
import sys
import warnings
import os
import time
from typing import Any, Callable, Iterable, Iterator

import httpx

__all__ = ["Client", "Job", "Live", "VectorRelayError", "VectorRelayDataset", "decode_images"]
__version__ = "0.1.0"


class VectorRelayError(RuntimeError):
    pass


def decode_images(row: dict) -> dict:
    """Turn the data URLs VectorRelay sends for image columns into PIL images."""
    out = {}
    for k, v in row.items():
        if isinstance(v, str) and v.startswith("data:image/") and ";base64," in v:
            from PIL import Image
            out[k] = Image.open(io.BytesIO(base64.b64decode(v.split(",", 1)[1])))
        else:
            out[k] = v
    return out


def encode_images(row: dict) -> dict:
    out = {}
    for k, v in row.items():
        if hasattr(v, "save") and hasattr(v, "mode"):
            buf = io.BytesIO()
            v.save(buf, format="PNG")
            out[k] = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        elif isinstance(v, (bytes, bytearray)):
            out[k] = "data:image/png;base64," + base64.b64encode(bytes(v)).decode()
        elif isinstance(v, dict) and isinstance(v.get("bytes"), (bytes, bytearray)):
            out[k] = "data:image/png;base64," + base64.b64encode(v["bytes"]).decode()
        else:
            out[k] = v
    return out


class Client:
    def __init__(self, api_key: str | None = None, base_url: str | None = None, timeout: float = 120):
        self.api_key = api_key or os.environ.get("VECTOR_RELAY_API_KEY")
        self.base_url = (base_url or os.environ.get("VECTOR_RELAY_URL") or "http://127.0.0.1:8600").rstrip("/")
        if not self.api_key:
            raise VectorRelayError("Pass api_key= or set VECTOR_RELAY_API_KEY. Create a key in VectorRelay under API keys.")
        self.http = httpx.Client(base_url=self.base_url, timeout=timeout,
                                 headers={"Authorization": f"Bearer {self.api_key}", "User-Agent": f"vector-relay-python/{__version__}"})

    def _req(self, method: str, path: str, **kw) -> Any:
        r = self.http.request(method, path, **kw)
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail")
            except ValueError:
                detail = r.text
            raise VectorRelayError(f"{r.status_code}: {detail}")
        return r.json()

    # projects
    def projects(self) -> list[dict]:
        return self._req("GET", "/api/projects")["projects"]

    def project(self, project_id: str) -> dict:
        return self._req("GET", f"/api/projects/{project_id}")["project"]

    def create_project(self, dataset: str, *, name: str | None = None, config: str | None = None, split: str = "train",
                       max_rows: int = 1000, hf_token: str | None = None, output: str | None = None,
                       private: bool = True, description: str = "") -> dict:
        """A project over a Hugging Face dataset. Its rows are streamed during each run, never copied to the server.
        With output= (a dataset on the Hub) and a token with write access, kept rows are uploaded as Parquet shards
        while the run goes."""
        p = self._req("POST", "/api/projects", json={
            "name": name or dataset, "description": description, "dataset": dataset, "config": config, "split": split,
            "max_rows": max_rows, "hf_token": hf_token, "output": output, "private": private})["project"]
        while p["status"] == "importing":
            time.sleep(2)
            p = self.project(p["id"])
        if p["status"] == "failed":
            raise VectorRelayError(p.get("error") or "the dataset could not be read")
        return p

    def compile(self, project_id: str, constitution: str) -> str:
        """Turn a constitution in plain language into DQL, saved on the project."""
        return self._req("POST", f"/api/projects/{project_id}/compile", json={"constitution": constitution})["dql"]

    def set_dql(self, project_id: str, dql: str) -> dict:
        return self._req("PATCH", f"/api/projects/{project_id}", json={"dql": dql})["project"]

    def check(self, dql: str, project_id: str | None = None) -> dict:
        return self._req("POST", "/api/dql/parse", json={"dql": dql, "project_id": project_id})

    # jobs
    def run(self, project_id: str, dql: str | None = None) -> "Job":
        j = self._req("POST", f"/api/projects/{project_id}/jobs", json={"dql": dql})["job"]
        return Job(self, j)

    def job(self, job_id: str) -> "Job":
        return Job(self, self._req("GET", f"/api/jobs/{job_id}")["job"])

    def models(self) -> list[dict]:
        """The shared decision models, with how often each one now answers instead of Gemini."""
        return self._req("GET", "/api/models")["models"]


class Job:
    def __init__(self, client: Client, data: dict):
        self.client, self.data = client, data

    @property
    def id(self) -> str:
        return self.data["id"]

    @property
    def status(self) -> str:
        return self.data["status"]

    def refresh(self) -> "Job":
        self.data = self.client._req("GET", f"/api/jobs/{self.id}")["job"]
        return self

    def wait(self, poll: float = 3, progress: Callable[[dict], None] | None = None) -> "Job":
        while True:
            self.refresh()
            if progress:
                progress(self.data)
            if self.status in ("done", "failed", "cancelled", "interrupted"):
                if self.status != "done":
                    raise VectorRelayError(f"job {self.id} {self.status}: {self.data.get('error') or ''}")
                return self
            time.sleep(poll)

    def rows(self, page: int = 200, images: bool = True, follow: bool = True) -> Iterator[dict]:
        """The kept rows. While the job runs, waits for more unless follow=False."""
        offset = 0
        while True:
            r = self.client._req("GET", f"/api/jobs/{self.id}/rows", params={"offset": offset, "limit": page})
            for row in r["rows"]:
                yield decode_images(row) if images else row
            offset += len(r["rows"])
            if len(r["rows"]) < page:
                if r["status"] in ("done", "failed", "cancelled", "interrupted") or not follow:
                    return
                time.sleep(2)

    def stats(self) -> dict:
        return self.refresh().data.get("stats") or {}

    def download(self, path: str, format: str = "parquet") -> str:
        with self.client.http.stream("GET", f"/api/jobs/{self.id}/download", params={"format": format}) as r:
            if r.status_code >= 400:
                raise VectorRelayError(f"{r.status_code}: {r.read().decode()[:300]}")
            with open(path, "wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
        return path

    def push_to_hub(self, repo: str, private: bool = True, token: str | None = None) -> str:
        """Upload the result to a Hugging Face dataset repo (uses the project's token if none is given)."""
        return self.client._req("POST", f"/api/jobs/{self.id}/push", json={"repo": repo, "private": private, "token": token})["url"]

    def to_hf(self):
        """The result as a Hugging Face `datasets.Dataset`."""
        from datasets import Dataset
        return Dataset.from_list(list(self.rows()))

    def torch(self, transform: Callable[[dict], Any] | None = None) -> "VectorRelayDataset":
        return VectorRelayDataset(self, transform)


class CalibratingWarning(UserWarning):
    """The first batches of a stream, while VectorRelay calibrates to its rules, are slower."""


class Live:
    """A live stream of rows, filtered and transformed as they arrive, with the same rules and decision models as a run.

    The first time, the constitution is compiled into DQL and saved next to your code as ``<name>.dql``, and a
    project of that name shows up on your dashboard, with the stream's usage. Later runs read the file, so you can edit
    the DQL by hand; delete the file to compile the constitution again.
    """

    def __init__(self, client: Client, name: str, constitution: str | None = None, dql_path: str | None = None,
                 batch_size: int = 64, types: dict[str, str] | None = None):
        """``types`` names columns of images, audio or video, e.g. ``{"photo": "image", "call": "audio"}``. Send them
        as raw bytes, a file path's bytes, or a PIL image; text and numbers need nothing."""
        self.client, self.name, self.constitution = client, name, constitution
        self.types = types or {}
        self.path = dql_path or f"{_slug(name)}.dql"
        self.batch_size = batch_size
        self.project_id: str | None = None
        self.dql: str | None = None
        self.stats: dict = {}

    def _open(self, sample: list[dict]):
        saved = None
        if os.path.exists(self.path):
            text = open(self.path, encoding="utf-8").read()
            saved = "\n".join(l for l in text.splitlines() if not l.startswith("-- vectorrelay:")).strip() or None
        body = {"name": self.name, "constitution": self.constitution, "dql": saved,
                "sample": [encode_images(r) for r in sample[:25]], "types": self.types}
        res = self.client._req("POST", "/api/live", json=json.loads(json.dumps(body, default=str)))
        self.project_id, self.dql = res["project"]["id"], res["dql"]
        if saved is None:
            with open(self.path, "w", encoding="utf-8") as f:
                f.write(f"-- vectorrelay: live stream {self.name!r}, project {self.project_id}\n")
                if self.constitution:
                    f.write("-- vectorrelay: compiled from: " + " ".join(self.constitution.split()) + "\n")
                f.write(self.dql.strip() + "\n")

    def send(self, rows: list[dict]) -> list[dict | None]:
        """Filter one batch: the kept row (with its new columns) for each input row, or None where it was dropped."""
        if self.project_id is None:
            self._open(rows)
        res = self.client._req("POST", f"/api/live/{self.project_id}/rows",
                               json=json.loads(json.dumps({"dql": self.dql, "rows": [encode_images(r) for r in rows]}, default=str)))
        self.stats = res["stats"]
        was = getattr(self, "calibrating", False)
        self.calibrating = bool(res.get("calibrating"))
        self.stats["calibrating"] = self.calibrating
        if self.calibrating and not getattr(self, "_warned", False):
            self._warned = True
            warnings.warn("VectorRelay is calibrating to your rules: the first batches are much slower than the rest of "
                          "the stream, and it speeds up on its own once calibration is done.", CalibratingWarning, stacklevel=3)
        elif was and not self.calibrating:
            print("VectorRelay: calibration done, the stream runs at full speed now.", file=sys.stderr)
        return [decode_images(r["row"]) if r["keep"] else None for r in res["results"]]

    def run(self, rows: Iterable[dict], on_row: Callable[[dict], Any] | None = None,
            on_batch: Callable[[list[dict], dict], Any] | None = None) -> Iterator[dict]:
        """Yield the kept rows as they come. ``on_row`` is called with each kept row (train on it there), and
        ``on_batch`` with each batch's kept rows and the stream's totals so far."""
        buf: list[dict] = []

        def flush():
            kept = [r for r in self.send(buf) if r is not None]
            if on_batch:
                on_batch(kept, dict(self.stats))
            for r in kept:
                if on_row:
                    on_row(r)
            buf.clear()
            return kept

        for r in rows:
            buf.append(r)
            if len(buf) >= self.batch_size:
                yield from flush()
        if buf:
            yield from flush()


def _slug(s: str) -> str:
    import re
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "live"


try:
    import torch.utils.data as _tud

    class VectorRelayDataset(_tud.IterableDataset):
        """A finished (or running) job's kept rows as a PyTorch IterableDataset."""

        def __init__(self, job: Job, transform: Callable[[dict], Any] | None = None):
            self.job, self.transform = job, transform

        def __iter__(self):
            info = _tud.get_worker_info()
            for i, row in enumerate(self.job.rows()):
                if info is None or i % info.num_workers == info.id:
                    yield self.transform(row) if self.transform else row

except ImportError:  # PyTorch is optional
    class VectorRelayDataset:  # type: ignore[no-redef]
        def __init__(self, *a, **k):
            raise VectorRelayError("Install PyTorch to use VectorRelayDataset.")
