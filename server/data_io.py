"""Reading datasets from Hugging Face, and writing results.

Datasets are never copied to this server: a project points at a Hugging Face dataset, and runs stream
its rows. Only a sample of 25 rows per project is kept, for the website.
"""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from config import PROJECTS_DIR
from encoders import image_bytes



def project_dir(pid: str) -> Path:
    d = PROJECTS_DIR / pid
    d.mkdir(parents=True, exist_ok=True)
    return d


def looks_like_image(v) -> bool:
    b = image_bytes(v) if isinstance(v, (dict, bytes, bytearray)) else b""
    return b[:8] == b"\x89PNG\r\n\x1a\n" or b[:3] == b"\xff\xd8\xff" or (b[:4] == b"RIFF" and b[8:12] == b"WEBP") or b[:3] == b"GIF"


def infer_schema(rows: list[dict]) -> dict[str, str]:
    cols: dict[str, str] = {}
    for r in rows[:200]:
        for k, v in r.items():
            if v is None or (isinstance(v, float) and v != v):
                continue
            if k in cols and cols[k] != "number":
                continue
            if isinstance(v, bool):
                t = "boolean"
            elif isinstance(v, (int, float)):
                t = "number"
            elif looks_like_image(v):
                t = "image"
            elif isinstance(v, (dict, list)):
                t = "other"
            else:
                t = "text"
            if cols.get(k) == "number" and t != "number":
                cols[k] = "text"
            else:
                cols.setdefault(k, t)
    for r in rows[:1]:
        for k in r:
            cols.setdefault(k, "text")
    return cols


def normalise(v):
    """Values as the engine sees them: images as {"bytes", "path"} dicts, everything else plain."""
    if hasattr(v, "save") and hasattr(v, "mode"):  # a PIL image from Hugging Face datasets
        buf = io.BytesIO()
        v.save(buf, format="PNG")
        return {"bytes": buf.getvalue(), "path": None}
    if hasattr(v, "item") and not isinstance(v, (bytes, str)):
        try:
            return v.item()
        except Exception:
            pass
    if isinstance(v, float) and v != v:
        return None
    return v


def write_rows(path: Path, rows: list[dict]):
    rows = [{k: normalise(v) for k, v in r.items()} for r in rows]
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, path)


def read_rows(path: Path, offset: int = 0, limit: int | None = None) -> list[dict]:
    pf = pq.ParquetFile(path)
    out, seen = [], 0
    for batch in pf.iter_batches(batch_size=512):
        n = batch.num_rows
        if seen + n <= offset:
            seen += n
            continue
        rows = batch.to_pylist()
        start = max(0, offset - seen)
        out.extend(rows[start:])
        seen += n
        if limit is not None and len(out) >= limit:
            return out[:limit]
    return out


def iter_rows(path: Path, size: int):
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=size):
        yield batch.to_pylist()


def count_rows(path: Path) -> int:
    return pq.ParquetFile(path).metadata.num_rows if path.exists() else 0


MEDIA_FEATURES = ("Image", "Audio", "Video")


def hf_check(name: str, config: str | None, split: str | None, token: str | None = None) -> dict:
    """Is this a dataset on the Hub, with this configuration and split? -> {"configs": {config: [splits]}} or raises
    ValueError with a message for the person setting it up."""
    import requests
    h = {"Authorization": f"Bearer {token}"} if token else {}
    r = requests.get(f"https://huggingface.co/api/datasets/{name}", headers=h, timeout=20)
    if r.status_code in (401, 404):
        raise ValueError(f"There is no dataset {name} on Hugging Face" + ("." if token else
                         ", or it is private: give a token that can read it."))
    if r.status_code == 403:
        raise ValueError(f"{name} is gated: accept its terms on Hugging Face, and give a token from that account.")
    r.raise_for_status()
    configs: dict[str, list[str]] = {}
    v = requests.get("https://datasets-server.huggingface.co/splits", params={"dataset": name}, headers=h, timeout=30)
    if v.ok:
        for item in v.json().get("splits", []):
            configs.setdefault(item["config"], []).append(item["split"])
    if not configs:
        return {"configs": {}}   # the Hub can't list them; the first read says whether they exist
    if config and config not in configs:
        raise ValueError(f"{name} has no configuration {config!r}. It has: {', '.join(list(configs)[:20])}.")
    if not config and len(configs) > 1 and "default" not in configs:
        raise ValueError(f"{name} has several configurations; pick one: {', '.join(list(configs)[:20])}.")
    splits = configs.get(config) if config else configs.get("default") or next(iter(configs.values()))
    if split and split not in splits:
        raise ValueError(f"{name}{f' ({config})' if config else ''} has no split {split!r}. It has: {', '.join(splits)}.")
    return {"configs": configs}


def hf_open(source: dict, token: str | None = None):
    """A streaming view of a Hugging Face dataset split. Images, audio and video stay undecoded
    ({"bytes", "path"}), so rows are cheap to pass around and nothing is stored on this server."""
    from datasets import load_dataset
    ds = load_dataset(source["name"], source.get("config") or None, split=source.get("split") or "train",
                      streaming=True, token=token or None)
    feats = ds.features or {}
    for col, f in feats.items():
        if type(f).__name__ in MEDIA_FEATURES:
            ds = ds.cast_column(col, type(f)(decode=False))
    return ds, feats


def hf_schema(features) -> dict[str, str]:
    """Column types from the dataset's own features."""
    out = {}
    for col, f in (features or {}).items():
        t = type(f).__name__
        if t == "Image":
            out[col] = "image"
        elif t == "Audio":
            out[col] = "audio"
        elif t == "Video":
            out[col] = "video"
        elif t == "ClassLabel":
            out[col] = "text"
        elif t == "Value":
            d = str(f.dtype)
            out[col] = "boolean" if d == "bool" else "number" if d.startswith(("int", "uint", "float", "double")) else "text"
        else:
            out[col] = "other"
    return out


def row_reader(features):
    """Turns a raw streamed row into what the engine sees: class labels as their names, media as {"bytes", "path"}."""
    names = {c: f.names for c, f in (features or {}).items() if type(f).__name__ == "ClassLabel"}

    def read(r: dict) -> dict:
        out = {}
        for k, v in r.items():
            if k in names and isinstance(v, int) and 0 <= v < len(names[k]):
                v = names[k][v]
            out[k] = normalise(v)
        return out
    return read


def label_names(pid: str, source: dict, token: str | None = None) -> dict[str, list[str]]:
    """Every value a label column can take (Hugging Face ClassLabel names), cached in the project's folder. A sample
    of rows may miss some ("5 stars"), and the compiler must know them all to select by value."""
    f = project_dir(pid) / "labels.json"
    if f.exists():
        return json.loads(f.read_text())
    try:
        _, feats = hf_open(source, token)
        names = {c: list(ft.names) for c, ft in (feats or {}).items() if type(ft).__name__ == "ClassLabel"}
    except Exception:
        return {}
    f.write_text(json.dumps(names))
    return names


def inspect_hf(source: dict, token: str | None = None, sample: int = 25) -> tuple[dict, int | None, list[dict]]:
    """-> (schema, number of rows in the split if Hugging Face knows it, the first rows)."""
    ds, feats = hf_open(source, token)
    read = row_reader(feats)
    rows = []
    for r in ds:
        rows.append(read(r))
        if len(rows) >= sample:
            break
    if not rows:
        raise ValueError("The dataset split has no rows.")
    schema = hf_schema(feats) or infer_schema(rows)
    total = None
    try:
        info = ds.info
        if info and info.splits and (source.get("split") or "train") in info.splits:
            total = info.splits[source.get("split") or "train"].num_examples or None
    except Exception:
        pass
    return schema, total, rows


def stream_rows(source: dict, token: str | None, max_rows: int, size: int, skip: int = 0):
    """Chunks of rows, streamed from Hugging Face, at most max_rows in all, after the first `skip` rows
    (to resume a run)."""
    ds, feats = hf_open(source, token)
    if skip:
        ds = ds.skip(skip)
    read = row_reader(feats)
    chunk, n = [], skip
    for r in ds:
        chunk.append(read(r))
        n += 1
        if len(chunk) >= size:
            yield chunk
            chunk = []
        if n >= max_rows:
            break
    if chunk:
        yield chunk


def sample_path(pid: str) -> Path:
    return project_dir(pid) / "sample.parquet"


MAX_PREVIEW_MEDIA = 3 * 1024 * 1024


def media_url(v, kind: str, full: bool = False):
    """Media as a data URL for the website and the API (audio and video only up to 3 MB unless full)."""
    b = image_bytes(v)
    if not b or (not full and kind in ("audio", "video") and len(b) > MAX_PREVIEW_MEDIA):
        return None
    from teacher import sniff_mime
    return f"data:{sniff_mime(b, kind if kind in ('audio', 'video') else 'image')};base64," + base64.b64encode(b).decode()


def preview(v, kind: str):
    """A value as JSON for the website and the API: images as data URLs."""
    if kind == "image" or isinstance(v, dict) and "bytes" in v:
        b = image_bytes(v)
        if not b:
            return None
        from teacher import sniff_mime
        return f"data:{sniff_mime(b)};base64," + base64.b64encode(b).decode()
    if isinstance(v, (bytes, bytearray)):
        return base64.b64encode(v).decode()
    if isinstance(v, str) and len(v) > 4000:
        return v[:4000] + "…"
    return v


def to_json_row(row: dict, schema: dict, full: bool = False) -> dict:
    out = {}
    for k, v in row.items():
        kind = schema.get(k, "text")
        if kind in ("image", "audio", "video") or isinstance(v, dict) and "bytes" in v:
            out[k] = media_url(v, kind, full)
        elif isinstance(v, (bytes, bytearray)):
            out[k] = base64.b64encode(v).decode()
        elif not full and isinstance(v, str) and len(v) > 4000:
            out[k] = v[:4000] + "…"
        else:
            out[k] = v
    return out


def from_json_row(row: dict) -> dict:
    """A row sent over the API: data URLs of images, audio or video become {"bytes", "path"}."""
    r = dict(row)
    for k, v in list(r.items()):
        if isinstance(v, str) and v.startswith(("data:image/", "data:audio/", "data:video/")) and ";base64," in v:
            r[k] = {"bytes": base64.b64decode(v.split(",", 1)[1]), "path": None}
    return r
