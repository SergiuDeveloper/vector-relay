"""Small open-source encoders that turn values into features, run locally.

Text and numbers go through multilingual-e5-small (118M parameters, 384 dimensions, about 100
languages), images through CLIP ViT-B/32 (512 dimensions), audio through CLAP (HTSAT, 512 dimensions)
and videos through CLIP on eight frames spread over the clip, averaged, beside the speech in them (Whisper, then
multilingual-e5). Audio columns reach the rules as their transcript, so they are encoded as text. All are frozen: only the small
decision heads on top of them learn. Features are cached by content, so a value is encoded once.
"""
from __future__ import annotations

import hashlib
import io
import threading
from collections import OrderedDict

import numpy as np
import torch

# leave most of the machine free: the encoders use a few CPU threads (VECTOR_RELAY_THREADS, default 4)
torch.set_num_threads(int(__import__('os').environ.get('VECTOR_RELAY_THREADS', '4')))

from config import AUDIO_ENCODER, IMAGE_ENCODER, TEXT_ENCODER

TEXT_DIM, IMAGE_DIM, AUDIO_DIM = 384, 512, 512
MEDIA = ("image", "audio", "video")
VIDEO_FRAMES = 8
AUDIO_RATE, AUDIO_SECONDS = 48_000, 10
DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

_lock = threading.Lock()
_text = None
_image = None
_audio = None
_cache: OrderedDict[str, np.ndarray] = OrderedDict()
CACHE_MAX = 200_000


def _emb(o) -> torch.Tensor:
    """The projected embedding: recent transformers return an output object (pooler_output) instead of a tensor."""
    return o if isinstance(o, torch.Tensor) else o.pooler_output


def slot_dim(kind: str) -> int:
    # a video is its frames (CLIP) and the speech in it (multilingual-e5), side by side
    return {"image": IMAGE_DIM, "video": IMAGE_DIM + TEXT_DIM, "audio": AUDIO_DIM}.get(kind, TEXT_DIM)


def _key(kind: str, v) -> str:
    b = v if isinstance(v, (bytes, bytearray)) else str(v).encode("utf-8", "replace")
    return kind + ":" + hashlib.blake2b(b, digest_size=16).hexdigest()


def _text_model():
    global _text
    if _text is None:
        from sentence_transformers import SentenceTransformer
        _text = SentenceTransformer(TEXT_ENCODER, device=DEVICE)
        _text.max_seq_length = 256
    return _text


def _image_model():
    global _image
    if _image is None:
        from transformers import CLIPModel, CLIPProcessor
        _image = (CLIPModel.from_pretrained(IMAGE_ENCODER).to(DEVICE).eval(), CLIPProcessor.from_pretrained(IMAGE_ENCODER))
    return _image


def _audio_model():
    global _audio
    if _audio is None:
        from transformers import ClapModel, ClapProcessor
        _audio = (ClapModel.from_pretrained(AUDIO_ENCODER).to(DEVICE).eval(), ClapProcessor.from_pretrained(AUDIO_ENCODER))
    return _audio


def decode_audio(b: bytes) -> "np.ndarray":
    """Mono float32 at 48 kHz, the first ten seconds."""
    import soundfile as sf
    try:
        y, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
        y = y.mean(1)
    except Exception:
        y, sr = _decode_with_av(b)
    y = y[: int(sr * AUDIO_SECONDS)]
    if sr != AUDIO_RATE and len(y):
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(sr), AUDIO_RATE)
        y = resample_poly(y, AUDIO_RATE // g, int(sr) // g).astype(np.float32)
    return y if len(y) else np.zeros(AUDIO_RATE, np.float32)


def _decode_with_av(b: bytes):
    import av
    with av.open(io.BytesIO(b)) as f:
        s = f.streams.audio[0]
        chunks = [fr.to_ndarray().astype(np.float32).reshape(fr.to_ndarray().shape[0], -1).mean(0) for fr in f.decode(s)]
        return (np.concatenate(chunks) if chunks else np.zeros(1, np.float32)), s.rate or AUDIO_RATE


def video_frames(b: bytes, n: int = VIDEO_FRAMES) -> list:
    """n frames spread evenly over the video, as PIL images."""
    import av
    with av.open(io.BytesIO(b)) as f:
        frames = [fr.to_image() for fr in f.decode(video=0)]
    if not frames:
        return []
    idx = np.linspace(0, len(frames) - 1, min(n, len(frames))).round().astype(int)
    return [frames[i].convert("RGB") for i in idx]


def to_pil(v):
    from PIL import Image
    if isinstance(v, dict):
        v = v.get("bytes")
    if isinstance(v, Image.Image):
        return v.convert("RGB")
    return Image.open(io.BytesIO(v)).convert("RGB")


def as_text(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v)


def encode(kind: str, values: list) -> np.ndarray:
    import gpu
    with gpu.hold():
        return _encode(kind, values)


def _encode(kind: str, values: list) -> np.ndarray:
    """Features for a list of values of one kind (text, number or image), shape (n, dim)."""
    keys = [_key(kind, media_bytes(v) if kind in MEDIA else as_text(v)) for v in values]
    out = np.zeros((len(values), slot_dim(kind)), dtype=np.float32)
    todo = []
    with _lock:
        for i, k in enumerate(keys):
            hit = _cache.get(k)
            if hit is not None:
                out[i] = hit
                _cache.move_to_end(k)
            else:
                todo.append(i)
        if todo:
            if kind == "image":
                model, proc = _image_model()
                imgs = []
                for i in todo:
                    try:
                        imgs.append(to_pil(values[i]))
                    except Exception:
                        from PIL import Image
                        imgs.append(Image.new("RGB", (32, 32)))
                feats = []
                for s in range(0, len(imgs), 32):
                    with torch.no_grad():
                        px = proc(images=imgs[s:s + 32], return_tensors="pt").to(DEVICE)
                        f = _emb(model.get_image_features(**px))
                        f = torch.nn.functional.normalize(f, dim=-1)
                    feats.append(f.float().cpu().numpy())
                feats = np.concatenate(feats)
            elif kind == "video":
                model, proc = _image_model()
                import speech
                feats = np.zeros((len(todo), IMAGE_DIM + TEXT_DIM), np.float32)
                said = ["query: " + speech.speech_text(values[i])[:2000] for i in todo]
                feats[:, IMAGE_DIM:] = _text_model().encode(said, batch_size=64, normalize_embeddings=True,
                                                            convert_to_numpy=True, show_progress_bar=False)
                for j, i in enumerate(todo):
                    try:
                        frames = video_frames(media_bytes(values[i]))
                    except Exception:
                        frames = []
                    if frames:
                        with torch.no_grad():
                            px = proc(images=frames, return_tensors="pt").to(DEVICE)
                            f = torch.nn.functional.normalize(_emb(model.get_image_features(**px)), dim=-1).mean(0)
                            feats[j, :IMAGE_DIM] = torch.nn.functional.normalize(f, dim=-1).float().cpu().numpy()
            elif kind == "audio":
                model, proc = _audio_model()
                waves = []
                for i in todo:
                    try:
                        waves.append(decode_audio(media_bytes(values[i])))
                    except Exception:
                        waves.append(np.zeros(AUDIO_RATE, np.float32))
                feats = []
                for s0 in range(0, len(waves), 16):
                    with torch.no_grad():
                        inp = proc(audio=waves[s0:s0 + 16], sampling_rate=AUDIO_RATE, return_tensors="pt").to(DEVICE)
                        f = torch.nn.functional.normalize(_emb(model.get_audio_features(**inp)), dim=-1)
                    feats.append(f.float().cpu().numpy())
                feats = np.concatenate(feats)
            else:
                texts = ["query: " + as_text(values[i])[:2000] for i in todo]
                feats = _text_model().encode(texts, batch_size=64, normalize_embeddings=True,
                                             convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
            for j, i in enumerate(todo):
                out[i] = feats[j]
                _cache[keys[i]] = feats[j]
            while len(_cache) > CACHE_MAX:
                _cache.popitem(last=False)
    return out


def media_bytes(v) -> bytes:
    """The raw bytes of an image, audio or video value: a {"bytes", "path"} dict (Hugging Face, undecoded),
    bytes, or a PIL image. A dict with only a path is read from there (a Hugging Face or http URL)."""
    if isinstance(v, dict):
        b = v.get("bytes")
        if b:
            return bytes(b)
        p = v.get("path")
        if p and ("://" in p):
            try:
                import fsspec
                with fsspec.open(p, "rb") as f:
                    return f.read()
            except Exception:
                return b""
        return b""
    if isinstance(v, (bytes, bytearray)):
        return bytes(v)
    try:
        from PIL import Image
        if isinstance(v, Image.Image):
            buf = io.BytesIO()
            v.save(buf, format="PNG")
            return buf.getvalue()
    except Exception:
        pass
    return b""


def features(rows: list[dict], columns: list[str], kinds: list[str]) -> np.ndarray:
    """One feature vector per row: the encodings of the given columns, joined in order."""
    # long text is cut before tokenizing: the encoder reads at most 256 tokens anyway
    parts = [encode(k, [r.get(c) for r in rows]) if k in MEDIA else encode("text", [as_text(r.get(c))[:2000] for r in rows])
             for c, k in zip(columns, kinds)]
    return np.concatenate(parts, axis=1) if parts else np.zeros((len(rows), 0), np.float32)


image_bytes = media_bytes
