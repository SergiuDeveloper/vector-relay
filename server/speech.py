"""Speech to text, and video frames with what is said over them.

Audio is never judged as sound: an audio column is read as the words spoken in it (Whisper, on Metal through MLX),
and every rule, model and fallback sees that text. A video is read as a few frames, each with the speech around it,
so Gemini or the local vision model can line up what is shown with what is said.
"""
from __future__ import annotations

import hashlib
import io
import logging
import os
import tempfile
import threading
from collections import OrderedDict

log = logging.getLogger("vector_relay.speech")

WHISPER = os.environ.get("VECTOR_RELAY_WHISPER", "mlx-community/whisper-large-v3-turbo-q4")   # 4-bit, about 0.5 GB
FRAMES = 8                    # frames read from each video
import local_llm

_lock = local_llm._lock       # Whisper never runs at the same time as the local language models
_cache: OrderedDict[str, dict] = OrderedDict()


def _bytes(v) -> bytes | None:
    if isinstance(v, (bytes, bytearray)):
        return bytes(v)
    if isinstance(v, dict):
        if v.get("bytes"):
            return v["bytes"]
        if v.get("path") and os.path.exists(v["path"]):
            return open(v["path"], "rb").read()
    if isinstance(v, str) and os.path.exists(v):
        return open(v, "rb").read()
    return None


def transcribe(v) -> dict:
    """-> {"text": the words spoken, "segments": [(start s, end s, text)]}; empty when nothing is said."""
    b = _bytes(v)
    if not b:
        return {"text": "", "segments": []}
    key = hashlib.sha1(b).hexdigest()
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
        import mlx_whisper
        with tempfile.NamedTemporaryFile(suffix=".media") as f:
            f.write(b)
            f.flush()
            try:
                out = mlx_whisper.transcribe(f.name, path_or_hf_repo=WHISPER, verbose=None,
                                             condition_on_previous_text=False, no_speech_threshold=0.6)
            except Exception:
                log.exception("could not transcribe")
                out = {"text": "", "segments": []}
        segs = [(float(s["start"]), float(s["end"]), s["text"].strip()) for s in out.get("segments", [])
                if s.get("no_speech_prob", 0) < 0.6 and s.get("text", "").strip()]
        res = {"text": " ".join(t for _, _, t in segs), "segments": segs}
        _cache[key] = res
        while len(_cache) > 2048:
            _cache.popitem(last=False)
        return res


def speech_text(v) -> str:
    t = transcribe(v)["text"]
    return t if t else "(no speech)"


def video_frames(v, n: int = FRAMES) -> list[tuple[float, bytes]]:
    """-> [(time s, JPEG bytes)], n frames spread over the video."""
    b = _bytes(v)
    if not b:
        return []
    import av
    out = []
    try:
        with av.open(io.BytesIO(b)) as c:
            s = c.streams.video[0]
            dur = float(c.duration / 1e6) if c.duration else float((s.duration or 0) * (s.time_base or 0)) or 10.0
            for k in range(n):
                t = dur * (k + 0.5) / n
                c.seek(int(t / s.time_base), stream=s, any_frame=False, backward=True)
                for fr in c.decode(s):
                    if fr.time is not None and fr.time + 0.05 < t:
                        continue   # the seek lands on the keyframe before t; decode on to t itself
                    img = fr.to_image()
                    img.thumbnail((512, 512))
                    buf = io.BytesIO()
                    img.convert("RGB").save(buf, "JPEG", quality=80)
                    out.append((t, buf.getvalue()))
                    break
    except Exception:
        log.exception("could not read frames")
    return out


def video_timeline(v, n: int = FRAMES) -> list[tuple[float, bytes, str]]:
    """-> [(time s, frame JPEG, what is said around that frame)]."""
    frames = video_frames(v, n)
    segs = transcribe(v)["segments"] if frames else []
    if not frames:
        return []
    times = [t for t, _ in frames]
    bounds = [0.0] + [(a + b) / 2 for a, b in zip(times, times[1:])] + [float("inf")]
    out = []
    for k, (t, jpg) in enumerate(frames):
        lo, hi = bounds[k], bounds[k + 1]
        said = " ".join(txt for s, e, txt in segs if s < hi and e > lo)
        out.append((t, jpg, said))
    return out


def clock(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"
