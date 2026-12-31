"""A local language model for when Gemini is rate-limited: Qwen3-4B-Instruct, 4-bit, on Metal through MLX.

It answers only what nothing faster can: rows a rule's own decision model has no answer for yet, new text columns,
and compiling a constitution. Rows with images or video go to Qwen2.5-VL (see `see`); audio reaches the rules as text.
"""
from __future__ import annotations

import logging
import os
import threading

log = logging.getLogger("vector_relay.local_llm")

MODEL = os.environ.get("VECTOR_RELAY_LOCAL_LLM", "mlx-community/Qwen3-4B-Instruct-2507-4bit")
import gpu

_lock = gpu.LOCK            # one GPU user at a time (see gpu.py)
_model = None


def available() -> bool:
    if os.environ.get("VECTOR_RELAY_LOCAL_LLM", "") == "off":
        return False
    try:
        import mlx_lm  # noqa: F401
        return True
    except ImportError:
        return False


def _free_other(keep: str):
    """Only one local model is held at a time, so the machine keeps its memory for the run."""
    global _model, _vmodel
    if keep == "text" and _vmodel is not None:
        _vmodel = None
    if keep == "vision" and _model is not None:
        _model = None
    import gc
    gc.collect()
    cap_memory()


def cap_memory():
    """Hold MLX to a fixed share of GPU memory (VECTOR_RELAY_MLX_GB, default 4), so it fails inside this process
    instead of taking the machine down."""
    try:
        import mlx.core as mx
        mx.clear_cache()
        mx.set_cache_limit(256 * 1024 * 1024)
        mx.set_memory_limit(int(float(os.environ.get("VECTOR_RELAY_MLX_GB", "4")) * 1024 ** 3))
    except Exception:
        pass


def _load():
    global _model
    if _model is None:
        _free_other("text")
        from mlx_lm import load
        log.info("loading %s", MODEL)
        _model = load(MODEL)
    return _model


# A language model another service on this machine already serves (an OpenAI-compatible mlx_lm.server), used first so
# a second copy is never loaded on the same GPU. Empty turns it off.
SHARED = os.environ.get("VECTOR_RELAY_SHARED_LLM", "")


def _shared(system: str, messages: list[tuple[str, str]], max_tokens: int) -> str | None:
    if not SHARED:
        return None
    import requests
    try:
        r = requests.post(f"{SHARED}/v1/chat/completions", timeout=300, json={
            "messages": [{"role": "system", "content": system}] + [{"role": a, "content": t} for a, t in messages],
            "max_tokens": max_tokens, "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False}})
        if r.ok:
            return r.json()["choices"][0]["message"]["content"]
    except Exception:
        pass
    return None


def generate(system: str, messages: list[tuple[str, str]], max_tokens: int = 1024) -> str:
    """messages: (role, text) pairs, role "user" or "assistant". Returns the reply; blocking (run it in a thread)."""
    got = _shared(system, messages, max_tokens)
    if got is not None:
        return got
    from mlx_lm import generate as gen
    from mlx_lm.sample_utils import make_sampler
    with _lock:
        model, tok = _load()
        chat = [{"role": "system", "content": system}] + [{"role": r, "content": t} for r, t in messages]
        prompt = tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
        return gen(model, tok, prompt=prompt, max_tokens=max_tokens, sampler=make_sampler(temp=0.0), verbose=False)


VISION = os.environ.get("VECTOR_RELAY_LOCAL_VLM", "mlx-community/Qwen2.5-VL-3B-Instruct-4bit")
_vlock = _lock
_vmodel = None


def vision_available() -> bool:
    if os.environ.get("VECTOR_RELAY_LOCAL_VLM", "") == "off":
        return False
    try:
        import mlx_vlm  # noqa: F401
        return True
    except ImportError:
        return False


def see(system: str, text: str, images: list[bytes], max_tokens: int = 256) -> str:
    """The local vision model (Qwen2.5-VL) on text and pictures (an image, or a video's frames). Blocking."""
    global _vmodel
    import tempfile
    from mlx_vlm import generate as vgen, load as vload
    from mlx_vlm.prompt_utils import apply_chat_template
    with _vlock:
        if _vmodel is None:
            _free_other("vision")
            log.info("loading %s", VISION)
            m, p = vload(VISION)
            _vmodel = (m, p, m.config)
        model, proc, cfg = _vmodel
        files = []
        try:
            for b in images:
                f = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
                f.write(b)
                f.close()
                files.append(f.name)
            prompt = apply_chat_template(proc, cfg, f"{system}\n\n{text}", num_images=len(files))
            out = vgen(model, proc, prompt, image=files or None, max_tokens=max_tokens, temperature=0.0, verbose=False)
            return getattr(out, "text", out)
        finally:
            for f in files:
                os.unlink(f)
