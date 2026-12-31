"""One lock for everything that runs on the GPU (PyTorch on Metal, and MLX).

macOS 15.0's GPU driver can panic the whole machine ("IOGPUMemory completeMemory() prepare count underflow") when one
process submits Metal work from several threads at once, as the encoders, Kev, Whisper and the local language models
would. Every GPU call takes this lock, so only one runs at a time. VECTOR_RELAY_GPU_LOCK=off removes it.
"""
import contextlib
import os
import threading

LOCK = threading.RLock()


def hold():
    return contextlib.nullcontext() if os.environ.get("VECTOR_RELAY_GPU_LOCK") == "off" else LOCK
