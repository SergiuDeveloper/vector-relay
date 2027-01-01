"""Settings. Secrets come from the environment or, on macOS, the login Keychain; never from the repository."""
from __future__ import annotations

import os
import secrets
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("VECTOR_RELAY_DATA", ROOT / "data"))
MODELS_DIR = DATA / "models"
PROJECTS_DIR = DATA / "projects"
JOBS_DIR = DATA / "jobs"
for d in (DATA, MODELS_DIR, PROJECTS_DIR, JOBS_DIR):
    d.mkdir(parents=True, exist_ok=True)

WEB_DIST = ROOT / "web" / "dist"


def secret(name: str) -> str | None:
    v = os.environ.get(name)
    if v:
        return v
    try:
        out = subprocess.run(["security", "find-generic-password", "-s", name, "-w"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:
        return None


def session_secret() -> bytes:
    p = DATA / "session.key"
    if not p.exists():
        p.write_bytes(secrets.token_bytes(32))
        p.chmod(0o600)
    return p.read_bytes()


# The teacher: the smallest, quickest Gemini model.
GEMINI_MODEL = os.environ.get("VECTOR_RELAY_GEMINI_MODEL", "gemini-3.5-flash-lite")
# each model has its own free daily quota: when one is used up, requests go to the next until the quota resets
GEMINI_MODELS = [GEMINI_MODEL] + [m for m in os.environ.get("VECTOR_RELAY_GEMINI_FALLBACKS", "").split(",")
                                  if m.strip() and m.strip() != GEMINI_MODEL]
_exhausted: dict[str, float] = {}   # model -> when its daily quota is back


def gemini_model() -> str:
    """The model to call now: the first one whose daily quota is not used up (the last one otherwise)."""
    import time
    for m in GEMINI_MODELS:
        if _exhausted.get(m, 0) <= time.time():
            return m
    return GEMINI_MODELS[-1]


def quota_used_up(model: str, seconds: float | None) -> bool:
    """Mark a model's daily quota as used up. True when another model is left to try."""
    import time
    _exhausted[model] = time.time() + (seconds or 6 * 3600)
    return any(_exhausted.get(m, 0) <= time.time() for m in GEMINI_MODELS)
# Paid-tier prices per million tokens, used only for the cost estimates on the dashboards.
PRICE_IN, PRICE_OUT = 0.30, 2.50
BATCH_DISCOUNT = 0.5

AKP_MCP_URL = os.environ.get("VECTOR_RELAY_AKP_MCP", "https://agent-knowledge-protocol.com/v1/mcp")

# Local encoders that turn each value into the features the decision models read.
TEXT_ENCODER = os.environ.get("VECTOR_RELAY_TEXT_ENCODER", "intfloat/multilingual-e5-small")
AUDIO_ENCODER = os.environ.get("VECTOR_RELAY_AUDIO_ENCODER", "laion/clap-htsat-unfused")
IMAGE_ENCODER = os.environ.get("VECTOR_RELAY_IMAGE_ENCODER", "openai/clip-vit-base-patch32")

# The decision loop.
CONFIDENCE = 0.90        # a decision model answers only when it is at least this sure
MIN_LABELS = 32          # Gemini labels at least this many rows before a model may answer
TRUST_ACCURACY = 0.92    # and the model must agree with Gemini this often on rows it was sure of
TRUST_EVIDENCE = 20      # measured on at least this many rows
ROWS_PER_REQUEST = 8     # rows packed into one Gemini request (half that for new text columns): on a judgment rule, packs of 20 agreed with packs of 5 on only 42 of 100 rows
IMAGE_ROWS_PER_REQUEST = 6
MAX_INLINE_BYTES = 8 * 1024 * 1024   # media larger than this is not sent to Gemini inline
CONCURRENCY = 6
CHUNK = 128              # rows read per step of the loop
MAX_ROWS = int(os.environ.get("VECTOR_RELAY_MAX_ROWS", "1000000"))   # the most rows one project may process, for every account, live or not
SHARD_ROWS = 1000          # kept rows per Parquet shard uploaded to the Hub
LOCAL_RESULT_ROWS = 5000   # kept rows stored here when a project has no output dataset

# Judge access: a second password for hackathon judges, with limits so a public link cannot run up a bill.
JUDGE_MAX_ROWS = 1_000_000     # rows per project for guest (judge) accounts too
JUDGE_DAILY_ROWS = int(os.environ.get("VECTOR_RELAY_JUDGE_DAILY_ROWS", 2_000_000))  # rows per guest account per day
JUDGE_DAILY_USD = 1.50         # Gemini spend per judge account per day
JUDGE_POOL_DAILY_USD = 10.0    # Gemini spend of all judge accounts together per day

CONTACT_FROM = os.environ.get("VECTOR_RELAY_CONTACT_FROM", "VectorRelay <contact@vector-relay.com>")

AKP_TIMEOUT = float(os.environ.get("VECTOR_RELAY_AKP_TIMEOUT", "90"))          # seconds for one batch of fact checks
AKP_RETRY_AFTER = float(os.environ.get("VECTOR_RELAY_AKP_RETRY_AFTER", "300"))  # after a failure, skip AKP this long
