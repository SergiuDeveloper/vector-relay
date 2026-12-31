"""Starter projects: public Hugging Face datasets every new account gets, ready to filter at once.

Like every project, a starter points at a Hugging Face dataset and its rows are streamed during a run.
Only each starter's columns and first 25 rows are fetched once, for the website.
"""
from __future__ import annotations

import json
import shutil
import threading
import time

import db
from config import DATA
from data_io import inspect_hf, sample_path, write_rows

SEED_DIR = DATA / "seed"
SEED_DIR.mkdir(exist_ok=True)
_lock = threading.Lock()

STARTERS = [
    {
        "key": "yelp-reviews",
        "name": "Restaurant and shop reviews",
        "description": "Yelp reviews with their star ratings.",
        "source": {"name": "Yelp/yelp_review_full", "config": None, "split": "test"},
        "rows": 500,
        "constitution": "Keep reviews of three stars or more that still complain about the service, "
                        "and add a column saying whether the reviewer would come back (yes or no).",
    },
    {
        "key": "languages",
        "name": "Short texts in twenty languages",
        "description": "Reviews and sentences in twenty languages, with each one's language code.",
        "source": {"name": "papluca/language-identification", "config": None, "split": "test"},
        "rows": 500,
        "constitution": "Keep only texts in Spanish or French that are positive, and add a column with "
                        "their topic: products, food, travel, entertainment or other. Drop the labels column.",
    },
    {
        "key": "small-photos",
        "name": "Small photos",
        "description": "CIFAR-10 photos, 32 by 32 pixels.",
        "source": {"name": "uoft-cs/cifar10", "config": None, "split": "test"},
        "rows": 300,
        "constitution": "Keep only photos of animals, and add a column with the animal's name. "
                        "Make a grayscale copy of each kept photo.",
    },
    {
        "key": "sounds",
        "name": "Everyday sounds",
        "description": "Five-second recordings from ESC-50: animals, nature, people, home and city sounds.",
        "source": {"name": "ashraq/esc50", "config": None, "split": "train"},
        "rows": 200,
        "constitution": "Keep only recordings of animals, and add a column saying whether the animal is "
                        "a pet or a wild animal. Keep only the audio and category columns.",
    },
]


def build(starter: dict) -> dict:
    """The starter's columns, size and sample, fetched once."""
    meta = SEED_DIR / f"{starter['key']}.json"
    if meta.exists():
        return json.loads(meta.read_text())
    schema, total, sample = inspect_hf(starter["source"])
    write_rows(SEED_DIR / f"{starter['key']}.parquet", sample)
    info = {"schema": schema, "total": total}
    meta.write_text(json.dumps(info))
    return info


def prepare():
    """Fetch every starter's sample once, in the background, so sign-ins are instant."""
    def work():
        for s in STARTERS:
            try:
                with _lock:
                    build(s)
            except Exception as e:
                print(f"starter {s['key']} not ready: {e}")
    threading.Thread(target=work, daemon=True).start()


def give_starter_projects(account: dict):
    for s in STARTERS:
        try:
            with _lock:
                info = build(s)
        except Exception as e:
            print(f"starter {s['key']} skipped: {e}")
            continue
        pid = db.new_id("prj")
        shutil.copy(SEED_DIR / f"{s['key']}.parquet", sample_path(pid))
        now = time.time()
        rows = min(s["rows"], info["total"]) if info.get("total") else s["rows"]
        db.insert("projects", id=pid, account_id=account["id"], name=s["name"], description=s["description"],
                  source={"type": "hf", **s["source"], "max_rows": s["rows"], "starter": s["key"]},
                  schema=info["schema"], rows=rows, dataset_rows=info.get("total"),
                  constitution=s["constitution"], dql="", status="ready", created=now, updated=now)
