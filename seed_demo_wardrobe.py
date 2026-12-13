"""Populate the Virtual Wardrobe's demo user with 200 CC0 clothing images.

Run this file from the same directory as app.py:
    python seed_demo_wardrobe.py

The script downloads a balanced sample from the CC0 Clothing Dataset and
passes every image through the app's own ClosetDB.add_item() pipeline, so
captions, colors, categories, embeddings, and image files are stored normally.
"""

from __future__ import annotations

import csv
import io
import random
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

from PIL import Image, UnidentifiedImageError

# Import the same database class used by app.py. Keep this script beside app.py.
from app import ensure_db

DATASET_RAW = "https://raw.githubusercontent.com/alexeygrigorev/clothing-dataset/master"
CSV_URL = f"{DATASET_RAW}/images.csv"
IMAGE_URL = f"{DATASET_RAW}/images/{{image_id}}.jpg"
TARGET_COUNT = 200
USER_ID = "demo"  # Must match the ID used in the app's Unlock screen.
RANDOM_SEED = 42


def fetch_bytes(url: str, attempts: int = 4) -> bytes:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "VirtualWardrobe-University-Demo/1.0"},
    )
    last_error = None
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Could not download {url}: {last_error}")


def select_balanced_rows(rows: list[dict[str, str]], count: int) -> list[dict[str, str]]:
    # Exclude children's clothing for a more consistent adult demo wardrobe.
    eligible = [r for r in rows if r.get("kids", "").strip().lower() not in {"true", "1", "yes"}]
    if len(eligible) < count:
        eligible = rows
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in eligible:
        grouped[row.get("label", "Other")].append(row)

    rng = random.Random(RANDOM_SEED)
    labels = sorted(grouped)
    for label in labels:
        rng.shuffle(grouped[label])

    selected = []
    # Round-robin categories so the sample is not dominated by one class.
    while len(selected) < count:
        added_this_round = False
        for label in labels:
            if grouped[label] and len(selected) < count:
                selected.append(grouped[label].pop())
                added_this_round = True
        if not added_this_round:
            break
    return selected


def main() -> int:
    print("Downloading CC0 clothing dataset index...")
    csv_bytes = fetch_bytes(CSV_URL)
    rows = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8-sig"))))
    if not rows or not {"image", "label"}.issubset(rows[0]):
        raise RuntimeError("Dataset CSV did not have the expected image and label columns.")

    selected = select_balanced_rows(rows, TARGET_COUNT)
    if len(selected) < TARGET_COUNT:
        raise RuntimeError(f"Only {len(selected)} usable dataset records were found.")

    db = ensure_db(USER_ID)
    already_added = {item.get("filename", "") for item in db.all_items()}
    print(f"Selected {len(selected)} images across clothing categories.")
    print(f"Existing items in data/{USER_ID}: {len(already_added)}")
    print("Each image will now be processed by the app's BLIP and CLIP models.")
    print("This can take a while on a CPU-only computer. Keep this terminal open.\n")

    added = 0
    skipped = 0
    failed = 0
    for position, row in enumerate(selected, start=1):
        image_id = str(row["image"]).strip()
        original_name = f"cc0_{image_id}.jpg"
        if any(name.endswith(original_name) for name in already_added):
            skipped += 1
            continue

        try:
            raw = fetch_bytes(IMAGE_URL.format(image_id=image_id))
            with Image.open(io.BytesIO(raw)) as opened:
                pil_image = opened.convert("RGB")
            db.add_item(pil_image, original_name)
            added += 1
            print(f"[{position:03d}/{len(selected)}] Added {row.get('label', 'clothing')}: {original_name}")
        except (RuntimeError, OSError, UnidentifiedImageError, Exception) as exc:
            failed += 1
            print(f"[{position:03d}/{len(selected)}] FAILED {original_name}: {exc}")

    total = len(db.all_items())
    print("\nImport finished.")
    print(f"New items added: {added}")
    print(f"Already present/skipped: {skipped}")
    print(f"Failed images: {failed}")
    print(f"Total items now in data/{USER_ID}: {total}")
    print("Open the app, unlock with user ID 'demo', then open My wardrobe and click Show my clothes.")
    if total < TARGET_COUNT:
        print(f"WARNING: The demo wardrobe currently has fewer than {TARGET_COUNT} items.")
        return 1
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nImport cancelled. Items processed so far remain safely saved in the demo wardrobe.")
        raise SystemExit(130)
    except Exception as error:
        print(f"\nImport error: {error}", file=sys.stderr)
        raise SystemExit(1)
