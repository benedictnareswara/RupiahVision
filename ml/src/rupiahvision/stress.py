"""Stress test: how often the deployed model names a denomination for photos with no Rupiah.

The v1 test set has only a handful of "unknown" images. This scores the model the app serves
(web/public/model/) on several thousand Open Images photos, where every announcement is wrong.

data/stress/open_images.csv lists the photos, one group each:
    everyday      random sample of the Open Images validation split
    receipt, ticket, playing_card, credit_card
                  human-verified image-level tags of the same name
    money         tagged banknote, cash, money, currency or dollar: mostly coins and
                  foreign banknotes
Other photos with these tags are used to train the model (data/v1/negatives.csv). Tagged photos
were divided by photographer, so none has photos in both lists.
A photo with several tags is in the first of money, receipt, ticket, playing_card, credit_card
that applies; a random photo with any of these tags is in the tag's group, not everyday.
The tags are Open Images' own and not all are right: most photos tagged "credit card" show
people, badges or printed cards rather than payment cards.

Photos showing Rupiah notes were found by eye and left out of the list: f58472f6fc04cab8,
c5d75a4b37a8f7fe, 50ffe29ed322822a, 724773074a8757e0 (blurred, very likely Rp50.000) and
e898fc2923a79ecf (notes too small to rule Rupiah out).

Each photo is scored as one frame. The app is stricter: it speaks only when 3 of the last 5
frames agree, so these rates are not rates of spoken errors in use.

Usage (from ml/):
    uv run python -m rupiahvision.stress fetch   # download to data/public/open_images/
    uv run python -m rupiahvision.stress run     # write results/stress/<run>.json
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import sys
import urllib.request
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from rupiahvision import REPO_ROOT
from rupiahvision.data.frames import resize_to_max_side
from rupiahvision.data.inventory import DATA_DIR, read_csv
from rupiahvision.training import metrics

MANIFEST_COLUMNS = ("image_id", "open_images_split", "group")
NEGATIVE_COLUMNS = ("image_id", "open_images_split", "group", "split")
GROUPS = ("everyday", "receipt", "ticket", "playing_card", "credit_card", "money")
OPEN_IMAGES_SPLITS = ("train", "validation", "test")
IMAGE_URL = "https://s3.amazonaws.com/open-images-dataset/{split}/{image_id}.jpg"
MODEL_DIR = REPO_ROOT / "web" / "public" / "model"
STRESS_DIR = REPO_ROOT / "results" / "stress"
MAX_SIDE = 640
JPEG_QUALITY = 92
EXTRA_THRESHOLDS = (0.80, 0.90, 0.95, 0.99)
DOWNLOAD_WORKERS = 16
TIMEOUT_S = 30
ATTEMPTS = 3


def manifest_path(data_dir: Path = DATA_DIR) -> Path:
    return data_dir / "stress" / "open_images.csv"


def image_path(image_id: str, data_dir: Path = DATA_DIR) -> Path:
    return data_dir / "public" / "open_images" / f"{image_id}.jpg"


def load_manifest(data_dir: Path = DATA_DIR) -> list[dict]:
    rows = read_csv(manifest_path(data_dir), MANIFEST_COLUMNS)
    if not rows:
        raise SystemExit(f"{manifest_path(data_dir)} lists no images")
    if len({r["image_id"] for r in rows}) != len(rows):
        raise SystemExit("open_images.csv lists an image twice")
    for row in rows:
        if row["group"] not in GROUPS or row["open_images_split"] not in OPEN_IMAGES_SPLITS:
            raise SystemExit(f"open_images.csv: bad group or split in {row}")
    return rows


def negatives_path(data_dir: Path = DATA_DIR) -> Path:
    return data_dir / "v1" / "negatives.csv"


def load_negatives(data_dir: Path = DATA_DIR) -> list[dict]:
    """Photos without Rupiah used for training and validation: none may be in the stress test."""
    rows = read_csv(negatives_path(data_dir), NEGATIVE_COLUMNS)
    shared = {r["image_id"] for r in rows} & {r["image_id"] for r in load_manifest(data_dir)}
    if shared:
        raise SystemExit(f"{len(shared)} negatives are also in the stress test: {min(shared)}")
    if bad := [r for r in rows if r["split"] not in ("train", "val")]:
        raise SystemExit(f"negatives.csv: bad split in {bad[0]}")
    return rows


def download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=TIMEOUT_S) as response:
        return response.read()


def fetch_one(row: dict, data_dir: Path, get: Callable[[str], bytes]) -> str | None:
    """Download and scale one image; returns what went wrong, or None."""
    path = image_path(row["image_id"], data_dir)
    url = IMAGE_URL.format(split=row["open_images_split"], image_id=row["image_id"])
    for attempt in range(1, ATTEMPTS + 1):
        try:
            body = get(url)
            break
        except (OSError, http.client.HTTPException) as error:  # e.g. a cut-off transfer
            if attempt == ATTEMPTS:
                return f"{url}: {error}"
    image = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR) if body else None
    if image is None:
        return f"{url}: not a readable image"
    # Written under a temporary name, so an interrupted run never leaves half an image behind.
    partial = path.with_suffix(".part.jpg")
    image = resize_to_max_side(image, MAX_SIDE)
    if not cv2.imwrite(str(partial), image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
        return f"cannot write {partial}"
    partial.replace(path)
    return None


def fetch(
    data_dir: Path = DATA_DIR, get: Callable[[str], bytes] = download, negatives: bool = False
) -> list[str]:
    """Download the images not on disk yet; returns the failures."""
    rows = load_negatives(data_dir) if negatives else load_manifest(data_dir)
    todo = [r for r in rows if not image_path(r["image_id"], data_dir).exists()]
    image_path("x", data_dir).parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(DOWNLOAD_WORKERS) as pool:
        failures = [f for f in pool.map(lambda r: fetch_one(r, data_dir, get), todo) if f]
    print(
        f"{len(rows)} images listed: {len(rows) - len(todo)} already here, "
        f"{len(todo) - len(failures)} downloaded, {len(failures)} failed"
    )
    return failures


def preprocess(image: np.ndarray, spec: dict) -> np.ndarray:
    """Centre square of a BGR image as the model's 1x3xSxS input, like the app's crop."""
    height, width = image.shape[:2]
    side = min(height, width)
    y, x = (height - side) // 2, (width - side) // 2
    square = cv2.resize(
        image[y : y + side, x : x + side], (spec["size"],) * 2, interpolation=cv2.INTER_AREA
    )
    rgb = square[:, :, ::-1].astype(np.float32) / 255
    normalised = (rgb - np.float32(spec["mean"])) / np.float32(spec["std"])
    return normalised.transpose(2, 0, 1)[None]


def predict_logits(paths: list[Path], model_path: Path, spec: dict) -> np.ndarray:
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    logits = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise SystemExit(f"cannot read {path}; delete it and run fetch again")
        logits.append(session.run(None, {spec["name"]: preprocess(image, spec)})[0][0])
    return np.stack(logits)


def announcements(probs: np.ndarray, threshold: float, outputs: Sequence[str]) -> dict:
    """How many of these photos get a denomination at `threshold`, and which ones are said."""
    preds, announced = metrics.decide(probs, threshold)
    said = Counter(preds[announced].tolist())
    count = int(announced.sum())
    return {
        "threshold": threshold,
        "announced": count,
        "rate": count / len(probs),
        "ci95": list(metrics.wilson_ci(count, len(probs))),
        "said": {name: said[i] for i, name in enumerate(outputs) if i != metrics.UNKNOWN_INDEX},
    }


def run(
    data_dir: Path = DATA_DIR, model_dir: Path = MODEL_DIR, stress_dir: Path = STRESS_DIR
) -> dict:
    metadata = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
    rows = load_manifest(data_dir)
    paths = [image_path(r["image_id"], data_dir) for r in rows]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise SystemExit(
            f"{len(missing)} of {len(rows)} images are missing (first: {missing[0].name}). "
            "Run: python -m rupiahvision.stress fetch"
        )

    model_path = model_dir / "model.onnx"
    logits = predict_logits(paths, model_path, metadata["input"])
    probs = metrics.softmax(logits, metadata["temperature"])
    group_of = np.array([r["group"] for r in rows])
    groups = []
    for name in GROUPS:
        mask = group_of == name
        if not mask.any():
            continue
        groups.append(
            {
                "group": name,
                "n": int(mask.sum()),
                "deployed": announcements(probs[mask], metadata["threshold"], metadata["outputs"]),
                "other_thresholds": [
                    announcements(probs[mask], t, metadata["outputs"]) for t in EXTRA_THRESHOLDS
                ],
            }
        )

    result = {
        "run": metadata["run"],
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "images": len(rows),
        "temperature": metadata["temperature"],
        "threshold": metadata["threshold"],
        "frames_per_photo": 1,
        "note": "One frame per photo. The app speaks only when 3 of the last 5 frames agree.",
        "groups": groups,
    }
    stress_dir.mkdir(parents=True, exist_ok=True)
    out = stress_dir / f"{metadata['run']}.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for g in groups:
        d = g["deployed"]
        print(
            f"{g['group']}: {d['announced']}/{g['n']} announced ({d['rate']:.3f}, "
            f"95% CI {d['ci95'][0]:.3f}-{d['ci95'][1]:.3f})"
        )
    print(f"Wrote {out}")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    fetching = sub.add_parser("fetch", help="download the listed images")
    fetching.add_argument("--negatives", action="store_true", help="the training photos instead")
    sub.add_parser("run", help="score the deployed model on them")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--stress-dir", type=Path, default=STRESS_DIR)
    args = parser.parse_args(argv)
    if args.command == "run":
        run(args.data_dir, args.model_dir, args.stress_dir)
        return 0
    failures = fetch(args.data_dir, negatives=args.negatives)
    for failure in failures:
        print(f"  {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
