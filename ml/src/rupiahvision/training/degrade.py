"""Worse versions of a photo: how a phone sees a note when conditions are poor.

Used to train the "not Rupiah" detector (rejector.py), so that it learns what a note looks like
and not what a clean photo looks like, and to test it one condition at a time.
"""

from __future__ import annotations

import random

import cv2
import numpy as np

KINDS = (
    "low resolution", "heavy JPEG", "dark", "warm light", "cold light", "blur", "faded",
    "small in frame", "rotated", "fingers", "glare",
)  # fmt: skip
MAX_SIDE = 720


def degrade(image: np.ndarray, kind: str, rng: random.Random, scene: np.ndarray) -> np.ndarray:
    """One degradation of a BGR photo. `scene` is another photo, the background for `small`."""
    height, width = image.shape[:2]
    short = min(height, width)
    if kind == "low resolution":
        k = rng.uniform(90, 160) / short
        small = cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (width, height))
    if kind == "heavy JPEG":
        small = cv2.resize(image, None, fx=300 / short, fy=300 / short)
        quality = [cv2.IMWRITE_JPEG_QUALITY, rng.randint(12, 30)]
        return cv2.imdecode(cv2.imencode(".jpg", small, quality)[1], cv2.IMREAD_COLOR)
    if kind == "dark":
        noise = np.random.default_rng(rng.getrandbits(32)).normal(0, 6, image.shape)
        return _to_uint8(image * rng.uniform(0.3, 0.5) + noise)
    if kind in ("warm light", "cold light"):
        weak = rng.uniform(0.6, 0.8)
        gains = (weak, 0.92, 1.1) if kind == "warm light" else (1.15, 1.0, 0.75)
        return _to_uint8(image * np.array(gains))
    if kind == "blur":
        return cv2.GaussianBlur(image, (0, 0), short / 224 * rng.uniform(1.5, 3))
    if kind == "faded":
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)[..., None]
        return _to_uint8(image * 0.4 + grey * 0.6)
    if kind == "small in frame":
        side = min(scene.shape[:2])
        canvas = cv2.resize(scene[:side, :side], (800, 800))
        k = rng.uniform(0.5, 0.7) * 800 / max(height, width)
        note = cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        h, w = note.shape[:2]
        y, x = (min(rng.randint(100, max(101, 700 - n)), 800 - n) for n in (h, w))
        canvas[y : y + h, x : x + w] = note
        return canvas
    if kind == "rotated":
        turn = cv2.getRotationMatrix2D((width / 2, height / 2), rng.uniform(20, 340), 0.9)
        return cv2.warpAffine(image, turn, (width, height), borderMode=cv2.BORDER_REFLECT)
    if kind == "fingers":
        out = image.copy()
        for _ in range(3):
            centre = tuple(int(n / 2 + rng.uniform(-0.4, 0.4) * short) for n in (width, height))
            skin = (rng.randint(70, 130), rng.randint(110, 160), rng.randint(160, 215))
            size = (int(short * 0.09), int(short * 0.3))
            cv2.ellipse(out, centre, size, rng.uniform(0, 180), 0, 360, skin, -1)
        return out
    if kind == "glare":
        spot = np.zeros((height // 8, width // 8), np.float32)
        centre = tuple(int(n / 8 * rng.uniform(0.3, 0.7)) for n in (width, height))
        cv2.circle(spot, centre, max(1, int(short * 0.2 / 8)), 1, -1)
        spot = cv2.resize(cv2.GaussianBlur(spot, (0, 0), short / 80), (width, height))
        return _to_uint8(image + spot[..., None] * 230.0)
    raise ValueError(f"unknown degradation {kind!r}")


def degrade_mix(image: np.ndarray, rng: random.Random, scene: np.ndarray) -> np.ndarray:
    """One to three different degradations on top of each other."""
    for kind in rng.sample(KINDS, rng.choice((1, 2, 2, 3))):
        image = degrade(image, kind, rng, scene)
    return image


def _to_uint8(image: np.ndarray) -> np.ndarray:
    return np.clip(image, 0, 255).astype(np.uint8)
