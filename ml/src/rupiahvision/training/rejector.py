"""Teach the deployed model what is not Rupiah, without touching how it tells notes apart.

The v1 model saw 78 "unknown" training images and names a denomination for many things that are
not Rupiah (rupiahvision.stress). This replaces only its "unknown" score: a small network (one
hidden layer) reads the same image features and is trained on thousands of photos without
Rupiah (data/v1/negatives.csv). Every other weight and all seven denomination scores stay
exactly as they were, so it never swaps one denomination for another.

    train    needs the base ONNX model (the deployed one works, the original scores are kept
             inside it), the Kaggle photos (public import-kaggle) and the negatives
             (stress fetch, stress fetch --negatives). The Roboflow photos are used too where
             they are on disk. Writes the new model to web/public/model/ and the comparison
             below to results/rejector/<run>.json.
    evaluate compares the deployed model with its original scores again, for example once more
             of the photos are on disk.

Reported before and after: val and test banknotes per source dataset, the Kaggle ones also
under each degradation (degrade.py), and the held-out photos of the stress test. The threshold
is the lowest at which at most 1% of announcements are wrong on validation: banknotes and
photos without Rupiah, each both clean and degraded.

Usage (from ml/):
    uv run python -m rupiahvision.training.rejector train
    uv run python -m rupiahvision.training.rejector evaluate
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper
from torch import nn

from rupiahvision import REPO_ROOT, stress
from rupiahvision.data.frames import resize_to_max_side
from rupiahvision.data.inventory import DATA_DIR
from rupiahvision.training import metrics
from rupiahvision.training.data import OUTPUTS, eval_transform, load_split_rows, train_transform
from rupiahvision.training.degrade import KINDS, MAX_SIDE, degrade, degrade_mix

RUN = "mobilenet_v3_large_v1_1"
BASE_RUN = "mobilenet_v3_large"
RESULTS_DIR = REPO_ROOT / "results" / "rejector"
BASE_EVAL = REPO_ROOT / "results" / "eval" / f"{BASE_RUN}.json"
TARGET_RISK = 0.01
HIDDEN = 64
EPOCHS = 12
# Views per training photo as (augmented like v1 training, degraded). There are 20 times more
# photos without Rupiah than with, so banknotes get more views each.
VIEWS = {"note": (16, 14), "lookalike": (6, 4), "other": (1, 1)}
LOOKALIKES = ("money", "receipt", "ticket", "playing_card", "credit_card")
BASE_LOGITS = "base_logits"
WORKERS = 4


def base_graph(model: onnx.ModelProto) -> onnx.ModelProto:
    """The model as v1 trained it: undoes an earlier attach()."""
    base = onnx.ModelProto()
    base.CopyFrom(model)
    graph = base.graph
    made = {o for n in graph.node for o in n.output}
    if BASE_LOGITS in made:
        kept = [n for n in graph.node if not n.name.startswith("rejector/")]
        weights = [w for w in graph.initializer if not w.name.startswith("rejector/")]
        del graph.node[:], graph.initializer[:]
        graph.node.extend(kept)
        graph.initializer.extend(weights)
        rename_output(graph, BASE_LOGITS, "logits")
    return base


def rename_output(graph: onnx.GraphProto, old: str, new: str) -> None:
    for node in graph.node:
        for i, name in enumerate(node.output):
            if name == old:
                node.output[i] = new


def feature_name(graph: onnx.GraphProto) -> str:
    """The pooled image features: what the first fully connected layer reads."""
    return next(n for n in graph.node if n.op_type == "Gemm").input[0]


class Rejector(nn.Module):
    """Image features -> the calibrated "unknown" score."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor, hidden: int = HIDDEN):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.inner = nn.Linear(len(mean), hidden)
        self.outer = nn.Linear(hidden, 1)
        self.drop = nn.Dropout(0.3)
        self.act = nn.Hardswish()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop((x - self.mean) / self.std)
        return self.outer(self.drop(self.act(self.inner(x))))


def attach(base: onnx.ModelProto, net: Rejector, temperature: float) -> onnx.ModelProto:
    """The base model with its "unknown" logit replaced by the rejector's."""
    model = onnx.ModelProto()
    model.CopyFrom(base)
    graph = model.graph
    features = feature_name(graph)
    rename_output(graph, "logits", BASE_LOGITS)
    with torch.no_grad():
        # Folded into the first layer: (x - mean) / std. The app divides by the temperature,
        # the rejector was trained on scores already divided, hence the factor in the second.
        inner = net.inner.weight / net.std
        tensors = {
            "w1": inner.T,
            "b1": net.inner.bias - inner @ net.mean,
            "w2": net.outer.weight.T * temperature,
            "b2": net.outer.bias * temperature,
        }
    for name, value in tensors.items():
        array = value.numpy().astype(np.float32)
        graph.initializer.append(numpy_helper.from_array(array, f"rejector/{name}"))
    for name, bound in (("from", 1), ("to", len(OUTPUTS))):
        array = np.array([bound], np.int64)
        graph.initializer.append(numpy_helper.from_array(array, f"rejector/{name}"))

    def node(op: str, inputs: list[str], output: str, **attributes) -> None:
        graph.node.append(
            helper.make_node(op, inputs, [output], name=f"rejector/{output}", **attributes)
        )

    node("Gemm", [features, "rejector/w1", "rejector/b1"], "rejector/hidden")
    node("HardSwish", ["rejector/hidden"], "rejector/active")
    node("Gemm", ["rejector/active", "rejector/w2", "rejector/b2"], "rejector/unknown")
    node("Slice", [BASE_LOGITS, "rejector/from", "rejector/to", "rejector/from"], "rejector/notes")
    node("Concat", ["rejector/unknown", "rejector/notes"], "logits", axis=1)
    onnx.checker.check_model(model)
    return model


# One photo in one view. `kind` is "clean", "augmented", "mix" or one of degrade.KINDS.
Job = tuple[str, str, int]
_worker: dict = {}


def _start_worker(model: bytes, scenes: list[str]) -> None:
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    _worker["session"] = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
    _worker["scenes"] = scenes


def _view(job: Job, size: int) -> tuple[np.ndarray, np.ndarray]:
    path, kind, seed = job
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"cannot read {path}")
    rng = random.Random(f"{Path(path).name}:{kind}:{seed}")
    transform = eval_transform(size)
    if kind not in ("clean", "augmented"):
        image = resize_to_max_side(image, MAX_SIDE)
        scene = cv2.imread(rng.choice(_worker["scenes"]), cv2.IMREAD_COLOR)
        mix = kind == "mix"
        image = degrade_mix(image, rng, scene) if mix else degrade(image, kind, rng, scene)
    if kind == "augmented" or (kind == "mix" and seed % 2):
        transform = train_transform(size)
    torch.manual_seed(rng.getrandbits(32))
    rgb = torch.from_numpy(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
    logits, features = _worker["session"].run(None, {"input": transform(rgb).numpy()[None]})
    return logits[0], features[0]


def extract(
    base: onnx.ModelProto, jobs: list[Job], scenes: list[str], size: int, workers: int = WORKERS
) -> tuple[np.ndarray, np.ndarray]:
    """(base logits, image features) for every job."""
    model = onnx.ModelProto()
    model.CopyFrom(base)
    model.graph.output.append(
        helper.make_tensor_value_info(feature_name(model.graph), TensorProto.FLOAT, None)
    )
    start = (model.SerializeToString(), scenes)
    with ProcessPoolExecutor(workers, initializer=_start_worker, initargs=start) as pool:
        rows = list(pool.map(partial(_view, size=size), jobs, chunksize=32))
    return np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows])


def fit(
    features: np.ndarray, base_logits: np.ndarray, labels: np.ndarray, temperature: float
) -> Rejector:
    """Train on cached features. The denomination scores enter the loss but never change."""
    torch.manual_seed(0)
    x = torch.from_numpy(features)
    notes = torch.from_numpy(base_logits[:, 1:] / temperature)
    y = torch.from_numpy(labels)
    is_note = y != metrics.UNKNOWN_INDEX
    weight = torch.where(is_note, (~is_note).sum() / is_note.sum(), 1.0)
    net = Rejector(x.mean(0), x.std(0) + 1e-3)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(y)).split(256):
            scores = torch.cat([net(x[batch]), notes[batch]], dim=1)
            loss = nn.functional.cross_entropy(scores, y[batch], reduction="none")
            optimizer.zero_grad()
            (loss * weight[batch]).mean().backward()
            optimizer.step()
    return net.eval()


def note_rows(data_dir: Path) -> list[dict]:
    """The v1 photos that are on disk. A dataset counts only if all its photos are there."""
    rows = [r for split in load_split_rows(data_dir).values() for r in split]
    present = []
    for dataset in sorted({r["dataset"] for r in rows}):
        mine = [r for r in rows if r["dataset"] == dataset]
        found = sum((data_dir / r["path"]).exists() for r in mine)
        if found == len(mine):
            present += mine
        elif found:
            raise SystemExit(f"{dataset}: only {found} of {len(mine)} photos are on disk")
    if not present:
        raise SystemExit("no v1 photos on disk; run: python -m rupiahvision.public import-kaggle")
    return present


def scene_paths(data_dir: Path) -> list[str]:
    everyday = ("everyday", "wood", "floor", "table", "tablecloth")
    rows = [
        r for r in stress.load_negatives(data_dir)
        if r["split"] == "train" and r["group"] in everyday
    ]  # fmt: skip
    return [str(stress.image_path(r["image_id"], data_dir)) for r in rows]


def training_jobs(data_dir: Path) -> list[tuple[Job, int, str]]:
    """(job, label, split) for training and for choosing the threshold."""
    photos = [
        (str(data_dir / r["path"]), OUTPUTS.index(r["label"]), r["split"], "note")
        for r in note_rows(data_dir)
        if r["split"] != "test"
    ]
    for r in stress.load_negatives(data_dir):
        kind = "lookalike" if r["group"] in LOOKALIKES else "other"
        path = str(stress.image_path(r["image_id"], data_dir))
        photos.append((path, metrics.UNKNOWN_INDEX, r["split"], kind))
    jobs = []
    for path, label, split, kind in photos:
        views = [("clean", 0)]
        if split == "train":
            augmented, mixed = VIEWS["lookalike" if kind == "note" and label == 0 else kind]
            views += [("augmented", i) for i in range(augmented)]
            views += [("mix", i) for i in range(mixed)]
        else:
            views.append(("mix", 0))
        jobs += [((path, view, seed), label, split) for view, seed in views]
    return jobs


def outcome(probs: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    result = metrics.selective_metrics(probs, labels, threshold)
    return {k: result[k] for k in ("coverage", "announcements", "wrong_announcements")}


def compare(
    base: onnx.ModelProto,
    net_scores,
    data_dir: Path,
    size: int,
    temperature: float,
    thresholds: tuple[float, float],
) -> dict:
    """Before and after, on photos that neither training nor the threshold has seen."""
    scenes = scene_paths(data_dir)

    def both(jobs: list[Job]) -> tuple[np.ndarray, np.ndarray]:
        logits, features = extract(base, jobs, scenes, size)
        before = metrics.softmax(logits, temperature)
        return before, metrics.softmax(net_scores(logits, features), temperature)

    notes = []
    rows = [r for r in note_rows(data_dir) if r["label"] != "unknown" and r["split"] != "train"]
    for dataset in sorted({r["dataset"] for r in rows}):
        for split in ("val", "test"):
            mine = [r for r in rows if r["dataset"] == dataset and r["split"] == split]
            labels = np.array([OUTPUTS.index(r["label"]) for r in mine])
            for kind in ("clean", *KINDS):
                before, after = both([(str(data_dir / r["path"]), kind, 1) for r in mine])
                notes.append(
                    {
                        "dataset": dataset,
                        "split": split,
                        "condition": kind,
                        "n": len(mine),
                        "before": outcome(before, labels, thresholds[0]),
                        "after": outcome(after, labels, thresholds[1]),
                    }
                )

    held_out = stress.load_manifest(data_dir)
    paths = [(str(stress.image_path(r["image_id"], data_dir)), "clean", 0) for r in held_out]
    before, after = both(paths)
    others = []
    for group in stress.GROUPS:
        mask = np.array([r["group"] == group for r in held_out])
        if not mask.any():
            continue
        n = int(mask.sum())
        counts = [
            int(metrics.decide(p[mask], t)[1].sum())
            for p, t in zip((before, after), thresholds, strict=True)
        ]
        others.append(
            {
                "group": group,
                "n": n,
                **{
                    when: {"announced": c, "rate": c / n, "ci95": list(metrics.wilson_ci(c, n))}
                    for when, c in zip(("before", "after"), counts, strict=True)
                },
            }
        )
    return {"notes": notes, "photos_without_rupiah": others}


def write_results(run: str, metadata: dict, thresholds, comparison: dict, extra: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result = {
        "run": run,
        "base_run": BASE_RUN,
        "temperature": metadata["temperature"],
        "threshold_before": thresholds[0],
        "threshold_after": thresholds[1],
        **extra,
        **comparison,
    }
    path = RESULTS_DIR / f"{run}.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for r in comparison["notes"]:
        if r["condition"] == "clean":
            print(f"{r['dataset']} {r['split']}: {r['before']} -> {r['after']}")
    for r in comparison["photos_without_rupiah"]:
        b, a = r["before"]["announced"], r["after"]["announced"]
        print(f"{r['group']}: {b} -> {a} of {r['n']}")
    print(f"Wrote {path}")


def base_threshold() -> float:
    return json.loads(BASE_EVAL.read_text(encoding="utf-8"))["calibration"]["threshold"]


def train(data_dir: Path = DATA_DIR, model_dir: Path = stress.MODEL_DIR) -> None:
    metadata = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
    size, temperature = metadata["input"]["size"], metadata["temperature"]
    base = base_graph(onnx.load(str(model_dir / "model.onnx")))
    listed = training_jobs(data_dir)
    print(f"{len(listed)} views to read")
    logits, features = extract(base, [j for j, _, _ in listed], scene_paths(data_dir), size)
    labels = np.array([label for _, label, _ in listed])
    training = np.array([split == "train" for _, _, split in listed])
    net = fit(features[training], logits[training], labels[training], temperature)

    def net_scores(base_logits: np.ndarray, x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            unknown = net(torch.from_numpy(x)).numpy() * temperature
        return np.concatenate([unknown, base_logits[:, 1:]], axis=1)

    val = ~training
    val_probs = metrics.softmax(net_scores(logits[val], features[val]), temperature)
    threshold = metrics.choose_threshold(val_probs, labels[val], TARGET_RISK)
    chosen = metrics.selective_metrics(val_probs, labels[val], threshold)

    model = attach(base, net, temperature)
    x = np.random.default_rng(0).standard_normal((1, 3, size, size)).astype(np.float32)
    old, new = (
        ort.InferenceSession(m.SerializeToString()).run(["logits"], {"input": x})[0]
        for m in (base, model)
    )
    if not np.array_equal(old[:, 1:], new[:, 1:]):
        raise SystemExit("the denomination scores changed")

    thresholds = (base_threshold(), threshold)
    comparison = compare(base, net_scores, data_dir, size, temperature, thresholds)
    onnx.save(model, str(model_dir / "model.onnx"))
    metadata.update(run=RUN, threshold=threshold)
    (model_dir / "model.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    counts = {
        name: {
            split: len({j[0] for j, label, s in listed if s == split and (label > 0) == is_note})
            for split in ("train", "val")
        }
        for name, is_note in (("notes", True), ("without_rupiah", False))
    }
    write_results(
        RUN, metadata, thresholds, comparison, {"photos": counts, "threshold_on_val": chosen}
    )


def evaluate(data_dir: Path = DATA_DIR, model_dir: Path = stress.MODEL_DIR) -> None:
    """Score the deployed model again, reading its own rejector out of the ONNX file."""
    metadata = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
    model = onnx.load(str(model_dir / "model.onnx"))
    weights = {w.name: numpy_helper.to_array(w) for w in model.graph.initializer}
    if "rejector/w1" not in weights:
        raise SystemExit("the deployed model has no rejector; run train first")

    def net_scores(base_logits: np.ndarray, x: np.ndarray) -> np.ndarray:
        hidden = x @ weights["rejector/w1"] + weights["rejector/b1"]
        active = hidden * np.clip(hidden / 6 + 0.5, 0, 1)
        unknown = active @ weights["rejector/w2"] + weights["rejector/b2"]
        return np.concatenate([unknown, base_logits[:, 1:]], axis=1)

    thresholds = (base_threshold(), metadata["threshold"])
    size, temperature = metadata["input"]["size"], metadata["temperature"]
    comparison = compare(base_graph(model), net_scores, data_dir, size, temperature, thresholds)
    path = RESULTS_DIR / f"{metadata['run']}.json"
    earlier = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    extra = {k: earlier[k] for k in ("photos", "threshold_on_val") if k in earlier}
    write_results(metadata["run"], metadata, thresholds, comparison, extra)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train", help="train, write the model into the app, and compare")
    sub.add_parser("evaluate", help="compare the deployed model with its original scores")
    args = parser.parse_args(argv)
    train() if args.command == "train" else evaluate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
