"""The "not Rupiah" detector on made-up features and a tiny ONNX model."""

import random

import numpy as np
import onnxruntime as ort
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper

from rupiahvision import stress
from rupiahvision.data.inventory import read_csv, write_csv
from rupiahvision.training import metrics
from rupiahvision.training.degrade import KINDS, degrade, degrade_mix
from rupiahvision.training.rejector import Rejector, attach, base_graph, fit

TEMPERATURE = 1.4


def tiny_model(features=4):
    """Global average colour -> `features` numbers -> 8 logits, like the end of the real model."""
    rng = np.random.default_rng(0)
    arrays = {
        "lift": rng.normal(size=(3, features)),
        "w": rng.normal(size=(features, 8)),
        "b": rng.normal(size=8),
    }
    graph = helper.make_graph(
        [
            helper.make_node("GlobalAveragePool", ["input"], ["pooled"]),
            helper.make_node("Flatten", ["pooled"], ["flat"]),
            helper.make_node("MatMul", ["flat", "lift"], ["view"]),
            helper.make_node("Gemm", ["view", "w", "b"], ["logits"]),
        ],
        "tiny",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 8])],
        [numpy_helper.from_array(a.astype(np.float32), n) for n, a in arrays.items()],
    )
    opset = [helper.make_opsetid("", 18)]
    return helper.make_model(graph, opset_imports=opset, ir_version=10), arrays


def logits_of(model, x):
    return ort.InferenceSession(model.SerializeToString()).run(["logits"], {"input": x})[0]


@pytest.fixture
def net():
    torch.manual_seed(0)
    return Rejector(torch.tensor([0.1, -0.2, 0.3, 0.0]), torch.tensor([1.0, 2.0, 0.5, 1.5])).eval()


def test_attach_changes_only_the_unknown_score(net):
    base, arrays = tiny_model()
    x = np.random.default_rng(1).normal(size=(1, 3, 8, 8)).astype(np.float32)
    old, new = logits_of(base, x), logits_of(attach(base, net, TEMPERATURE), x)
    np.testing.assert_array_equal(old[:, 1:], new[:, 1:])
    view = torch.tensor(x.mean(axis=(2, 3)) @ arrays["lift"].astype(np.float32))
    with torch.no_grad():
        assert new[0, 0] == pytest.approx(net(view).item() * TEMPERATURE, abs=1e-4)


def test_base_graph_recovers_the_original_model(net):
    base, _ = tiny_model()
    once = attach(base, net, TEMPERATURE)
    x = np.ones((1, 3, 8, 8), np.float32)
    np.testing.assert_array_equal(logits_of(base_graph(once), x), logits_of(base, x))
    # Training again on a model that already has a detector must not stack a second one.
    twice = attach(base_graph(once), net, TEMPERATURE)
    assert len(twice.graph.node) == len(once.graph.node)


def test_fit_silences_what_is_not_a_note():
    rng = np.random.default_rng(0)
    labels = np.repeat([0, 3], 5000)
    features = rng.normal(size=(10000, 6)).astype(np.float32)
    features[labels == 3, 0] += 5
    logits = np.zeros((10000, 8), np.float32)
    logits[:, 3] = 4  # the base model says class 3 to everything
    net = fit(features, logits, labels, TEMPERATURE)
    with torch.no_grad():
        logits[:, 0] = net(torch.from_numpy(features)).numpy()[:, 0] * TEMPERATURE
    preds, announced = metrics.decide(metrics.softmax(logits, TEMPERATURE), 0.5)
    assert announced[labels == 0].mean() < 0.05
    assert (announced & (preds == 3))[labels == 3].mean() > 0.95


@pytest.mark.parametrize("kind", KINDS)
def test_degrade_changes_the_photo_but_repeats_with_the_same_seed(kind):
    photo = np.random.default_rng(0).integers(0, 255, (120, 200, 3), dtype=np.uint8)
    scene = np.zeros((90, 90, 3), np.uint8)
    out, again = (degrade(photo, kind, random.Random(3), scene) for _ in range(2))
    assert out.dtype == np.uint8 and out.ndim == 3
    np.testing.assert_array_equal(out, again)
    assert out.shape != photo.shape or (out != photo).any()
    assert degrade_mix(photo, random.Random(1), scene).dtype == np.uint8


def test_committed_negatives_are_not_in_the_stress_test():
    rows = stress.load_negatives()
    assert {r["split"] for r in rows} == {"train", "val"}
    assert not {r["image_id"] for r in rows} & {r["image_id"] for r in stress.load_manifest()}


def test_a_negative_in_the_stress_test_is_refused(tmp_path):
    write_csv(
        stress.manifest_path(tmp_path),
        stress.MANIFEST_COLUMNS,
        [{"image_id": "a", "open_images_split": "test", "group": "money"}],
    )
    write_csv(
        stress.negatives_path(tmp_path),
        stress.NEGATIVE_COLUMNS,
        [{"image_id": "a", "open_images_split": "test", "group": "money", "split": "train"}],
    )
    assert read_csv(stress.negatives_path(tmp_path), stress.NEGATIVE_COLUMNS)
    with pytest.raises(SystemExit, match="also in the stress test"):
        stress.load_negatives(tmp_path)
