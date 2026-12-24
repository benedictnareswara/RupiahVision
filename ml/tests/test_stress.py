"""The stress test on tiny made-up images and a one-layer ONNX model, without network."""

import http.client
import json

import cv2
import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from rupiahvision import stress
from rupiahvision.data.inventory import write_csv
from rupiahvision.labels import load_schema
from rupiahvision.reporting import readme_tables

OUTPUTS = load_schema().outputs
RED, GREEN, BLUE = (0, 0, 255), (0, 255, 0), (255, 0, 0)  # BGR


def solid(color, size=(40, 60)) -> np.ndarray:
    return np.full((*size, 3), color, dtype=np.uint8)


def write_model(model_dir):
    """Red -> 1000 (confident), green -> 2000 (about 0.7), anything else -> unknown."""
    weights = np.zeros((3, 8), np.float32)
    weights[0, 1], weights[1, 2], weights[2, 0] = 20, 2.8, 20
    graph = helper.make_graph(
        [
            helper.make_node("GlobalAveragePool", ["input"], ["pooled"]),
            helper.make_node("Flatten", ["pooled"], ["flat"]),
            helper.make_node("MatMul", ["flat", "weights"], ["logits"]),
        ],
        "colour",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 8])],
        [numpy_helper.from_array(weights, "weights")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
    model_dir.mkdir(parents=True)
    onnx.save(model, str(model_dir / "model.onnx"))
    metadata = {
        "run": "tiny",
        "outputs": list(OUTPUTS),
        "input": {"name": "input", "size": 8, "mean": [0, 0, 0], "std": [1, 1, 1]},
        "temperature": 1.0,
        "threshold": 0.5,
    }
    (model_dir / "model.json").write_text(json.dumps(metadata))


def write_manifest(data_dir, rows):
    rows = [dict(zip(stress.MANIFEST_COLUMNS, row, strict=True)) for row in rows]
    write_csv(stress.manifest_path(data_dir), stress.MANIFEST_COLUMNS, rows)


ROWS = [
    ("a", "validation", "everyday"),
    ("b", "validation", "everyday"),
    ("c", "train", "money"),
]
COLORS = {"a": RED, "b": BLUE, "c": GREEN}


@pytest.fixture
def repo(tmp_path):
    """tmp_path laid out like the repo, with a manifest and a model but no images."""
    write_manifest(tmp_path / "data", ROWS)
    write_model(tmp_path / "web" / "public" / "model")
    return tmp_path


def fake_get(requested):
    def get(url):
        requested.append(url)
        image = solid(COLORS[url.rsplit("/", 1)[1][0]], size=(400, 1280))
        return cv2.imencode(".jpg", image)[1].tobytes()

    return get


def run(repo):
    return stress.run(repo / "data", repo / "web" / "public" / "model", repo / "results" / "stress")


def test_fetch_scales_and_resumes(repo):
    requested = []
    assert stress.fetch(repo / "data", fake_get(requested)) == []
    assert "https://s3.amazonaws.com/open-images-dataset/train/c.jpg" in requested
    assert cv2.imread(str(stress.image_path("a", repo / "data"))).shape == (200, 640, 3)

    stress.image_path("b", repo / "data").unlink()
    requested.clear()
    assert stress.fetch(repo / "data", fake_get(requested)) == []
    assert [url[-5:] for url in requested] == ["b.jpg"]


@pytest.mark.parametrize("body", [b"", b"<html>not found</html>"])
def test_fetch_reports_failures_and_writes_nothing(repo, body):
    assert len(stress.fetch(repo / "data", lambda url: body)) == 3
    assert list((repo / "data" / "public" / "open_images").iterdir()) == []


def test_fetch_reports_network_errors(repo):
    def offline(url):
        raise OSError("offline")

    assert all("offline" in failure for failure in stress.fetch(repo / "data", offline))


def test_fetch_retries_a_cut_off_transfer(repo):
    requested = []
    working = fake_get(requested)

    def flaky(url):
        if url not in requested:
            requested.append(url)
            raise http.client.IncompleteRead(b"")
        return working(url)

    assert stress.fetch(repo / "data", flaky) == []


def test_run_counts_announcements(repo):
    stress.fetch(repo / "data", fake_get([]))
    result = run(repo)
    assert json.loads((repo / "results" / "stress" / "tiny.json").read_text()) == result
    everyday, money = result["groups"]
    assert (everyday["group"], everyday["n"]) == ("everyday", 2)
    assert everyday["deployed"]["announced"] == 1
    assert everyday["deployed"]["said"]["1000"] == 1
    low, high = everyday["deployed"]["ci95"]
    assert low < 0.5 < high
    # Green is announced at 0.5 but its probability (about 0.7) is below every other threshold.
    assert money["deployed"]["said"]["2000"] == 1
    assert [t["announced"] for t in money["other_thresholds"]] == [0, 0, 0, 0]

    table = readme_tables.stress_table(repo)
    assert "| everyday photos | 2 | 50.0% (" in table
    assert "one frame per photo" in table


def test_run_refuses_missing_images(repo):
    stress.fetch(repo / "data", fake_get([]))
    stress.image_path("b", repo / "data").unlink()
    with pytest.raises(SystemExit, match="1 of 3 images are missing"):
        run(repo)
    assert not (repo / "results").exists()


def test_run_refuses_unreadable_images(repo):
    stress.fetch(repo / "data", fake_get([]))
    stress.image_path("b", repo / "data").write_bytes(b"broken")
    with pytest.raises(SystemExit, match="cannot read"):
        run(repo)


def test_preprocess_uses_the_centre_square_in_rgb():
    image = solid(BLUE, size=(40, 120))
    image[:, 40:80] = RED
    spec = {"size": 8, "mean": [0.5, 0, 0], "std": [0.5, 1, 1]}
    x = stress.preprocess(image, spec)
    assert x.shape == (1, 3, 8, 8) and x.dtype == np.float32
    np.testing.assert_allclose(x[0].mean(axis=(1, 2)), [1, 0, 0])


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([ROWS[0], ROWS[0]], "twice"),
        ([("a", "validation", "cats")], "bad group"),
        ([("a", "val", "money")], "bad group or split"),
        ([], "no images"),
    ],
)
def test_manifest_is_validated(tmp_path, rows, message):
    write_manifest(tmp_path, rows)
    with pytest.raises(SystemExit, match=message):
        stress.load_manifest(tmp_path)


def test_committed_manifest_has_every_group():
    assert {r["group"] for r in stress.load_manifest()} == set(stress.GROUPS)
