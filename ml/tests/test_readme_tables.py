import json
import shutil

import pytest

from rupiahvision import REPO_ROOT
from rupiahvision.reporting import readme_tables
from rupiahvision.reporting.readme_tables import main, markdown_table, render

BLOCK = "<!-- BEGIN GENERATED: {0} -->\n{1}<!-- END GENERATED: {0} -->"


def test_markdown_table():
    assert markdown_table(["a", "b"], [(1, 2)]) == "| a | b |\n|---|---|\n| 1 | 2 |\n"


def test_render_replaces_only_block_bodies():
    readme = "intro\n" + BLOCK.format("t", "old\n") + "\noutro\n"
    assert render(readme, {"t": "new\n"}) == "intro\n" + BLOCK.format("t", "new\n") + "\noutro\n"


def test_render_is_idempotent():
    readme = BLOCK.format("t", "x\n")
    once = render(readme, {"t": "y\n"})
    assert render(once, {"t": "y\n"}) == once


@pytest.mark.parametrize(
    ("readme", "tables", "message"),
    [
        (BLOCK.format("t", ""), {}, "no generator"),
        ("no blocks here", {"t": ""}, "missing"),
        (BLOCK.format("t", "") + BLOCK.format("t", ""), {"t": ""}, "duplicate"),
    ],
)
def test_render_rejects_mismatched_blocks(readme, tables, message):
    with pytest.raises(ValueError, match=message):
        render(readme, tables)


@pytest.fixture
def repo_copy(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    shutil.copy(REPO_ROOT / "data" / "labels.json", tmp_path / "data" / "labels.json")
    monkeypatch.setattr(readme_tables, "TABLES", {"classes": readme_tables.classes_table})
    return tmp_path


def test_check_fails_on_stale_readme_then_passes_after_write(repo_copy):
    (repo_copy / "README.md").write_text(BLOCK.format("classes", "stale\n"))
    assert main(["--check", "--repo-root", str(repo_copy)]) == 1
    assert main(["--repo-root", str(repo_copy)]) == 0
    assert main(["--check", "--repo-root", str(repo_copy)]) == 0
    assert "Seratus ribu rupiah" in (repo_copy / "README.md").read_text()


def test_stress_table_without_results_says_not_measured(tmp_path):
    assert "Not measured yet" in readme_tables.stress_table(tmp_path)


def test_stress_table_rows(tmp_path):
    def at(threshold, announced, said):
        rate = announced / 4
        return dict(threshold=threshold, announced=announced, rate=rate, ci95=[0, 1], said=said)

    group = {
        "group": "ticket",
        "n": 4,
        "deployed": at(0.49, 3, {"1000": 1, "50000": 2}),
        "other_thresholds": [at(0.9, 1, {"1000": 0, "50000": 1})],
    }
    quiet = {**group, "group": "money", "deployed": at(0.49, 0, {"1000": 0, "50000": 0})}
    model_dir, stress_dir = tmp_path / "web" / "public" / "model", tmp_path / "results" / "stress"
    model_dir.mkdir(parents=True)
    stress_dir.mkdir(parents=True)
    (model_dir / "model.json").write_text(json.dumps({"run": "m"}))
    result = {"run": "m", "threshold": 0.49, "groups": [group, quiet]}
    (stress_dir / "m.json").write_text(json.dumps(result))
    table = readme_tables.stress_table(tmp_path)
    assert "| Said at 0.49 (95% CI) | At 0.90 | Most often said |" in table
    assert "| tagged ticket | 4 | 75.0% (0.0%–100.0%) | 25.0% | Rp50.000 (2/3) |" in table
    assert "| 0.0% (0.0%–100.0%) | 25.0% | - |" in table


def test_committed_readme_is_up_to_date():
    assert main(["--check"]) == 0
