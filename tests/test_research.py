"""Tests for the research loop's bookkeeping: logs and rankings."""

import pytest

from features.loader import CODE_VERSION
from research import loop
from research.proposer import build_experiment_context


def experiment(exp_id, score, feature_code, **extra):
    """A finished experiment, as loop.py stores it."""
    return {
        "id": exp_id, "description": f"test {exp_id}", "feature_code": feature_code, "timestamp": "2026-01-01",
        "duration_s": 1, "tickers": ["AAA"], "start": "2025-01-01", "end": "2025-12-31", "config_delta": {},
        "stage1_args": {}, "stage2_args": {}, "score": score, "status": "PASS", "skeptic_flags": [],
        "summary": {"score": score, "s2_r2": score, "top_features": []}, **extra,
    }


@pytest.fixture
def index():
    """An old result with a high score, one from before versions were recorded, and two honest new ones."""
    unrecorded = experiment("EXP-002", 0.07, None)
    del unrecorded["feature_code"]
    records = [experiment("EXP-001", 0.08, "old"), unrecorded,
               experiment("EXP-003", -0.004, CODE_VERSION), experiment("EXP-004", 0.0001, CODE_VERSION)]
    return {r["id"]: r for r in records}


def order_and_marks(text):
    """[(id, is it marked as old)] in the order the table lists them."""
    rows = [line for line in text.splitlines() if line.strip().startswith("EXP-") and "test EXP-" in line]
    return [(row.split()[0], "†" in row) for row in rows[:4]]


EXPECTED = [("EXP-004", False), ("EXP-003", False), ("EXP-001", True), ("EXP-002", True)]


class TestOldResultsAreKeptApart:
    """Scores from features that saw the future must not sit above honest ones."""

    def test_in_the_review_table(self, index, capsys):
        loop.print_review({"EXP-003"}, index)
        text = capsys.readouterr().out
        assert order_and_marks(text) == EXPECTED
        assert "not comparable" in text

    def test_in_the_context_for_new_proposals(self, index):
        text = build_experiment_context(index)
        assert order_and_marks(text) == EXPECTED
        assert "not comparable" in text

    def test_no_marks_when_all_results_are_current(self, index, capsys):
        current = {k: v for k, v in index.items() if v.get("feature_code") == CODE_VERSION}
        loop.print_review(set(), current)
        assert "†" not in capsys.readouterr().out + build_experiment_context(current)

    @pytest.mark.parametrize("baseline, warned", [("EXP-001", True), ("EXP-002", True), ("EXP-003", False)])
    def test_in_the_baseline_comparison(self, index, baseline, warned, tmp_path, monkeypatch):
        monkeypatch.setattr(loop, "EXPERIMENTS_DIR", tmp_path)
        loop.write_experiment_log(experiment("EXP-005", 0.001, CODE_VERSION, baseline_experiment=baseline), index)
        text = (tmp_path / "EXP-005.md").read_text()
        assert f"**Feature code:** {CODE_VERSION}" in text
        assert f"(vs {baseline}: test {baseline})" in text and "| Composite score | 0.001000 |" in text
        assert ("Rerun the baseline" in text) == warned
