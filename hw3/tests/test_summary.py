"""Проверки повторного подсчёта результатов без доступа к шлюзу."""

import csv
import sys
from pathlib import Path

import pytest
from _pytest.monkeypatch import MonkeyPatch

import summarize
from labeling import LABELS, load_dataset
from summarize import load_review, quality, telemetry

LAB = Path(__file__).resolve().parents[1]


def test_invalid_counts_against_quality() -> None:
    """Считать пропущенные ответы ошибками, не исчезающими из знаменателя."""
    gold = {str(i): label for i, label in enumerate(LABELS)}
    n, acc, f1, invalid = quality(gold, {**gold, "0": None})
    assert (n, acc, f1, invalid) == (4, 0.8, 0.8, 1)


def test_telemetry_separates_missing_usage() -> None:
    """Сохранить реальные токены и не смешивать 429 с успешными задержками."""
    rows = [
        {"status": 429, "seconds": 10.0, "usage": None},
        {"status": 200, "seconds": 1.0, "usage": {"input_tokens": 30, "output_tokens": 2}},
    ]
    info = telemetry([{}, {}], rows)
    assert info["attempts"] == 2 and info["usage_count"] == 1 and info["http_429"] == 1
    assert info["request_p50_s"] == info["request_p95_s"] == 1.0
    assert info["output_tokens"] == 2 and info["cache_read_input_tokens"] is None


def test_blank_review_is_not_human_gold() -> None:
    """Не выдавать незаполненный бланк за проверенный человеком эталон."""
    rows = load_dataset(LAB / "data/benchmark.tsv")["test"]
    with pytest.raises(ValueError):
        load_review(LAB / "data/review_test.csv", rows)


def test_saved_comparisons_keep_dev_separate(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """Проверить отдельные dev/test-сводки и исключение незавершённых пар.

    Args:
        tmp_path (Path): Каталог для подставных артефактов и сводок.
        monkeypatch (MonkeyPatch): Подмена путей и аргументов офлайн-вызова.
    """
    monkeypatch.setattr(summarize, "OUT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["summarize.py"])
    parts = load_dataset(summarize.DATA)
    for scope in ("dev", "test"):
        examples = parts[scope]
        for variant in ("ru_explain", "en_explain", "en_pony"):
            name = f"{scope}__{variant}"
            complete = variant != "en_pony"
            records = [{"id": row.id, "predicted": row.label} for row in examples]
            if variant == "ru_explain":
                records[0]["predicted"] = None
            summarize.write_json(tmp_path / f"{name}.json", {
                "name": name, "model": "offline", "interval_s": 18, "expected": len(examples),
                "first_attempt": 1, "last_attempt": len(examples), "seconds": 1,
                "complete": complete, "predictions": records if complete else records[:1],
            })
    summarize.main()
    for filename, before, improvement in (("dev-comparisons.csv", "dev__ru_explain", 5),
                                           ("comparisons.csv", "ru_explain", 2.5)):
        with (tmp_path / filename).open(encoding="utf-8", newline="") as file:
            [row] = list(csv.DictReader(file))
        assert row["factor"] == "English"
        assert row["before"] == before
        assert float(row["delta_accuracy_pp"]) == improvement
        assert not row["delta_input_tokens"]
