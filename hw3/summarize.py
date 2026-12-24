"""Сводки качества, расхода токенов, задержки и парных разниц без вызовов API."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path
from statistics import median

from experiment import DATA, OUT, write_json
from labeling import LABELS, Example, load_dataset

PAIRS = (
    ("English", "ru_explain", "en_explain"),
    ("Ponytail-inspired", "en_explain", "en_pony"),
    ("Compact", "en_explain", "en_compact"),
    ("Model", "en_compact", "comparison_compact"),
    ("GEPA", "en_compact", "gepa_compact"),
    ("Batch 4", "en_compact", "en_batch4"),
    ("Batch 4 with JSON normalization", "en_compact", "en_batch4_unwrap"),
)
DEV_PAIRS = (
    ("English", "dev__ru_explain", "dev__en_explain"),
    ("Ponytail-inspired", "dev__en_explain", "dev__en_pony"),
    ("Compact", "dev__en_explain", "window__late"),
    ("Model", "window__late", "dev__comparison_compact"),
    ("Batch 4", "window__late", "dev__en_batch4"),
    ("Batch 4 with JSON normalization", "window__late", "dev__en_batch4_unwrap"),
    ("Time window", "window__late", "window__early"),
)
USAGE_FIELDS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


def load_review(path: Path, test: list[Example]) -> dict[str, str]:
    """Проверить идентификаторы, неизменность текстов и полноту ручных меток.

    Args:
        path (Path): Заполненный лист CSV.
        test (list[Example]): Зафиксированные тестовые тексты.

    Returns:
        dict[str, str]: Подтверждённые эталонные метки по ID.

    Raises:
        ValueError: Если лист неполный, содержит дубли или тексты изменены.
    """
    expected = {row.id: row.text for row in test}
    result: dict[str, str] = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            id_ = row.get("id", "")
            label = row.get("label", "").strip()
            if id_ not in expected or id_ in result or row.get("text") != expected[id_] or label not in LABELS:
                raise ValueError(f"Проверьте строку листа с ID {id_!r}.")
            result[id_] = label
    if result.keys() != expected.keys():
        raise ValueError("Лист должен содержать все 40 меток.")
    return result


def quality(reference: dict[str, str], predicted: dict[str, str | None]) -> tuple[int, float, float, int]:
    """Посчитать верные ответы, Accuracy, Macro-F1 и невалидные метки.

    Args:
        reference (dict[str, str]): Эталон по всем ожидаемым ID.
        predicted (dict[str, str | None]): Предсказания, в том числе пропуски.

    Returns:
        tuple[int, float, float, int]: Верные ответы, Accuracy, Macro-F1, невалидные.
    """
    pairs = [(truth, predicted.get(id_)) for id_, truth in reference.items()]
    correct = sum(truth == guess for truth, guess in pairs)
    f1 = []
    for label in LABELS:
        tp = sum(truth == label and guess == label for truth, guess in pairs)
        denom = sum((truth == label) + (guess == label) for truth, guess in pairs)
        f1.append(2 * tp / denom if denom else 0.0)
    return correct, correct / len(pairs), sum(f1) / len(f1), sum(guess not in LABELS for _, guess in pairs)


def quantile(values: list[float], probability: float) -> float | None:
    """Вычислить квантиль с линейной интерполяцией.

    Args:
        values (list[float]): Замеры в произвольном порядке.
        probability (float): Вероятность от 0 до 1.

    Returns:
        float | None: Квантиль либо None без наблюдений.
    """
    if not values:
        return None
    a = sorted(values)
    index = (len(a) - 1) * probability
    i = int(index)
    return a[i] + (a[min(i + 1, len(a) - 1)] - a[i]) * (index - i)


def telemetry(attempts: list[dict], replies: list[dict]) -> dict[str, object]:
    """Посчитать только известные счётчики и успешные задержки.

    Args:
        attempts (list[dict]): Начатые запросы, включая ошибки и повторы.
        replies (list[dict]): Полученные метаданные HTTP-ответов.

    Returns:
        dict[str, object]: Суммы, покрытие usage, числа ошибок и квантили.
    """
    uses = [row["usage"] for row in replies if row.get("usage") is not None]
    success = [float(row["seconds"]) for row in replies if row["status"] == 200]
    status = Counter(row["status"] for row in replies)
    return {"attempts": len(attempts), "http_ok": len(success), "usage_count": len(uses),
            "http_429": status[429], "http_5xx": sum(n for code, n in status.items() if code >= 500),
            "request_p50_s": median(success) if success else None, "request_p95_s": quantile(success, 0.95),
            **{k: sum(row.get(k, 0) for row in uses) if any(k in row for row in uses) else None for k in USAGE_FIELDS}}


def save_csv(path: Path, rows: list[dict]) -> None:
    """Сохранить таблицу, не создавая пустых результатов при отсутствии замеров.

    Args:
        path (Path): Имя CSV.
        rows (list[dict]): Однородные строки таблицы.
    """
    if rows:
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    """Свести серии и сравнить завершённые пары dev/test, не смешивая части.

    Внешняя ручная проверка заменяет эталон только для test.

    Raises:
        ValueError: Если лист проверки или серия не соответствует бенчмарку.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, help="Заполненный CSV независимой проверки.")
    args = parser.parse_args()
    splits = load_dataset(DATA)
    gold = {s: {row.id: row.label for row in rows} for s, rows in splits.items()}
    if args.review:
        gold["test"] = load_review(args.review, splits["test"])
    ledger = OUT / "requests.jsonl"
    log = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()] if ledger.exists() else []
    series = []
    predictions: dict[str, dict[str, str | None]] = {}
    for file in sorted(OUT.glob("*__*.json")):
        data = json.loads(file.read_text(encoding="utf-8"))
        name = data["name"]
        split = "dev" if name.startswith("window__") else name.split("__")[0]
        if split not in ("dev", "test"):
            continue
        pred = {row["id"]: row["predicted"] for row in data["predictions"]}
        if not pred.keys() <= gold[split].keys() or data["expected"] != len(gold[split]):
            raise ValueError(f"Серия с другим набором: {name}")
        correct, acc, f1, invalid = quality(gold[split], pred)
        rows = [r for r in log if r["stage"] == name and data["first_attempt"] <= r["attempt"] <= data["last_attempt"]]
        info = telemetry([r for r in rows if r["event"] == "attempt"], [r for r in rows if r["event"] == "reply"])
        coverage = data["complete"] and info["usage_count"] == info["attempts"]
        series.append({"series": name, "model": data["model"], "reference": "reviewed" if split == "test" and args.review else "authored",
                       "started_utc": data.get("started_utc"), "interval_s": data.get("interval_s"),
                       "complete": data["complete"], "expected": data["expected"], "observed": len(pred),
                       "correct": correct, "accuracy": acc, "macro_f1": f1, "invalid_or_missing": invalid,
                       "seconds": data["seconds"], "labels_per_s": (len(gold[split]) - invalid) / max(data["seconds"], 1e-6),
                       **info, **{k + "_per_item": info[k] / data["expected"] if coverage and isinstance(info[k], int) else None
                                  for k in USAGE_FIELDS[:2]}})
        if data["complete"]:
            predictions[name] = pred
    table = {row["series"]: row for row in series}
    comparisons: dict[str, list[dict]] = {"dev": [], "test": []}
    test_pairs = tuple((factor, "test__" + before, "test__" + after) for factor, before, after in PAIRS)
    for split, pairs in (("dev", DEV_PAIRS), ("test", test_pairs)):
        for factor, old, new in pairs:
            if old not in predictions or new not in predictions:
                continue
            a, b = table[old], table[new]
            if factor == "Time window" and (a["interval_s"] is None or a["interval_s"] != b["interval_s"]
                                            or a["model"] != b["model"]):
                continue
            diffs = [int(predictions[new].get(id_) == label) - int(predictions[old].get(id_) == label)
                     for id_, label in gold[split].items()]
            rng = random.Random(42)
            boot = [100 * sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(1000)]
            full_usage = all(row["usage_count"] == row["attempts"] for row in (a, b))
            comparisons[split].append({
                "factor": factor, "before": old.removeprefix("test__"), "after": new.removeprefix("test__"),
                "delta_correct": sum(diffs), "delta_accuracy_pp": 100 * sum(diffs) / len(diffs),
                "bootstrap_low_pp": quantile(boot, 0.025), "bootstrap_high_pp": quantile(boot, 0.975),
                "delta_macro_f1_pp": 100 * (b["macro_f1"] - a["macro_f1"]),
                "delta_seconds": b["seconds"] - a["seconds"],
                **{f"delta_{key}": b[key] - a[key] if full_usage and a[key] is not None and b[key] is not None else None
                   for key in USAGE_FIELDS[:2]},
            })
    OUT.mkdir(exist_ok=True)
    for filename, rows in (("summary.csv", series), ("dev-comparisons.csv", comparisons["dev"]),
                           ("comparisons.csv", comparisons["test"])):
        save_csv(OUT / filename, rows)
    tuning = [row for row in log if row["stage"] in ("gepa_eval", "gepa_reflection")]
    write_json(OUT / "tuning-usage.json", {
        stage: telemetry([r for r in tuning if r["event"] == "attempt" and r["stage"] == stage],
                         [r for r in tuning if r["event"] == "reply" and r["stage"] == stage])
        for stage in ("gepa_eval", "gepa_reflection")
    })
    print(f"Серий: {len(series)}; парных сравнений dev: {len(comparisons['dev'])}, "
          f"test: {len(comparisons['test'])}.")


if __name__ == "__main__":
    main()
