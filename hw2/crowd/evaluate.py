"""Метрики качества агрегации и бутстреп-интервалы."""

from __future__ import annotations

import numpy as np
import pandas as pd


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Считает метрики бинарной классификации.

    Args:
        y_true: Истинные классы 0/1.
        y_pred: Предсказанные классы 0/1.

    Returns:
        Словарь с accuracy, balanced accuracy и F1 для класса 1.
    """
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    tpr = tp / max(np.sum(y_true == 1), 1)
    tnr = np.sum((y_pred == 0) & (y_true == 0)) / max(np.sum(y_true == 0), 1)
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "balanced_accuracy": float((tpr + tnr) / 2),
        "f1_pos": float(2 * tp / max(2 * tp + fp + fn, 1)),
    }


def expected_calibration_error(p_pos: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Считает ожидаемую ошибку калибровки (ECE) уверенности в выбранном классе.

    Args:
        p_pos: Оценка вероятности класса 1.
        y_true: Истинные классы 0/1.
        n_bins: Число равных по ширине корзин уверенности на [0,5; 1].

    Returns:
        ECE: средневзвешенный модуль разницы «уверенность − доля верных» по корзинам.
    """
    pred = (p_pos >= 0.5).astype(int)
    conf = np.where(pred == 1, p_pos, 1 - p_pos)
    correct = pred == y_true
    bins = np.minimum(((conf - 0.5) * 2 * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(ece)


def bootstrap_table(
    y_true: np.ndarray,
    preds: dict[str, np.ndarray],
    baseline: str,
    rng: np.random.Generator,
    n_boot: int = 1_000,
) -> pd.DataFrame:
    """Считает accuracy методов с 95% бутстреп-интервалами и парной разницей с базой.

    Ресэмплируются задания; разница с базовым методом считается на одной и той же
    бутстреп-выборке, поэтому её интервал уже, чем у разницы независимых оценок.

    Args:
        y_true: Истинные классы.
        preds: Предсказания методов: название → классы.
        baseline: Название базового метода для парных разниц.
        rng: Генератор случайных чисел.
        n_boot: Число бутстреп-выборок.

    Returns:
        Таблица с колонками accuracy, ci_low, ci_high, diff_vs_base (п. п.),
        diff_ci_low, diff_ci_high.
    """
    n = len(y_true)
    correct = {name: (p == y_true).astype(float) for name, p in preds.items()}
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = {name: c[idx].mean(axis=1) for name, c in correct.items()}
    rows = []
    for name, c in correct.items():
        diff = (boot[name] - boot[baseline]) * 100
        rows.append(
            {
                "method": name,
                "accuracy": c.mean(),
                "ci_low": np.quantile(boot[name], 0.025),
                "ci_high": np.quantile(boot[name], 0.975),
                "diff_vs_base_pp": (c.mean() - correct[baseline].mean()) * 100,
                "diff_ci_low_pp": np.quantile(diff, 0.025),
                "diff_ci_high_pp": np.quantile(diff, 0.975),
            }
        )
    return pd.DataFrame(rows).set_index("method")
