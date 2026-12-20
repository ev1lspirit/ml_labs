"""Описательные статистики датасета асессорских оценок."""

from __future__ import annotations

import numpy as np
import pandas as pd


def gini(values: np.ndarray) -> float:
    """Считает коэффициент Джини неотрицательных величин.

    Args:
        values: Неотрицательные значения (например, число меток на асессора).

    Returns:
        Коэффициент Джини от 0 (все равны) до почти 1 (всё у одного).
    """
    x = np.sort(np.asarray(values, dtype=float))
    n = len(x)
    return float(2 * np.sum(np.arange(1, n + 1) * x) / (n * x.sum()) - (n + 1) / n)


def fleiss_kappa(counts: np.ndarray) -> float:
    """Считает каппу Флейса по матрице голосов с одинаковым перекрытием.

    Args:
        counts: Матрица (n_tasks, K): сколько асессоров выбрали каждый класс;
            суммы по строкам должны быть одинаковы и не меньше 2.

    Returns:
        Каппа Флейса.

    Raises:
        ValueError: Если перекрытие в строках разное или меньше 2.
    """
    m = counts.sum(axis=1)
    if not np.all(m == m[0]) or m[0] < 2:
        raise ValueError("Нужно одинаковое перекрытие не меньше 2 во всех строках")
    m0 = m[0]
    p_i = ((counts**2).sum(axis=1) - m0) / (m0 * (m0 - 1))
    p_j = counts.sum(axis=0) / counts.sum()
    p_e = float((p_j**2).sum())
    return float((p_i.mean() - p_e) / (1 - p_e))


def dataset_stats(
    df: pd.DataFrame, gt: pd.Series, min_gold: int = 20, min_gold_corr: int = 5
) -> dict[str, float]:
    """Считает набор статистик бинарного датасета асессорских оценок.

    Args:
        df: Метки с колонками `worker`, `task`, `label` (0/1).
        gt: Эталон для части заданий: Series с индексом `task`.
        min_gold: Сколько эталонных меток нужно асессору, чтобы считаться «активным»
            в статистиках распределения точности.
        min_gold_corr: Порог эталонных меток для корреляции «активность — точность».

    Returns:
        Упорядоченный словарь «название статистики → значение».
    """
    overlap = df.groupby("task").size()
    activity = df.groupby("worker").size()
    top10 = activity.sort_values(ascending=False).head(max(1, len(activity) // 10))

    g = df[df["task"].isin(gt.index)].assign(truth=lambda x: x["task"].map(gt))
    g["ok"] = g["label"] == g["truth"]
    per_worker = g.groupby("worker").agg(n=("ok", "size"), acc=("ok", "mean"))
    active = per_worker[per_worker["n"] >= min_gold]
    corr_base = per_worker[per_worker["n"] >= min_gold_corr].join(activity.rename("total"))
    spearman = corr_base["total"].rank().corr(corr_base["acc"].rank())

    modal = int(overlap.mode().iloc[0])
    full_tasks = overlap[overlap == modal].index
    votes = (
        df[df["task"].isin(full_tasks)]
        .groupby(["task", "label"]).size().unstack(fill_value=0).to_numpy()
    )
    multi = df[df["task"].isin(overlap[overlap >= 3].index)]
    unanimous = multi.groupby("task")["label"].nunique().eq(1).mean()

    return {
        "Заданий": len(overlap),
        "Асессоров": len(activity),
        "Меток": len(df),
        "Заданий с эталоном": len(g["task"].unique()),
        "Перекрытие: среднее": overlap.mean(),
        f"Доля заданий с перекрытием {modal}": (overlap == modal).mean(),
        "Меток на асессора: медиана": activity.median(),
        "Меток на асессора: среднее": activity.mean(),
        "Меток на асессора: p90": activity.quantile(0.9),
        "Меток на асессора: p99": activity.quantile(0.99),
        "Меток на асессора: максимум": activity.max(),
        "Джини активности": gini(activity.to_numpy()),
        "Доля меток от топ-10% асессоров": top10.sum() / len(df),
        "Доля ответов «1» в метках": df["label"].mean(),
        "Доля класса «1» в эталоне": gt.mean(),
        "Точность одной метки": g["ok"].mean(),
        "P(ответ 1 | истина 0)": (g.loc[g["truth"] == 0, "label"] == 1).mean(),
        "P(ответ 0 | истина 1)": (g.loc[g["truth"] == 1, "label"] == 0).mean(),
        f"Активных асессоров (≥{min_gold} эталонных меток)": len(active),
        "Точность активного асессора: p10": active["acc"].quantile(0.1),
        "Точность активного асессора: медиана": active["acc"].median(),
        "Точность активного асессора: p90": active["acc"].quantile(0.9),
        "Spearman: активность ~ точность": spearman,
        "Доля единогласных заданий (перекрытие ≥ 3)": unanimous,
        f"Каппа Флейса (перекрытие {modal})": fleiss_kappa(votes),
    }
