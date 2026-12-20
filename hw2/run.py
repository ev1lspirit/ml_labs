"""Запуск экспериментов: статистики, агрегация MV / WMV / Dawid–Skene, оценка качества.

Запуск: `PYTHONPATH=. .venv/bin/python run.py`. Результаты пишутся в каталог `results/`.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from crowd.aggregation import (
    AggregationResult,
    dawid_skene,
    majority_vote,
    skills_from_agreement,
    skills_from_gold,
    weighted_majority_vote,
)
from crowd.data import Annotations, load_relevance2, to_annotations
from crowd.evaluate import bootstrap_table, classification_metrics, expected_calibration_error
from crowd.generate import SyntheticConfig, generate
from crowd.stats import dataset_stats

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
SEED = 42

METHODS = ("MV", "WMV (согласие)", "WMV (контроль)", "Dawid–Skene")
COLORS = dict(zip(METHODS, ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")))
MARKERS = dict(zip(METHODS, ("o", "s", "^", "D")))
DATA_COLORS = {"Реальные (Toloka Relevance-2)": "#2a78d6", "Синтетика": "#eb6834"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"


def run_methods(
    ann: Annotations, gold: dict[int, int], rng: np.random.Generator
) -> dict[str, AggregationResult]:
    """Запускает все методы агрегации на одной разметке.

    Args:
        ann: Разметка.
        gold: Контрольные задания для WMV (контроль): индекс задания → ответ.
        rng: Генератор для разбиения ничьих.

    Returns:
        Словарь «название метода → результат».
    """
    return {
        "MV": majority_vote(ann, rng),
        "WMV (согласие)": weighted_majority_vote(ann, skills_from_agreement(ann), rng),
        "WMV (контроль)": weighted_majority_vote(ann, skills_from_gold(ann, gold), rng),
        "Dawid–Skene": dawid_skene(ann, rng),
    }


def evaluate_dataset(
    name: str, df: pd.DataFrame, gt: pd.Series, gold_tasks: pd.Index, rng: np.random.Generator
) -> dict:
    """Агрегирует метки всеми методами и считает качество на заданиях вне контроля.

    Args:
        name: Название датасета для таблиц.
        df: Метки (`worker`, `task`, `label`).
        gt: Эталон (Series с индексом `task`).
        gold_tasks: Задания, ответы на которые доступны WMV (контроль) как контрольные;
            из оценки качества они исключаются для всех методов.
        rng: Генератор случайных чисел.

    Returns:
        Словарь с таблицами качества, разбивкой по перекрытию, калибровкой,
        результатами методов и служебными индексами.
    """
    ann, task_index, worker_index = to_annotations(df, n_classes=2)
    pos = pd.Series(np.arange(len(task_index)), index=task_index)
    gold = dict(zip(pos[gold_tasks].to_numpy(), gt[gold_tasks].to_numpy()))
    results = run_methods(ann, gold, rng)

    eval_tasks = gt.index.difference(gold_tasks).intersection(task_index)
    idx = pos[eval_tasks].to_numpy()
    y = gt[eval_tasks].to_numpy()
    overlap = np.bincount(ann.task, minlength=ann.n_tasks)[idx]

    rows = []
    for m, r in results.items():
        rows.append(
            {
                "method": m,
                **classification_metrics(y, r.labels[idx]),
                "ece": expected_calibration_error(r.proba[idx, 1], y),
                "share_pred_pos": r.labels[idx].mean(),
            }
        )
    metrics = pd.DataFrame(rows).set_index("method")
    boot = bootstrap_table(y, {m: r.labels[idx] for m, r in results.items()}, "MV", rng)
    by_overlap = pd.DataFrame(
        {m: pd.Series(r.labels[idx] == y).groupby(overlap).mean() for m, r in results.items()}
    )
    by_overlap.insert(0, "заданий", pd.Series(overlap).value_counts().sort_index())
    by_overlap.index.name = "перекрытие"
    print(f"\n=== {name}: оценка на {len(idx)} заданиях, контрольных {len(gold)} ===")
    print(boot.round(4).to_string())
    print(metrics.round(4).to_string())
    print(by_overlap.round(4).to_string())
    return {
        "metrics": metrics,
        "bootstrap": boot,
        "by_overlap": by_overlap,
        "results": results,
        "ann": ann,
        "worker_index": worker_index,
        "n_eval": len(idx),
        "n_gold": len(gold),
        "ds_priors": results["Dawid–Skene"].extra["priors"].tolist(),
        "ds_iter": results["Dawid–Skene"].extra["n_iter"],
    }


def rank_auc(score: np.ndarray, positive: np.ndarray) -> float:
    """Считает ROC AUC через ранги (вероятность, что позитив получит больший score).

    Args:
        score: Оценка, чем больше — тем вероятнее позитив.
        positive: Булев признак позитивного объекта.

    Returns:
        ROC AUC.
    """
    ranks = pd.Series(score).rank().to_numpy()
    n_pos, n_neg = positive.sum(), (~positive).sum()
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def worker_diagnostics(ev: dict, workers: pd.DataFrame, min_labels: int = 20) -> dict[str, float]:
    """Сравнивает оценки качества асессоров с истинными параметрами генератора.

    Args:
        ev: Результат `evaluate_dataset` на синтетике.
        workers: Истинные параметры асессоров из генератора.
        min_labels: Минимум меток у асессора, чтобы попасть в диагностику.

    Returns:
        Корреляции оценок с истинными параметрами и AUC распознавания
        недобросовестных асессоров (спамеры, «всегда да», неверно понявшие).
    """
    ann: Annotations = ev["ann"]
    truth = workers.set_index("worker").loc[ev["worker_index"]]
    n_labels = np.bincount(ann.worker, minlength=ann.n_workers)
    keep = n_labels >= min_labels
    conf = ev["results"]["Dawid–Skene"].extra["confusion"]
    sens_hat, spec_hat = conf[:, 1, 1], conf[:, 0, 0]
    w_agree = ev["results"]["WMV (согласие)"].extra["weights"]
    w_gold = ev["results"]["WMV (контроль)"].extra["weights"]
    bad = ~truth["type"].isin(["эксперт", "обычный"]).to_numpy()
    # Спам-оценка Raykar & Yu: |sens + spec - 1| = 0 у асессора, чей ответ не зависит от истины.
    informativeness = np.abs(sens_hat + spec_hat - 1)
    corr = lambda a, b: float(np.corrcoef(a[keep], b[keep])[0, 1])
    return {
        "асессоров в диагностике": int(keep.sum()),
        "из них недобросовестных": int(bad[keep].sum()),
        "corr(DS чувствительность, истинная)": corr(sens_hat, truth["sensitivity"].to_numpy()),
        "corr(DS специфичность, истинная)": corr(spec_hat, truth["specificity"].to_numpy()),
        "AUC недобросовестных: DS |sens+spec−1|": rank_auc(-informativeness[keep], bad[keep]),
        "AUC недобросовестных: вес WMV (согласие)": rank_auc(-w_agree[keep], bad[keep]),
        "AUC недобросовестных: вес WMV (контроль)": rank_auc(-w_gold[keep], bad[keep]),
    }


def accuracy_on_all(df: pd.DataFrame, gt: pd.Series, gold_share: float, seed: int) -> dict[str, float]:
    """Считает accuracy всех методов для одного синтетического прогона.

    Args:
        df: Метки.
        gt: Эталон для всех заданий.
        gold_share: Доля заданий, используемых как контрольные.
        seed: Зерно для выбора контроля и разбиения ничьих.

    Returns:
        Словарь «метод → accuracy» на заданиях вне контроля.
    """
    rng = np.random.default_rng(seed)
    ann, task_index, _ = to_annotations(df, n_classes=2)
    pos = pd.Series(np.arange(len(task_index)), index=task_index)
    gold_tasks = gt.index.intersection(task_index).to_series().sample(frac=gold_share, random_state=seed).index
    gold = dict(zip(pos[gold_tasks].to_numpy(), gt[gold_tasks].to_numpy()))
    results = run_methods(ann, gold, rng)
    eval_tasks = task_index.difference(gold_tasks)
    idx, y = pos[eval_tasks].to_numpy(), gt[eval_tasks].to_numpy()
    return {m: float((r.labels[idx] == y).mean()) for m, r in results.items()}


def sensitivity_experiments(seeds: tuple[int, ...] = (1, 2, 3)) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Проверяет устойчивость методов к перекрытию и доле недобросовестных асессоров.

    Args:
        seeds: Зёрна генерации; результаты усредняются.

    Returns:
        Две таблицы средней accuracy: по перекрытию и по доле недобросовестных.
    """
    base = SyntheticConfig(n_tasks=10_000, n_workers=1_000)
    overlap_rows = []
    for seed in seeds:
        df, gt, _ = generate(replace(base, overlap_probs={9: 1.0}), seed)
        shuffled = df.sample(frac=1.0, random_state=seed)
        for k in (1, 2, 3, 4, 5, 7, 9):
            sub = shuffled.groupby("task").head(k)
            overlap_rows.append({"перекрытие": k, "seed": seed, **accuracy_on_all(sub, gt, 0.05, seed)})
    # Активность выравнивается между типами, иначе замена обычных асессоров малоактивными
    # спамерами перекладывает метки на экспертов и качество парадоксально растёт.
    bad_rows = []
    for seed in seeds:
        for bad in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
            cfg = base.with_bad_share(bad)
            cfg = replace(
                cfg,
                skill_activity_link=0.0,
                worker_types=tuple(replace(t, activity=1.0) for t in cfg.worker_types),
            )
            df, gt, workers = generate(cfg, seed)
            bad_workers = workers.loc[~workers["type"].isin(["эксперт", "обычный"]), "worker"]
            label_share = df["worker"].isin(bad_workers).mean()
            bad_rows.append(
                {"доля недобросовестных": bad, "доля их меток": label_share, "seed": seed,
                 **accuracy_on_all(df, gt, 0.05, seed)}
            )
    by_overlap = pd.DataFrame(overlap_rows).groupby("перекрытие")[list(METHODS)].mean()
    by_bad = pd.DataFrame(bad_rows).groupby("доля недобросовестных")[["доля их меток", *METHODS]].mean()
    print("\n=== Чувствительность к перекрытию ===\n", by_overlap.round(4).to_string())
    print("\n=== Чувствительность к доле недобросовестных ===\n", by_bad.round(4).to_string())
    return by_overlap, by_bad


def _style(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    """Оформляет оси: приглушённая сетка и подписи, без лишних рамок."""
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)


def plot_realism(real: tuple[pd.DataFrame, pd.Series], synth: tuple[pd.DataFrame, pd.Series], path: Path) -> None:
    """Рисует сравнение распределений реального и синтетического датасетов.

    Args:
        real: Метки и эталон реального датасета.
        synth: Метки и эталон синтетики (эталон — подвыборка той же доли заданий).
        path: Куда сохранить PNG.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), facecolor="#fcfcfb")
    for (name, color), (df, gt) in zip(DATA_COLORS.items(), (real, synth)):
        act = np.sort(df.groupby("worker").size().to_numpy())
        ccdf = 1 - np.arange(len(act)) / len(act)
        axes[0].loglog(act, ccdf, color=color, linewidth=2, label=name)

        g = df[df["task"].isin(gt.index)]
        acc = (g["label"] == g["task"].map(gt)).groupby(g["worker"]).agg(["size", "mean"])
        acc = acc.loc[acc["size"] >= 20, "mean"]
        axes[1].hist(acc, bins=np.linspace(0.3, 1.0, 29), density=True, histtype="step",
                     color=color, linewidth=2, label=f"{name}, n={len(acc)}")

        ov = df.groupby("task").size().value_counts(normalize=True).sort_index()
        shift = -0.2 if color == "#2a78d6" else 0.2
        axes[2].bar(ov.index + shift, ov.values, width=0.38, color=color, label=name)
    _style(axes[0], "Активность асессоров (CCDF, лог-лог)", "меток у асессора", "доля асессоров с ≥ x")
    _style(axes[1], "Точность асессоров с ≥ 20 эталонными метками", "точность", "плотность")
    _style(axes[2], "Перекрытие заданий", "меток на задание", "доля заданий")
    axes[2].set_yscale("log")
    for ax in axes:
        ax.set_facecolor("#fcfcfb")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_sensitivity(by_overlap: pd.DataFrame, by_bad: pd.DataFrame, path: Path) -> None:
    """Рисует accuracy методов в зависимости от перекрытия и доли недобросовестных.

    Args:
        by_overlap: Средняя accuracy по перекрытию.
        by_bad: Средняя accuracy по доле недобросовестных.
        path: Куда сохранить PNG.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), facecolor="#fcfcfb")
    panels = (
        (by_overlap, "Accuracy vs перекрытие", "меток на задание"),
        (by_bad.set_index("доля их меток"), "Accuracy vs доля меток от недобросовестных",
         "доля меток от спамеров, «всегда да» и неверно понявших"),
    )
    for ax, (table, title, xlabel) in zip(axes, panels):
        for m in METHODS:
            ax.plot(table.index, table[m], color=COLORS[m], marker=MARKERS[m], markersize=6,
                    linewidth=2, label=m)
        _style(ax, title, xlabel, "accuracy")
        ax.set_facecolor("#fcfcfb")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower left")
    last_x = by_overlap.index[-1]
    for m in ("MV", "Dawid–Skene"):
        axes[0].annotate(f"{by_overlap.loc[last_x, m]:.3f}", (last_x, by_overlap.loc[last_x, m]),
                         xytext=(6, 0), textcoords="offset points", fontsize=8, color=INK, va="center")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Запускает все эксперименты и сохраняет таблицы и графики в `results/`."""
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)

    real_df, real_gt = load_relevance2(ROOT / "data")
    syn_df, syn_gt, syn_workers = generate(SyntheticConfig(), SEED)
    syn_df.to_csv(RESULTS / "synthetic_labels.csv", index=False)
    syn_gt.rename("true_label").to_csv(RESULTS / "synthetic_gt.csv")
    syn_workers.to_csv(RESULTS / "synthetic_workers.csv", index=False)

    # Для честного сравнения статистик эталон синтетики урезается до той же доли заданий.
    gt_share = len(real_gt) / real_df["task"].nunique()
    syn_gt_part = syn_gt.sample(frac=gt_share, random_state=SEED)
    stats = pd.DataFrame(
        {
            "Реальные (Toloka Relevance-2)": dataset_stats(real_df, real_gt),
            "Синтетика": dataset_stats(syn_df, syn_gt_part),
        }
    )
    stats.to_csv(RESULTS / "stats_comparison.csv")
    print(stats.round(3).to_string())
    plot_realism((real_df, real_gt), (syn_df, syn_gt_part), RESULTS / "realism.png")

    syn_gold = syn_gt.sample(frac=0.05, random_state=SEED).index
    real_gold = real_gt.sample(frac=0.2, random_state=SEED).index
    syn_ev = evaluate_dataset("Синтетика", syn_df, syn_gt, syn_gold, rng)
    real_ev = evaluate_dataset("Реальные", real_df, real_gt, real_gold, rng)
    diag = worker_diagnostics(syn_ev, syn_workers)
    print("\n=== Диагностика асессоров (синтетика) ===")
    for k, v in diag.items():
        print(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}")

    by_overlap, by_bad = sensitivity_experiments()
    plot_sensitivity(by_overlap, by_bad, RESULTS / "sensitivity.png")

    for name, ev in (("synthetic", syn_ev), ("real", real_ev)):
        ev["bootstrap"].join(ev["metrics"].drop(columns="accuracy")).to_csv(RESULTS / f"quality_{name}.csv")
        ev["by_overlap"].to_csv(RESULTS / f"quality_by_overlap_{name}.csv")
    by_overlap.to_csv(RESULTS / "sensitivity_overlap.csv")
    by_bad.to_csv(RESULTS / "sensitivity_bad_share.csv")
    summary = {
        "worker_diagnostics": diag,
        **{
            f"{name}_meta": {"n_eval": ev["n_eval"], "n_gold": ev["n_gold"],
                             "ds_priors": ev["ds_priors"], "ds_iter": ev["ds_iter"]}
            for name, ev in (("synthetic", syn_ev), ("real", real_ev))
        },
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
