"""Тесты агрегации меток."""

from __future__ import annotations

import numpy as np
import pandas as pd

from crowd.aggregation import (
    dawid_skene,
    majority_vote,
    skills_from_agreement,
    skills_from_gold,
    weighted_majority_vote,
)
from crowd.data import to_annotations
from crowd.generate import SyntheticConfig, generate


def _frame(rows: list[tuple[str, str, int]]) -> pd.DataFrame:
    """Собирает таблицу меток из кортежей (worker, task, label)."""
    return pd.DataFrame(rows, columns=["worker", "task", "label"])


def test_majority_vote_picks_most_frequent_label() -> None:
    """MV выбирает класс большинства."""
    ann, tasks, _ = to_annotations(
        _frame([("a", "t1", 1), ("b", "t1", 1), ("c", "t1", 0), ("a", "t2", 0), ("b", "t2", 0)]), 2
    )
    res = majority_vote(ann, np.random.default_rng(0))
    assert dict(zip(tasks, res.labels)) == {"t1": 1, "t2": 0}
    assert np.allclose(res.proba.sum(axis=1), 1)


def test_majority_vote_breaks_ties_randomly() -> None:
    """При ничьей встречаются оба класса, а не всегда первый."""
    rows = [(w, f"t{i}", lab) for i in range(200) for w, lab in (("a", 0), ("b", 1))]
    ann, _, _ = to_annotations(_frame(rows), 2)
    share = majority_vote(ann, np.random.default_rng(0)).labels.mean()
    assert 0.35 < share < 0.65


def test_weighted_vote_trusts_skilled_worker() -> None:
    """Голос сильного асессора перевешивает двух слабых."""
    ann, _, workers = to_annotations(_frame([("pro", "t", 1), ("x", "t", 0), ("y", "t", 0)]), 2)
    skills = pd.Series({"pro": 0.99, "x": 0.6, "y": 0.6})[workers].to_numpy()
    assert weighted_majority_vote(ann, skills, np.random.default_rng(0)).labels[0] == 1


def test_agreement_skills_fall_back_to_mv_without_overlap() -> None:
    """Без перекрытия веса одинаковы и положительны: WMV совпадает с MV, а не инвертирует его."""
    ann, _, _ = to_annotations(_frame([("a", "t1", 1), ("b", "t2", 0), ("c", "t3", 1)]), 2)
    skills = skills_from_agreement(ann)
    assert np.allclose(skills, skills[0]) and skills[0] > 0.5
    res = weighted_majority_vote(ann, skills, np.random.default_rng(0))
    assert list(res.labels) == [1, 0, 1]


def test_gold_skills_rank_workers() -> None:
    """Асессор, верно ответивший на контроль, получает точность выше ошибившегося."""
    ann, tasks, workers = to_annotations(
        _frame([("good", "g1", 1), ("good", "g2", 0), ("bad", "g1", 0), ("bad", "g2", 1)]), 2
    )
    pos = {t: i for i, t in enumerate(tasks)}
    skills = skills_from_gold(ann, {pos["g1"]: 1, pos["g2"]: 0})
    s = dict(zip(workers, skills))
    assert s["good"] > s["bad"]


def test_dawid_skene_beats_mv_and_recovers_asymmetry() -> None:
    """На синтетике DS точнее MV и восстанавливает перекос «всегда да»."""
    df, gt, workers = generate(SyntheticConfig(n_tasks=4_000, n_workers=400), seed=0)
    ann, tasks, widx = to_annotations(df, 2)
    rng = np.random.default_rng(0)
    y = gt[tasks].to_numpy()
    ds = dawid_skene(ann, rng)
    mv = majority_vote(ann, rng)
    assert (ds.labels == y).mean() > (mv.labels == y).mean()
    assert np.all(np.diff(ds.extra["log_likelihood"]) > -1e-6)

    yes = workers.set_index("worker").loc[widx, "type"].eq("всегда «да»").to_numpy()
    n = np.bincount(ann.worker, minlength=ann.n_workers)
    spec_hat = ds.extra["confusion"][:, 0, 0]
    assert spec_hat[yes & (n >= 20)].mean() < 0.4 < spec_hat[~yes & (n >= 20)].mean()
