"""Агрегация меток асессоров: Majority Vote, Weighted Majority Vote, Dawid–Skene."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from crowd.data import Annotations

_EPS = 1e-12


@dataclass
class AggregationResult:
    """Итог агрегации.

    Attributes:
        labels: Итоговый класс каждого задания, форма (n_tasks,).
        proba: Оценка распределения по классам для каждого задания, форма (n_tasks, K).
        extra: Дополнительные артефакты метода (веса, матрицы ошибок, история EM).
    """

    labels: np.ndarray
    proba: np.ndarray
    extra: dict = field(default_factory=dict)


def vote_scores(ann: Annotations, weights: np.ndarray | None = None) -> np.ndarray:
    """Суммирует голоса асессоров по заданиям и классам.

    Args:
        ann: Разметка.
        weights: Вес каждого асессора, форма (n_workers,). Если не задан, все веса равны 1.

    Returns:
        Матрица сумм голосов формы (n_tasks, n_classes).
    """
    w = np.ones(ann.n_workers) if weights is None else weights
    scores = np.zeros((ann.n_tasks, ann.n_classes))
    for k in range(ann.n_classes):
        mask = ann.label == k
        scores[:, k] = np.bincount(
            ann.task[mask], weights=w[ann.worker[mask]], minlength=ann.n_tasks
        )
    return scores


def argmax_random_ties(scores: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Выбирает класс с максимальным счётом; ничьи разбиваются случайно.

    Args:
        scores: Счёт классов, форма (n, K).
        rng: Генератор случайных чисел для разбиения ничьих.

    Returns:
        Индекс выбранного класса для каждой строки, форма (n,).
    """
    is_max = np.isclose(scores, scores.max(axis=1, keepdims=True), rtol=0, atol=1e-9)
    return np.argmax(rng.random(scores.shape) * is_max, axis=1)


def majority_vote(ann: Annotations, rng: np.random.Generator) -> AggregationResult:
    """Majority Vote: побеждает класс, за который проголосовало больше асессоров.

    Args:
        ann: Разметка.
        rng: Генератор для разбиения ничьих (при чётном перекрытии).

    Returns:
        Результат; `proba` — доли голосов за каждый класс.
    """
    scores = vote_scores(ann)
    proba = scores / scores.sum(axis=1, keepdims=True)
    return AggregationResult(argmax_random_ties(scores, rng), proba)


def skill_to_weight(skill: np.ndarray, n_classes: int) -> np.ndarray:
    """Переводит точность асессора в вес голоса log((K - 1) q / (1 - q)).

    Такой вес оптимален для модели «одна монетка»: асессор отвечает верно
    с вероятностью q, а ошибается равновероятно в любой другой класс.

    Args:
        skill: Точность каждого асессора, значения строго в (0, 1).
        n_classes: Число классов K.

    Returns:
        Веса асессоров той же формы; у асессоров хуже случайного вес отрицательный.
    """
    return np.log((n_classes - 1) * skill / (1.0 - skill))


def _shrink(correct: np.ndarray, total: np.ndarray, prior_mean: float, strength: float) -> np.ndarray:
    """Сглаживает долю верных ответов к априорному среднему (эмпирический Байес)."""
    q = (correct + strength * prior_mean) / (total + strength)
    return np.clip(q, 1e-3, 1 - 1e-3)


def skills_from_agreement(
    ann: Annotations, n_iter: int = 5, prior_strength: float = 5.0
) -> np.ndarray:
    """Оценивает точность асессоров по согласию с консенсусом остальных, без эталона.

    На каждой итерации для каждой метки строится взвешенный консенсус других
    асессоров этого задания (без голоса самого асессора), и точность асессора —
    доля меток, совпавших с этим консенсусом. Задания, где других голосов нет
    или у них ничья, не учитываются. Оценки сглаживаются к средней точности.
    Если ни у одной метки нет других голосов, все асессоры получают одинаковую
    точность 0,75 — взвешенное голосование тогда совпадает с обычным MV.

    Args:
        ann: Разметка.
        n_iter: Число итераций пересчёта весов (первая итерация — обычный MV).
        prior_strength: Вес априорного среднего в псевдометках.

    Returns:
        Оценка точности каждого асессора, форма (n_workers,).

    Raises:
        ValueError: Если `n_iter < 1`.
    """
    if n_iter < 1:
        raise ValueError("n_iter должен быть не меньше 1")
    weights = np.ones(ann.n_workers)
    for _ in range(n_iter):
        scores = vote_scores(ann, weights)
        own = np.zeros((len(ann.label), ann.n_classes))
        own[np.arange(len(ann.label)), ann.label] = weights[ann.worker]
        others = scores[ann.task] - own
        top = others.max(axis=1)
        unique_top = np.isclose(others, top[:, None], rtol=0, atol=1e-9).sum(axis=1) == 1
        informative = unique_top & (np.abs(others).sum(axis=1) > 1e-9)
        agree = (others.argmax(axis=1) == ann.label) & informative
        n_inf = np.bincount(ann.worker, weights=informative, minlength=ann.n_workers)
        n_agree = np.bincount(ann.worker, weights=agree, minlength=ann.n_workers)
        if n_inf.sum() == 0:
            # Согласие оценить не по чему (например, перекрытие 1): равные веса, то есть обычный MV.
            return np.full(ann.n_workers, 0.75)
        prior = n_agree.sum() / n_inf.sum()
        skill = _shrink(n_agree, n_inf, prior, prior_strength)
        weights = skill_to_weight(skill, ann.n_classes)
    return skill


def skills_from_gold(
    ann: Annotations, gold: dict[int, int], prior_strength: float = 5.0
) -> np.ndarray:
    """Оценивает точность асессоров по контрольным заданиям с известным ответом.

    Асессоры без контрольных заданий получают среднюю точность по контролю.

    Args:
        ann: Разметка.
        gold: Словарь «целый индекс задания → правильный класс».
        prior_strength: Вес априорного среднего в псевдометках.

    Returns:
        Оценка точности каждого асессора, форма (n_workers,).

    Raises:
        ValueError: Если ни одно контрольное задание не размечено.
    """
    truth = np.full(ann.n_tasks, -1)
    truth[list(gold)] = list(gold.values())
    on_gold = truth[ann.task] >= 0
    if not on_gold.any():
        raise ValueError("Ни одно контрольное задание не размечено")
    correct = on_gold & (truth[ann.task] == ann.label)
    n_gold = np.bincount(ann.worker, weights=on_gold, minlength=ann.n_workers)
    n_correct = np.bincount(ann.worker, weights=correct, minlength=ann.n_workers)
    prior = n_correct.sum() / n_gold.sum()
    return _shrink(n_correct, n_gold, prior, prior_strength)


def weighted_majority_vote(
    ann: Annotations, skills: np.ndarray, rng: np.random.Generator
) -> AggregationResult:
    """Weighted Majority Vote с весами log((K - 1) q / (1 - q)).

    Args:
        ann: Разметка.
        skills: Точность каждого асессора, форма (n_workers,), значения в (0, 1).
        rng: Генератор для разбиения ничьих.

    Returns:
        Результат; `proba` — softmax взвешенных голосов (апостериорная вероятность
        в модели «одна монетка» с равными априорными долями классов);
        `extra["weights"]` — веса асессоров.
    """
    weights = skill_to_weight(skills, ann.n_classes)
    scores = vote_scores(ann, weights)
    z = np.exp(scores - scores.max(axis=1, keepdims=True))
    proba = z / z.sum(axis=1, keepdims=True)
    return AggregationResult(argmax_random_ties(scores, rng), proba, {"weights": weights})


def _logsumexp(x: np.ndarray) -> np.ndarray:
    """Считает log(sum(exp(x))) по последней оси без переполнения."""
    m = x.max(axis=1, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis=1, keepdims=True)))[:, 0]


def dawid_skene(
    ann: Annotations,
    rng: np.random.Generator,
    n_iter: int = 200,
    tol: float = 1e-7,
    alpha: float = 1.0,
) -> AggregationResult:
    """Модель Dawid–Skene, оценка EM-алгоритмом.

    У каждого асессора своя матрица ошибок θ[k, l] = P(метка l | истинный класс k),
    у классов — априорные доли π. E-шаг считает апостериорное распределение
    истинного класса задания, M-шаг пересчитывает θ и π. Старт — доли голосов MV.

    Args:
        ann: Разметка.
        rng: Генератор для разбиения ничьих в итоговом argmax.
        n_iter: Максимальное число итераций EM.
        tol: Порог относительного изменения логарифма правдоподобия для остановки.
        alpha: Псевдосчётчик Дирихле в каждой ячейке матрицы ошибок; защищает
            асессоров с малым числом меток от вырожденных оценок 0 и 1.

    Returns:
        Результат; `proba` — апостериорные вероятности классов;
        `extra` содержит `confusion` (n_workers, K, K), `priors` (K,),
        `log_likelihood` (история по итерациям) и `n_iter`.

    Raises:
        ValueError: Если `n_iter < 1` или `alpha < 0`.
    """
    if n_iter < 1:
        raise ValueError("n_iter должен быть не меньше 1")
    if alpha < 0:
        raise ValueError("alpha не может быть отрицательным")
    k_cls = ann.n_classes
    scores = vote_scores(ann)
    post = scores / scores.sum(axis=1, keepdims=True)
    history: list[float] = []
    for _ in range(n_iter):
        priors = post.mean(axis=0)
        counts = np.zeros((ann.n_workers, k_cls, k_cls))
        for k in range(k_cls):
            for lab in range(k_cls):
                mask = ann.label == lab
                counts[:, k, lab] = np.bincount(
                    ann.worker[mask], weights=post[ann.task[mask], k], minlength=ann.n_workers
                )
        counts += alpha
        confusion = counts / counts.sum(axis=2, keepdims=True)
        log_conf = np.log(confusion + _EPS)

        log_post = np.tile(np.log(priors + _EPS), (ann.n_tasks, 1))
        for k in range(k_cls):
            log_post[:, k] += np.bincount(
                ann.task, weights=log_conf[ann.worker, k, ann.label], minlength=ann.n_tasks
            )
        norm = _logsumexp(log_post)
        post = np.exp(log_post - norm[:, None])
        history.append(float(norm.sum()))
        if len(history) > 1 and abs(history[-1] - history[-2]) <= tol * abs(history[-2]):
            break
    return AggregationResult(
        argmax_random_ties(post, rng),
        post,
        {"confusion": confusion, "priors": priors, "log_likelihood": history, "n_iter": len(history)},
    )
