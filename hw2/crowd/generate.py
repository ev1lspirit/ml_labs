"""Генератор синтетических асессорских оценок для бинарной задачи релевантности.

Модель генерации:

* истинный класс задания — Бернулли с долей `positive_share`;
* асессоры делятся на типы (эксперты, обычные, «всегда да», случайные спамеры,
  неверно понявшие инструкцию); у каждого своя асимметричная матрица ошибок:
  чувствительность P(1 | 1) и специфичность P(0 | 0) из бета-распределений типа;
* активность асессоров логнормальная (длинный хвост) и растёт с качеством:
  у слабых типов она ниже, а внутри типа опытные асессоры делают больше заданий;
* часть заданий трудные или вводящие в заблуждение: с вероятностью d_i асессор
  не разбирается в задании и отвечает «1» с вероятностью g_i, общей для всех
  асессоров этого задания (в среднем с перекосом к «релевантно»). Ошибки разных
  асессоров на таком задании скоррелированы — это нарушает допущение
  Dawid–Skene о том, что ошибки зависят только от асессора и истинного класса;
* перекрытие задания чаще всего 5, но часть пулов не добрана до конца.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WorkerType:
    """Тип асессора.

    Attributes:
        name: Название типа.
        share: Доля асессоров этого типа.
        sensitivity: Параметры бета-распределения (a, b) для P(1 | истина 1).
        specificity: Параметры бета-распределения (a, b) для P(0 | истина 0).
        activity: Множитель активности относительно базовой.
    """

    name: str
    share: float
    sensitivity: tuple[float, float]
    specificity: tuple[float, float]
    activity: float


DEFAULT_WORKER_TYPES: tuple[WorkerType, ...] = (
    WorkerType("эксперт", 0.15, (25, 4), (24, 4), 1.5),
    WorkerType("обычный", 0.55, (16, 4), (8, 6), 1.0),
    WorkerType("всегда «да»", 0.12, (17, 3), (3, 17), 0.6),
    WorkerType("случайный спамер", 0.15, (40, 40), (40, 40), 0.5),
    WorkerType("неверно понял", 0.03, (6, 10), (6, 9), 0.5),
)


@dataclass(frozen=True)
class SyntheticConfig:
    """Параметры генерации.

    Attributes:
        n_tasks: Число заданий.
        n_workers: Число асессоров.
        positive_share: Доля релевантных заданий (класс 1) в эталоне.
        overlap_probs: Распределение перекрытия: перекрытие → вероятность.
        worker_types: Типы асессоров; доли нормируются до суммы 1.
        activity_sigma: σ логнормального распределения активности.
        skill_activity_link: Насколько активность растёт с качеством асессора:
            множитель exp(link × (сбалансированная точность − 0,75)).
        hard_share: Доля трудных заданий.
        hard_difficulty: Параметры бета-распределения вероятности угадывания на трудном задании.
        guess_positive: Параметры бета-распределения g_i — вероятности ответа «1»
            при угадывании на трудном задании.
    """

    n_tasks: int = 20_000
    n_workers: int = 1_500
    positive_share: float = 0.40
    overlap_probs: dict[int, float] = field(
        default_factory=lambda: {5: 0.88, 4: 0.073, 3: 0.016, 2: 0.017, 1: 0.014}
    )
    worker_types: tuple[WorkerType, ...] = DEFAULT_WORKER_TYPES
    activity_sigma: float = 0.6
    skill_activity_link: float = 4.0
    hard_share: float = 0.25
    hard_difficulty: tuple[float, float] = (3.0, 2.0)
    guess_positive: tuple[float, float] = (1.4, 0.6)

    def with_bad_share(self, bad_share: float) -> SyntheticConfig:
        """Возвращает копию конфигурации с заданной долей недобросовестных асессоров.

        Недобросовестные — все типы, кроме «эксперт» и «обычный»; их доли
        масштабируются пропорционально, а остаток отдаётся обычным асессорам.

        Args:
            bad_share: Суммарная доля недобросовестных асессоров, от 0 до 0,85.

        Returns:
            Новая конфигурация.

        Raises:
            ValueError: Если доля вне допустимого диапазона.
        """
        good = {"эксперт", "обычный"}
        expert_share = sum(t.share for t in self.worker_types if t.name == "эксперт")
        if not 0 <= bad_share <= 1 - expert_share:
            raise ValueError(f"bad_share должен быть в [0, {1 - expert_share:.2f}]")
        bad_total = sum(t.share for t in self.worker_types if t.name not in good)
        types = []
        for t in self.worker_types:
            if t.name == "обычный":
                types.append(replace(t, share=1 - expert_share - bad_share))
            elif t.name in good:
                types.append(t)
            else:
                types.append(replace(t, share=t.share / bad_total * bad_share))
        return replace(self, worker_types=tuple(types))


def _assign_workers(
    activity: np.ndarray, overlaps: np.ndarray, rng: np.random.Generator, chunk: int = 2_000
) -> tuple[np.ndarray, np.ndarray]:
    """Назначает заданиям разных асессоров с вероятностью, пропорциональной активности.

    Используется трюк Gumbel-top-k: это выборка без возвращения с весами.

    Args:
        activity: Вес активности каждого асессора, форма (n_workers,).
        overlaps: Перекрытие каждого задания, форма (n_tasks,).
        rng: Генератор случайных чисел.
        chunk: Сколько заданий обрабатывать за раз (ограничение памяти).

    Returns:
        Массивы индексов заданий и асессоров для каждой метки.
    """
    log_w = np.log(activity)
    tasks, workers = [], []
    for start in range(0, len(overlaps), chunk):
        ks = overlaps[start : start + chunk]
        k_max = int(ks.max())
        keys = log_w[None, :] + rng.gumbel(size=(len(ks), len(activity)))
        top = np.argpartition(-keys, k_max - 1, axis=1)[:, :k_max]
        order = np.argsort(-np.take_along_axis(keys, top, axis=1), axis=1)
        top = np.take_along_axis(top, order, axis=1)
        mask = np.arange(k_max)[None, :] < ks[:, None]
        tasks.append(np.broadcast_to(np.arange(start, start + len(ks))[:, None], top.shape)[mask])
        workers.append(top[mask])
    return np.concatenate(tasks), np.concatenate(workers)


def generate(
    config: SyntheticConfig, seed: int
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Генерирует синтетический датасет асессорских оценок.

    Args:
        config: Параметры генерации.
        seed: Зерно генератора случайных чисел.

    Returns:
        Кортеж из трёх таблиц:
        метки (`worker`, `task`, `label`) в случайном порядке;
        эталон — Series с индексом `task` и значениями 0/1;
        асессоры (`worker`, `type`, `sensitivity`, `specificity`, `activity`).

    Raises:
        ValueError: Если максимальное перекрытие больше числа асессоров.
    """
    rng = np.random.default_rng(seed)
    if max(config.overlap_probs) > config.n_workers:
        raise ValueError("Перекрытие не может превышать число асессоров")

    truth = (rng.random(config.n_tasks) < config.positive_share).astype(np.int64)
    difficulty = np.where(
        rng.random(config.n_tasks) < config.hard_share,
        rng.beta(*config.hard_difficulty, size=config.n_tasks),
        0.0,
    )
    ov_values = np.array(list(config.overlap_probs))
    ov_p = np.array(list(config.overlap_probs.values()))
    guess_positive = rng.beta(*config.guess_positive, size=config.n_tasks)
    overlaps = rng.choice(ov_values, size=config.n_tasks, p=ov_p / ov_p.sum())

    shares = np.array([t.share for t in config.worker_types])
    type_idx = rng.choice(len(shares), size=config.n_workers, p=shares / shares.sum())
    sens = np.empty(config.n_workers)
    spec = np.empty(config.n_workers)
    act_mult = np.empty(config.n_workers)
    for i, t in enumerate(config.worker_types):
        m = type_idx == i
        sens[m] = rng.beta(*t.sensitivity, size=m.sum())
        spec[m] = rng.beta(*t.specificity, size=m.sum())
        act_mult[m] = t.activity
    activity = (
        rng.lognormal(0.0, config.activity_sigma, size=config.n_workers)
        * act_mult
        * np.exp(config.skill_activity_link * ((sens + spec) / 2 - 0.75))
    )

    task, worker = _assign_workers(activity, overlaps, rng)
    y = truth[task]
    p_positive = np.where(y == 1, sens[worker], 1.0 - spec[worker])
    guessing = rng.random(len(task)) < difficulty[task]
    p_positive = np.where(guessing, guess_positive[task], p_positive)
    label = (rng.random(len(task)) < p_positive).astype(np.int64)

    labels = pd.DataFrame(
        {"worker": [f"w{w}" for w in worker], "task": [f"t{t}" for t in task], "label": label}
    ).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    gt = pd.Series(truth, index=pd.Index([f"t{t}" for t in range(config.n_tasks)], name="task"))
    workers = pd.DataFrame(
        {
            "worker": [f"w{w}" for w in range(config.n_workers)],
            "type": [config.worker_types[i].name for i in type_idx],
            "sensitivity": sens,
            "specificity": spec,
            "activity": activity,
        }
    )
    return labels, gt, workers
