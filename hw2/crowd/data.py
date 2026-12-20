"""Представление меток асессоров и загрузка реального датасета."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Annotations:
    """Разреженная таблица «задание — асессор — метка» в целочисленных индексах.

    Attributes:
        task: Индекс задания для каждой метки, массив формы (m,).
        worker: Индекс асессора для каждой метки, массив формы (m,).
        label: Класс метки от 0 до n_classes - 1, массив формы (m,).
        n_tasks: Число заданий.
        n_workers: Число асессоров.
        n_classes: Число классов.
    """

    task: np.ndarray
    worker: np.ndarray
    label: np.ndarray
    n_tasks: int
    n_workers: int
    n_classes: int


def to_annotations(
    df: pd.DataFrame, n_classes: int | None = None
) -> tuple[Annotations, pd.Index, pd.Index]:
    """Переводит таблицу меток в целочисленные индексы.

    Args:
        df: Таблица с колонками `task`, `worker`, `label`; метки — целые числа от 0.
        n_classes: Число классов. Если не задано, берётся `max(label) + 1`.

    Returns:
        Кортеж из разметки `Annotations`, индекса исходных идентификаторов заданий
        и индекса исходных идентификаторов асессоров (позиция в индексе = целый код).

    Raises:
        ValueError: Если в таблице нет нужных колонок, есть отрицательные метки
            или метка не меньше `n_classes`.
    """
    missing = {"task", "worker", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"В таблице нет колонок: {sorted(missing)}")
    label = df["label"].to_numpy(dtype=np.int64)
    if label.min() < 0:
        raise ValueError("Метки должны быть неотрицательными целыми числами")
    k = int(label.max()) + 1 if n_classes is None else n_classes
    if label.max() >= k:
        raise ValueError(f"Метка {label.max()} не помещается в {k} классов")
    task_codes, task_index = pd.factorize(df["task"])
    worker_codes, worker_index = pd.factorize(df["worker"])
    ann = Annotations(
        task=task_codes.astype(np.int64),
        worker=worker_codes.astype(np.int64),
        label=label,
        n_tasks=len(task_index),
        n_workers=len(worker_index),
        n_classes=k,
    )
    return ann, pd.Index(task_index), pd.Index(worker_index)


def load_relevance2(data_dir: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Загружает датасет Toloka Relevance-2 через crowd-kit (кэшируется в `data_dir`).

    Args:
        data_dir: Каталог для кэша скачанного архива.

    Returns:
        Таблица меток (`worker`, `task`, `label`) и эталон: Series с индексом
        `task` и значениями 0/1.
    """
    from crowdkit.datasets import load_dataset

    df, gt = load_dataset("relevance-2", data_dir=str(data_dir))
    df = df[["worker", "task", "label"]].astype({"label": np.int64})
    return df, gt.astype(np.int64)
