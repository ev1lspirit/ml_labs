"""Строит PCA-проекции трёх наборов данных из experiment.py."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import patheffects
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from experiment import MODEL, SEEDS, TOPICS, TRAIN_PER_TOPIC, standardize, synthetic_vectors, text_vectors

TOPIC_NAMES = ("Mac", "Мотоциклы", "Хоккей", "Космос", "Ближний Восток")
CLUSTER_NAMES = tuple(f"Кластер {i}" for i in range(1, len(TOPICS) + 1))
# На диаграмме рассеяния видны все пары цветов сразу; этот набор различим попарно,
# в том числе при нарушениях цветового зрения.
COLORS = ("#2a78d6", "#eda100", "#e87ba4", "#008300", "#4a3aa7")
NEUTRAL = "#898781"
INK = "#0b0b0b"
SECONDARY = "#52514e"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"
HALO = [patheffects.withStroke(linewidth=3, foreground=SURFACE)]
# Размеры рисунка в дюймах: три квадратные панели в ряд.
WIDTH, HEIGHT, SIDE, LEFT, GAP, BOTTOM = 10.5, 4.65, 2.93, 0.47, 0.55, 1.15


def project(train: np.ndarray) -> tuple[np.ndarray, float]:
    """Проецирует обучающие векторы на две главные компоненты.

    Args:
        train (np.ndarray): Стандартизованная обучающая выборка, не меньше двух строк.
    Returns:
        tuple[np.ndarray, float]: Координаты по PC1 и PC2 и доля дисперсии, которую они сохраняют.
    """
    pca = PCA(n_components=2, svd_solver="full").fit(train)
    return pca.transform(train), float(pca.explained_variance_ratio_.sum())


def percent(share: float) -> str:
    """Форматирует долю как процент с десятичной запятой.

    Args:
        share (float): Доля от 0 до 1.
    Returns:
        str: Строка вида «9,1 %».
    """
    return f"{100 * share:.1f}".replace(".", ",") + " %"


def draw(ax: plt.Axes, points: np.ndarray, share: float, title: str, labels: np.ndarray | None,
         names: tuple[str, ...], limit: float) -> None:
    """Рисует проекцию одного набора; точки разных групп выводятся вперемешку.

    Args:
        ax (plt.Axes): Оси панели.
        points (np.ndarray): Координаты по PC1 и PC2.
        share (float): Доля дисперсии, сохранённая двумя компонентами.
        title (str): Название набора.
        labels (np.ndarray | None): Номера групп для строк points или None, если групп нет.
        names (tuple[str, ...]): Подписи групп для легенды в порядке номеров.
        limit (float): Общая для всех панелей граница осей.
    Returns:
        None: Панель изменяется на месте.
    """
    order = np.random.default_rng(0).permutation(len(points))
    colors = np.asarray(COLORS)[labels] if labels is not None else np.full(len(points), NEUTRAL)
    ax.scatter(points[order, 0], points[order, 1], s=14, c=colors[order],
               edgecolors=SURFACE, linewidths=0.35, zorder=2)
    ax.annotate(title, (0, 1), xycoords="axes fraction", xytext=(0, 21), textcoords="offset points",
                color=INK, fontsize=13, fontweight="bold", va="bottom")
    ax.annotate(f"PC1 + PC2: {percent(share)} дисперсии", (0, 1), xycoords="axes fraction",
                xytext=(0, 6), textcoords="offset points", color=SECONDARY, fontsize=10, va="bottom")
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MultipleLocator(2))
    ax.set_xlabel("PC1", color=SECONDARY, fontsize=10, labelpad=2)
    ax.set_ylabel("PC2", color=SECONDARY, fontsize=10, labelpad=2)
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=SECONDARY, labelsize=9, length=0, pad=3)
    for spine in ax.spines.values():
        spine.set_color(AXIS)
        spine.set_linewidth(0.8)
    if labels is None:
        ax.text(0.5, -0.165, "Группы не заданы", transform=ax.transAxes, ha="center", va="top",
                color=SECONDARY, fontsize=9.5)
        return
    handles = [Line2D([], [], marker="o", linestyle="", markersize=6.5, markerfacecolor=color,
                      markeredgecolor=SURFACE, markeredgewidth=0.6) for color in COLORS]
    # Matplotlib заполняет легенду по столбцам; перестановка даёт чтение по строкам.
    rows = [i for column in range(2) for i in range(column, len(names), 2)]
    ax.legend([handles[i] for i in rows], [names[i] for i in rows], loc="upper center",
              bbox_to_anchor=(0.5, -0.145), ncol=2, frameon=False, fontsize=9.5, labelcolor=INK,
              handletextpad=0.2, columnspacing=1.4, borderaxespad=0)


def label_groups(ax: plt.Axes, points: np.ndarray, labels: np.ndarray, tags: tuple[str, ...]) -> None:
    """Подписывает группы рядом с ними, выбирая сторону, где подпись закрывает меньше точек.

    Args:
        ax (plt.Axes): Оси с окончательными пределами и размещением на рисунке.
        points (np.ndarray): Координаты по PC1 и PC2.
        labels (np.ndarray): Номера групп для строк points.
        tags (tuple[str, ...]): Подписи групп в порядке номеров.
    Returns:
        None: Подписи добавляются на оси.
    """
    renderer = ax.figure.canvas.get_renderer()
    to_data = ax.transData.inverted()
    (left, right), (bottom, top) = ax.get_xlim(), ax.get_ylim()
    placed = []
    for group, tag in enumerate(tags):
        members = points[labels == group]
        low, high = np.quantile(members, (0.02, 0.98), axis=0)
        middle = np.median(members, axis=0)
        best = None
        for xy, ha, va in (((middle[0], high[1] + 0.2), "center", "bottom"),
                           ((middle[0], low[1] - 0.2), "center", "top"),
                           ((low[0] - 0.2, middle[1]), "right", "center"),
                           ((high[0] + 0.2, middle[1]), "left", "center")):
            text = ax.text(*xy, tag, ha=ha, va=va, color=INK, fontsize=9.5, path_effects=HALO, zorder=3)
            box = text.get_window_extent(renderer).transformed(to_data)
            text.remove()
            covered = np.sum((points[:, 0] >= box.x0) & (points[:, 0] <= box.x1)
                             & (points[:, 1] >= box.y0) & (points[:, 1] <= box.y1))
            blocked = (box.x0 < left or box.x1 > right or box.y0 < bottom or box.y1 > top
                       or any(box.overlaps(other) for other in placed))
            cost = covered + len(points) * blocked
            if best is None or cost < best[0]:
                best = cost, xy, ha, va, box
        _, xy, ha, va, box = best
        ax.text(*xy, tag, ha=ha, va=va, color=INK, fontsize=9.5, path_effects=HALO, zorder=3)
        placed.append(box)


def main() -> None:
    """Строит рисунок для обучающих векторов первого прогона.

    Returns:
        None: Печатает доли дисперсии и сохраняет рисунок.
    Raises:
        OSError: Не удалось прочитать входные файлы или записать рисунок.
        tarfile.TarError: Архив датасета повреждён или имеет неожиданный формат.
        ValueError: Не удалось собрать выборку текстов.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("20news-bydate.tar.gz"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--output", type=Path, default=Path("figures/pca.png"))
    args = parser.parse_args()
    labels = np.repeat(np.arange(len(TOPICS)), TRAIN_PER_TOPIC)
    numbers = tuple(str(i) for i in range(1, len(TOPICS) + 1))
    with threadpool_limits(limits=1):
        text_train, text_test = text_vectors(args.archive, args.model)
        noise_train, noise_test, cluster_train, cluster_test = synthetic_vectors(SEEDS[0])
        panels = []
        for title, x_train, x_test, groups, names, tags in (
            ("Случайные векторы", noise_train, noise_test, None, (), ()),
            ("Тематические эмбеддинги", text_train, text_test, labels, TOPIC_NAMES, TOPIC_NAMES),
            ("Искусственные кластеры", cluster_train, cluster_test, labels, CLUSTER_NAMES, numbers),
        ):
            points, share = project(standardize(x_train, x_test)[0])
            panels.append((points, share, title, groups, names, tags))
            print(f"{title}: PC1 и PC2 сохраняют {percent(share)} дисперсии train", flush=True)
    limit = 1.06 * max(np.abs(points).max() for points, *_ in panels)
    fig = plt.figure(figsize=(WIDTH, HEIGHT), facecolor=SURFACE)
    axes = [fig.add_axes(((LEFT + i * (SIDE + GAP)) / WIDTH, BOTTOM / HEIGHT, SIDE / WIDTH, SIDE / HEIGHT))
            for i in range(len(panels))]
    for ax, (points, share, title, groups, names, _) in zip(axes, panels):
        draw(ax, points, share, title, groups, names, limit)
    fig.canvas.draw()  # Подписи групп размещаются по окончательной геометрии осей.
    for ax, (points, _, _, groups, _, tags) in zip(axes, panels):
        if groups is not None:
            label_groups(ax, points, groups, tags)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, facecolor=SURFACE)


if __name__ == "__main__":
    main()
