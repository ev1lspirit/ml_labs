"""Сравнивает PQ, additive и tree при бюджете 8 бит на вектор."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import tarfile

from huggingface_hub import snapshot_download
from model2vec import StaticModel
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.pairwise import euclidean_distances
from threadpoolctl import threadpool_limits

D = 32
K = 16  # 4 бита на индекс
TRAIN_PER_TOPIC = 150
TEST_PER_TOPIC = 50
TEXT_POOL_TRAIN = 300
TEXT_POOL_TEST = 80
SEEDS = (11, 23, 37, 53, 71)
MODEL = "minishlab/potion-base-2M"
MODEL_REVISION = "389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da"
TOPICS = (
    "comp.sys.mac.hardware",
    "rec.motorcycles",
    "rec.sport.hockey",
    "sci.space",
    "talk.politics.mideast",
)
TOPIC_ANCHORS = (
    "Apple Macintosh computer hardware, Mac motherboard, memory, keyboard, hard drive, operating system and screen.",
    "Motorcycles, motorbikes, riders, motorcycle engine, helmet, riding, bike tires, brakes and racing.",
    "Ice hockey, NHL games, hockey league, players, skating, goal, puck, rink and playoffs.",
    "Outer space, astronomy, NASA spacecraft mission, orbit, rocket launch, astronauts, satellites and planets.",
    "Middle East politics, Israel, Palestine, Palestinians, Arab countries, conflicts and peace negotiations.",
)


def load_texts(archive: Path) -> tuple[list[str], list[str]]:
    """Выбирает сбалансированные тексты из официальных train/test-подвыборок.

    Args:
        archive (Path): Путь к архиву `20news-bydate.tar.gz`.
    Returns:
        tuple[list[str], list[str]]: Тексты train и test, сгруппированные по теме.
    Raises:
        OSError: Невозможно прочитать архив.
        tarfile.TarError: Файл не является читаемым tar-архивом.
        ValueError: В одной из тем не хватает подходящих сообщений.
    """
    rng = np.random.default_rng(2026)
    grouped: dict[tuple[str, str], list[tuple[str, str]]] = {}
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            parts = Path(member.name).parts
            if not member.isfile() or len(parts) != 3 or parts[1] not in TOPICS:
                continue
            stream = tar.extractfile(member)
            if stream is None:
                continue
            with stream:
                text = stream.read().decode("latin-1").replace("\r\n", "\n")
            body = text.partition("\n\n")[2]
            body = body.partition("\n-- \n")[0]
            body = "\n".join(line for line in body.splitlines() if not line.lstrip().startswith(">"))
            if len(body.split()) >= 25:
                grouped.setdefault((parts[0], parts[1]), []).append((member.name, body))
    train, test = [], []
    for subset, count, output in (("train", TEXT_POOL_TRAIN, train), ("test", TEXT_POOL_TEST, test)):
        for topic in TOPICS:
            pool = sorted(grouped.get((f"20news-bydate-{subset}", topic), []))
            if len(pool) < count:
                raise ValueError(f"{subset}/{topic}: нужны {count} текстов, найдено {len(pool)}")
            output.extend(pool[i][1] for i in rng.choice(len(pool), size=count, replace=False))
    return train, test


def select_thematic(vectors: np.ndarray, anchors: np.ndarray, count: int) -> np.ndarray:
    """Оставляет наиболее однозначно тематические тексты в каждой группе.

    Args:
        vectors (np.ndarray): Нормированные эмбеддинги, сгруппированные по темам поровну.
        anchors (np.ndarray): Нормированные эмбеддинги описаний тем в том же порядке.
        count (int): Сколько векторов оставить в каждой группе, не больше размера группы.
    Returns:
        np.ndarray: Отобранные векторы в порядке тем.
    """
    groups = np.split(vectors, len(anchors))
    selected = []
    for i, group in enumerate(groups):
        similarity = group @ anchors.T
        margin = similarity[:, i] - np.delete(similarity, i, axis=1).max(axis=1)
        selected.append(group[np.argsort(-margin, kind="stable")[:count]])
    return np.vstack(selected)


def text_vectors(archive: Path, model: str) -> tuple[np.ndarray, np.ndarray]:
    """Получает тематическую подвыборку эмбеддингов Potion и применяет PCA из train.

    Args:
        archive (Path): Архив текстов 20 Newsgroups.
        model (str): Имя модели Hugging Face или путь к каталогу модели.
    Returns:
        tuple[np.ndarray, np.ndarray]: Матрицы эмбеддингов train и test по D признаков.
    Raises:
        OSError: Архив, токенизатор или веса модели недоступны.
        tarfile.TarError: Файл данных не является читаемым tar-архивом.
        ValueError: Не удалось собрать заданную выборку текстов.
    """
    train, test = load_texts(archive)
    if model == MODEL:
        model = snapshot_download(MODEL, revision=MODEL_REVISION,
                                  allow_patterns=["config.json", "model.safetensors", "tokenizer.json"])
    encoder = StaticModel.from_pretrained(model, normalize=True)
    embeddings = encoder.encode(train + test + list(TOPIC_ANCHORS), max_length=512,
                                use_multiprocessing=False).astype(np.float64)
    anchors = embeddings[-len(TOPIC_ANCHORS):]
    x_train = select_thematic(embeddings[:len(train)], anchors, TRAIN_PER_TOPIC)
    x_test = select_thematic(embeddings[len(train):len(train) + len(test)], anchors, TEST_PER_TOPIC)
    pca = PCA(n_components=D, svd_solver="full").fit(x_train)
    print(f"PCA: сохранено {pca.explained_variance_ratio_.sum():.1%} дисперсии train", flush=True)
    return pca.transform(x_train), pca.transform(x_test)


def synthetic_vectors(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Генерирует шум без кластеров и точки вокруг случайных центров.

    Args:
        seed (int): Seed генератора синтетических данных.
    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: Train и test для
            стандартного гауссовского шума и затем train и test для смеси пяти кластеров.
    """
    rng = np.random.default_rng(seed)
    n_topics = len(TOPICS)
    sizes = n_topics * TRAIN_PER_TOPIC, n_topics * TEST_PER_TOPIC
    noise_train, noise_test = (rng.normal(size=(size, D)) for size in sizes)
    centers = rng.normal(size=(n_topics, D))
    centers_train = np.repeat(centers, TRAIN_PER_TOPIC, axis=0)
    centers_test = np.repeat(centers, TEST_PER_TOPIC, axis=0)
    cluster_train = centers_train + rng.normal(0, 0.25, size=centers_train.shape)
    cluster_test = centers_test + rng.normal(0, 0.25, size=centers_test.shape)
    return noise_train, noise_test, cluster_train, cluster_test


def standardize(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Центрирует набор и приводит его к единому глобальному масштабу без whitening.

    Args:
        train (np.ndarray): Непустая выборка обучения с ненулевой дисперсией.
        test (np.ndarray): Тестовая выборка с тем же числом признаков.
    Returns:
        tuple[np.ndarray, np.ndarray]: Train и test с общим центром и масштабом из train.
    """
    center = train.mean(axis=0)
    scale = np.sqrt(np.mean((train - center) ** 2))
    return (train - center) / scale, (test - center) / scale


def fit_kmeans(x: np.ndarray, k: int, seed: int, n_init: int = 4) -> KMeans:
    """Обучает k-means с фиксируемой инициализацией.

    Args:
        x (np.ndarray): Обучающие векторы, не меньше k строк.
        k (int): Число центроидов.
        seed (int): Seed инициализации.
        n_init (int): Число запусков с разными начальными центроидами.
    Returns:
        KMeans: Обученная модель k-means.
    Raises:
        ValueError: Некорректное k, n_init или некорректный массив x.
    """
    return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(x)


def nearest(x: np.ndarray, book: np.ndarray) -> np.ndarray:
    """Находит ближайший центроид для каждой строки по евклидову расстоянию.

    Args:
        x (np.ndarray): Непустая матрица векторов.
        book (np.ndarray): Матрица центроидов той же ширины.
    Returns:
        np.ndarray: Индексы центроидов в порядке строк x.
    Raises:
        ValueError: Размерности x и book не согласованы.
    """
    return euclidean_distances(x, book, squared=True).argmin(axis=1)


def pack(high: np.ndarray, low: np.ndarray) -> np.ndarray:
    """Упаковывает пару 4-битных индексов в один байт.

    Args:
        high (np.ndarray): Индексы 0–15 для старших битов.
        low (np.ndarray): Индексы 0–15 для младших битов, той же формы.
    Returns:
        np.ndarray: Массив кодов типа uint8.
    """
    return (K * high + low).astype(np.uint8)


def product(train: np.ndarray, test: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Кодирует через две кодовые книги на непересекающихся подпространствах.

    Args:
        train (np.ndarray): Обучающая выборка D-мерных векторов.
        test (np.ndarray): Тестовая выборка D-мерных векторов.
        seed (int): Seed для обучения обеих книг.
    Returns:
        tuple[np.ndarray, np.ndarray, int]: Коды, реконструкции и число чисел в книгах.
    """
    # Чередуем координаты: так ведущие PCA-компоненты распределены между книгами.
    a = fit_kmeans(train[:, ::2], K, seed).cluster_centers_
    b = fit_kmeans(train[:, 1::2], K, seed + 1).cluster_centers_
    codes = pack(nearest(test[:, ::2], a), nearest(test[:, 1::2], b))
    decoded = np.empty_like(test)
    decoded[:, ::2] = a[codes // K]
    decoded[:, 1::2] = b[codes % K]
    return codes, decoded, a.size + b.size


def update_book(book: np.ndarray, labels: np.ndarray, residuals: np.ndarray) -> None:
    """Обновляет центроиды средними остатков, сохраняя пустые центроиды.

    Args:
        book (np.ndarray): Изменяемая кодовая книга целевого слагаемого.
        labels (np.ndarray): Индексы выбранных центроидов для строк residuals.
        residuals (np.ndarray): Векторы без вклада второго слагаемого.
    Returns:
        None: Кодовая книга меняется на месте.
    """
    counts = np.bincount(labels, minlength=len(book))
    sums = np.zeros_like(book)
    np.add.at(sums, labels, residuals)
    active = counts > 0
    book[active] = sums[active] / counts[active, None]


def additive(train: np.ndarray, test: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Кодирует вектор суммой двух полноразмерных центроидов.

    Args:
        train (np.ndarray): Обучающая выборка D-мерных векторов.
        test (np.ndarray): Тестовая выборка D-мерных векторов.
        seed (int): Seed остаточной инициализации книг.
    Returns:
        tuple[np.ndarray, np.ndarray, int]: Коды, реконструкции и число чисел в книгах.
    """
    initial = fit_kmeans(train, K, seed)
    a = initial.cluster_centers_.copy()
    b = fit_kmeans(train - a[initial.labels_], K, seed + 1).cluster_centers_.copy()
    for _ in range(8):
        pairs = nearest(train, (a[:, None] + b[None, :]).reshape(-1, D))
        i, j = np.divmod(pairs, K)
        update_book(a, i, train - b[j])
        update_book(b, j, train - a[i])
    codes = nearest(test, (a[:, None] + b[None, :]).reshape(-1, D)).astype(np.uint8)
    return codes, a[codes // K] + b[codes % K], a.size + b.size


def tree(train: np.ndarray, test: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Кодирует вектор путём из двух индексов в иерархии k-means.

    Args:
        train (np.ndarray): Обучающая выборка D-мерных векторов.
        test (np.ndarray): Тестовая выборка D-мерных векторов.
        seed (int): Seed для кластеризации в узлах.
    Returns:
        tuple[np.ndarray, np.ndarray, int]: Коды, реконструкции и число чисел в дереве.
    """
    top = fit_kmeans(train, K, seed)
    leaves = []
    for i in range(K):
        subset = train[top.labels_ == i]
        book = (fit_kmeans(subset, min(K, len(subset)), seed + i + 1).cluster_centers_
                if len(subset) else top.cluster_centers_[i:i + 1])
        leaves.append(book)
    parent = nearest(test, top.cluster_centers_)
    child = np.empty_like(parent)
    for i, book in enumerate(leaves):
        mask = parent == i
        if mask.any():
            child[mask] = nearest(test[mask], book)
    codes = pack(parent, child)
    decoded = np.stack([leaves[int(code) // K][int(code) % K] for code in codes])
    return codes, decoded, top.cluster_centers_.size + sum(book.size for book in leaves)


def main() -> None:
    """Запускает пять прогонов и сохраняет метрики на отложенных данных.

    Returns:
        None: Печатает диагностику и записывает CSV.
    Raises:
        OSError: Не удалось прочитать входные файлы или записать CSV.
        tarfile.TarError: Архив датасета повреждён или имеет неожиданный формат.
        ValueError: Не удалось собрать выборку или проверка аргументов модели не прошла.
        AssertionError: Код не укладывается в байт или реконструкция повреждена.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("20news-bydate.tar.gz"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--output", type=Path, default=Path("results.csv"))
    args = parser.parse_args()
    labels = np.repeat(np.arange(len(TOPICS)), TEST_PER_TOPIC)
    rows = []
    with threadpool_limits(limits=1):
        text_train, text_test = text_vectors(args.archive, args.model)
        for seed in SEEDS:
            noise_train, noise_test, cluster_train, cluster_test = synthetic_vectors(seed)
            for dataset, x_train, x_test in (
                ("random", noise_train, noise_test),
                ("text", text_train, text_test),
                ("clusters", cluster_train, cluster_test),
            ):
                x_train, x_test = standardize(x_train, x_test)
                baseline = np.mean(x_test ** 2)
                ari = (adjusted_rand_score(labels, fit_kmeans(x_train, len(TOPICS), seed, 10).predict(x_test))
                       if dataset != "random" else None)
                queries = np.vstack((x_train, x_test))
                for quantizer in (product, additive, tree):
                    codes, decoded, storage = quantizer(x_train, queries, seed)
                    assert codes.dtype == np.uint8 and codes.shape == (len(queries),)
                    assert decoded.shape == queries.shape and np.isfinite(decoded).all()
                    decoded_train, decoded_test = np.split(decoded, (len(x_train),))
                    mse = float(np.mean((x_test - decoded_test) ** 2))
                    train_nmse = np.mean((x_train - decoded_train) ** 2) / np.mean(x_train ** 2)
                    rows.append(dict(seed=seed, dataset=dataset, method=quantizer.__name__,
                                     bits=8, mse=mse, nmse=mse / baseline, train_nmse=train_nmse, ari=ari,
                                     codebook_floats=storage, unique_codes=np.unique(codes[len(x_train):]).size))
                print(f"seed={seed}, dataset={dataset}: готово", flush=True)
    with args.output.open("w", encoding="utf-8", newline="") as result:
        writer = csv.DictWriter(result, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for dataset in ("random", "text", "clusters"):
        for method in ("product", "additive", "tree"):
            values = np.array([r["nmse"] for r in rows if r["dataset"] == dataset and r["method"] == method])
            print(f"{dataset:8} {method:8} NMSE: {values.mean():.3%} ± {values.std(ddof=1):.3%}")


if __name__ == "__main__":
    main()
