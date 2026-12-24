"""Бюджетированный standalone GEPA: меняется подсказка, а не схема задачи."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import gepa
from gepa.core.adapter import EvaluationBatch, GEPAAdapter
from gepa.core.state import GEPAState

from experiment import INPUT_LIMIT, classify, write_json
from gateway import Gateway, GatewayError
from labeling import GUIDE, LABELS, VARIANTS, Example

EVAL_CAP = 120
REFLECTION_CAP = 6
GUIDE_LIMIT = 1800
BASE = VARIANTS[3]


class QuietLogger:
    """Отключить консольный вывод с полными ответами рефлексивной модели."""

    def log(self, message: str) -> None:
        """Не выводить сообщение библиотеки.

        Args:
            message (str): Строка диагностики GEPA.
        """
        del message


class AnnotationAdapter(GEPAAdapter[Example, dict[str, str], str]):
    """Проверять кандидаты по эталонной метке на train/dev.

    Args:
        client (Gateway): Общий клиент и журнал эксперимента.
    """

    def __init__(self, client: Gateway) -> None:
        self.client = client
        self.evals = 0

    def evaluate(self, batch: list[Example], candidate: dict[str, str],
                 capture_traces: bool = False) -> EvaluationBatch[dict[str, str], str]:
        """Проставить метки и собрать обратную связь для разрешённых примеров.

        Args:
            batch (list[Example]): Только train или dev; test запрещён.
            candidate (dict[str, str]): Кандидат с изменяемым компонентом guide.
            capture_traces (bool): Включить обратную связь по каждому примеру.

        Returns:
            EvaluationBatch[dict[str, str], str]: Предсказания, оценки и необязательные трассы.

        Raises:
            GatewayError: При попытке оценить test или выйти за пределы бюджета.
        """
        if any(item.split not in ("train", "dev") for item in batch):
            raise GatewayError("GEPA не получает доступ к отложенному тесту.")
        if self.evals + len(batch) > EVAL_CAP:
            raise GatewayError("Достигнут жёсткий предел оценок GEPA.")
        guide = candidate["guide"]
        predictions: list[str] = []
        scores: list[float] = []
        traces: list[dict[str, str]] = []
        for item in batch:
            self.evals += 1
            pred: object = None
            if 0 < len(guide) <= GUIDE_LIMIT:
                pred = classify(self.client, [item], BASE, "gepa_eval", guide)[0]["predicted"]
            label = str(pred) if pred is not None else "INVALID"
            predictions.append(label)
            scores.append(float(label == item.label))
            if capture_traces:
                traces.append({"Inputs": item.text, "Generated Outputs": label,
                               "Feedback": f"Expected {item.label}; predicted {label}."})
        return EvaluationBatch(outputs=predictions, scores=scores, trajectories=traces if capture_traces else None)

    def make_reflective_dataset(self, candidate: dict[str, str],
                                eval_batch: EvaluationBatch[dict[str, str], str],
                                components_to_update: list[str]) -> dict[str, list[dict[str, str]]]:
        """Сопоставить трассы с единственным изменяемым компонентом.

        Args:
            candidate (dict[str, str]): Текущий кандидат GEPA.
            eval_batch (EvaluationBatch[dict[str, str], str]): Оценка с трассами.
            components_to_update (list[str]): Имена компонентов для правки.

        Returns:
            dict[str, list[dict[str, str]]]: Трассы, доступные рефлексии.
        """
        return {key: eval_batch.trajectories or [] for key in components_to_update if key in candidate}


class Reflection:
    """Рефлексивная модель использует тот же клиент и бюджет, что и разметчик.

    Args:
        client (Gateway): Клиент с журналом попыток.
        model (str): Идентификатор модели для рефлексии.
        adapter (AnnotationAdapter): Адаптер с числом оценок.
        one_iteration (bool): Остановиться после первого полного шага в пилоте.
    """

    def __init__(self, client: Gateway, model: str, adapter: AnnotationAdapter, *,
                 one_iteration: bool = False) -> None:
        self.client = client
        self.model = model
        self.adapter = adapter
        self.one_iteration = one_iteration
        self.calls = 0
        self.successes = 0

    def __call__(self, prompt: str | list[dict[str, Any]]) -> str:
        """Попросить модель предложить новую английскую подсказку.

        Args:
            prompt (str | list[dict[str, Any]]): Созданный GEPA запрос.

        Returns:
            str: Сгенерированный текст для разбора внутри GEPA.

        Raises:
            GatewayError: При несовместимом ответе или превышении лимита.
        """
        text = prompt if isinstance(prompt, str) else json.dumps(prompt, ensure_ascii=False)
        instruction = ("Improve only the short English guidance for classifying Russian tickets. "
                       "The label definitions, conflict resolution rules, and label-only output format are fixed. "
                       "Do not repeat full examples or change the taxonomy. Follow the requested code-block format.")
        call_limit = 1 if self.one_iteration else REFLECTION_CAP
        if self.calls >= call_limit or len((instruction + text).encode()) > INPUT_LIMIT:
            raise GatewayError("Достигнут предел рефлексивных запросов GEPA.")
        self.calls += 1
        reply = self.client.call(self.model, instruction, text, 512, "gepa_reflection")
        if reply.status == 0:
            self.client.blocked_reason = f"Нет HTTP-ответа на рефлексию GEPA (код curl {reply.transport_code})."
            raise GatewayError(self.client.blocked_reason)
        if reply.status != 200 or not reply.text or reply.stop in ("max_tokens", "refusal"):
            self.client.blocked_reason = f"Несовместимый ответ модели рефлексии (HTTP {reply.status})."
            raise GatewayError(self.client.blocked_reason)
        self.successes += 1
        return reply.text

    def stop(self, state: GEPAState) -> bool:
        """Остановить GEPA на границе итераций, не прерывая текущую проверку.

        Args:
            state (GEPAState): Состояние, переданное standalone GEPA.

        Returns:
            bool: Истина по окончании шага пилота или при исчерпании бюджета.
        """
        return (self.client.blocked_reason is not None or (self.one_iteration and state.i >= 1)
                or self.calls >= REFLECTION_CAP or self.adapter.evals >= 90)


def optimize_guide(client: Gateway, train: list[Example], dev: list[Example],
                   fingerprint: str, output: Path, reflection_model: str, *,
                   pilot_run: bool = False) -> str | None:
    """Подобрать подсказку по train/dev; отдельный тест функция не принимает.

    Args:
        client (Gateway): Клиент-измеритель.
        train (list[Example]): Образцы обратной связи, часть train.
        dev (list[Example]): Примеры выбора кандидата, часть dev.
        fingerprint (str): Контрольная сумма бенчмарка для артефакта.
        output (Path): Каталог результатов.
        reflection_model (str): Модель для предложения правок.
        pilot_run (bool): Один шаг GEPA с проверкой на одном dev-примере на класс.

    Returns:
        str | None: Выбранная инструкция либо None при незавершённой оптимизации.

    Raises:
        GatewayError: При неверной части данных, несовместимом артефакте, сбое
            рефлексии или остановке шлюза по доступу/429.
    """
    if not train or not dev or any(row.split != "train" for row in train) or any(row.split != "dev" for row in dev):
        raise GatewayError("GEPA принимает только train и dev.")
    validation = dev
    if pilot_run:
        by_label: dict[str, Example] = {}
        for row in sorted(dev, key=lambda row: row.id):
            by_label.setdefault(row.label, row)
        if not all(label in by_label for label in LABELS):
            raise GatewayError("Для пилота GEPA требуется один dev-пример каждого класса.")
        validation = [by_label[label] for label in LABELS]
    file = output / ("gepa-pilot.json" if pilot_run else "gepa.json")
    if file.exists():
        result = json.loads(file.read_text(encoding="utf-8"))
        if result.get("fingerprint") != fingerprint:
            raise GatewayError("Сохранённая оптимизация относится к другому бенчмарку.")
        return result.get("guide") if result.get("status") == "complete" else None
    adapter = AnnotationAdapter(client)
    reflect = Reflection(client, reflection_model, adapter, one_iteration=pilot_run)
    seconds = time.perf_counter()
    first_attempt = client.count + 1
    metric_budget = 2 * len(validation) + 6 if pilot_run else 90
    record: dict[str, object] = {
        "fingerprint": fingerprint, "reflection_model": reflection_model, "pilot": pilot_run,
        "validation_ids": [example.id for example in validation], "metric_budget": metric_budget,
    }
    try:
        optimized = gepa.optimize(seed_candidate={"guide": GUIDE}, trainset=train, valset=validation,
                                  adapter=adapter, reflection_lm=reflect, reflection_minibatch_size=3,
                                  max_metric_calls=metric_budget, stop_callbacks=reflect.stop,
                                  skip_perfect_score=False, acceptance_criterion="strict_improvement",
                                  logger=QuietLogger(), seed=42, use_merge=False, display_progress_bar=False)
        if client.blocked_reason is not None:
            raise GatewayError(client.blocked_reason)
        if reflect.successes == 0:
            raise GatewayError("GEPA завершилась без успешного рефлексивного ответа.")
        selected = optimized.best_candidate["guide"]
        if not 0 < len(selected) <= GUIDE_LIMIT:
            raise GatewayError("Некорректная длина выбранной подсказки GEPA.")
        record.update(status="complete", guide=selected, changed=selected != GUIDE,
                      n_candidates=optimized.num_candidates, val_scores=optimized.val_aggregate_subscores)
    except GatewayError as error:
        record.update(status="incomplete", reason=str(error))
    except (ValueError, RuntimeError, IndexError, KeyError) as error:
        record.update(status="incomplete", reason=type(error).__name__)
    finally:
        record.update(seconds=round(time.perf_counter() - seconds, 6), evals=adapter.evals,
                      reflection_calls=reflect.calls, reflection_successes=reflect.successes,
                      first_attempt=first_attempt, last_attempt=client.count)
        write_json(file, record)
    print(f"GEPA: {record.get('status')}; {adapter.evals} оценок и {reflect.calls} рефлексий.", flush=True)
    if record.get("status") != "complete":
        # GEPA может перехватить ошибку шага; блокировка должна остановить весь сетевой прогон.
        if client.blocked_reason is not None:
            raise GatewayError(client.blocked_reason)
        return None
    return str(record["guide"])
