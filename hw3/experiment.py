"""Запуск сравнения промптов, моделей и временных окон через шлюз."""

from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from gateway import MAX_ATTEMPTS, MODELS, Gateway, GatewayError, load_endpoint, load_token
from labeling import GUIDE, VARIANTS, Example, Variant, load_dataset, parse_labels, system_prompt, user_message

LAB = Path(__file__).resolve().parent
DATA = LAB / "data/benchmark.tsv"
OUT = LAB / "results"
WINDOWS = {"early": (2, 4), "late": (15, 17)}
PILOT_TEXT = "Курьер успеет доставить посылку сегодня или перенесёт доставку на завтра?"
INPUT_LIMIT = 12_000
# Девять коротких проб availability есть в model-probes.csv, но не в requests.jsonl.
PRIOR_AVAILABILITY_ATTEMPTS = 9


def write_json(path: Path, data: object) -> None:
    """Атомарно сохранить JSON-результат без учётных данных.

    Args:
        path (Path): Имя выходного файла.
        data (object): Сериализуемые метрики, метки либо конфигурация.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def classify(client: Gateway, examples: list[Example], variant: Variant, stage: str,
             guide: str = GUIDE) -> list[dict[str, object]]:
    """Получить метки для одного запроса, не отправляя эталонные ответы.

    Args:
        client (Gateway): Считающий попытки клиент.
        examples (list[Example]): От одного до четырёх обращений.
        variant (Variant): Промпт, формат и модель текущего сравнения.
        stage (str): Имя стадии для артефактов.
        guide (str): Дополнительная инструкция, оптимизируемая GEPA.

    Returns:
        list[dict[str, object]]: По каждой записи — итоговая и строгая метки
            из одного ответа, либо None для меток, не прошедших проверку.

    Raises:
        GatewayError: Если запрос выходит за пределы бюджета или длины.
    """
    ids = tuple(item.id for item in examples)
    system = system_prompt(variant, guide)
    message = user_message(examples, variant)
    if len((system + message).encode()) > INPUT_LIMIT:
        raise GatewayError("Слишком длинный запрос; выполнение остановлено до POST.")
    # Один и тот же потолок на одиночный запрос сохраняется для сравнений.
    reply = client.call(MODELS[variant.model_index], system, message, 192, stage, ids)
    usable = reply.status == 200 and reply.stop not in ("max_tokens", "refusal", "tool_use", "pause_turn")
    strict = parse_labels(reply.text, ids, variant.form) if usable else {}
    parsed = parse_labels(reply.text, ids, variant.form, unwrap=True) if usable and variant.unwrap else strict
    return [{"id": item.id, "reference": item.label, "predicted": parsed.get(item.id),
             "strict_predicted": strict.get(item.id), "http": reply.status, "stop": reply.stop} for item in examples]


def pilot(client: Gateway) -> dict[str, bool]:
    """Проверить формат и фактические счётчики двух согласованных моделей.

    Args:
        client (Gateway): Клиент с общим бюджетом.

    Returns:
        dict[str, bool]: Доступность счётчиков и валидного формата у каждой модели.

    Raises:
        GatewayError: Если для ограниченного пилота исчерпаны попытки или нет доступа.
    """
    prior = sum(1 for line in client.ledger.read_text(encoding="utf-8").splitlines()
                if (r := json.loads(line)).get("event") == "attempt" and r.get("stage") == "pilot")
    if prior + len(MODELS) > 6:
        raise GatewayError("Лимит пилота — 6 попыток, включая повторы.")
    before = client.count
    data: dict[str, dict[str, object]] = {}
    for model in MODELS:
        if prior + client.count - before >= 6:
            break
        # Не выделяем последнюю попытку на повтор после rate limit.
        old_limit = client.limit
        client.limit = min(old_limit, before + 6 - prior)
        try:
            reply = client.call(model, system_prompt(VARIANTS[3]), PILOT_TEXT, 192, "pilot")
        finally:
            client.limit = old_limit
        parsed = parse_labels(reply.text, ("probe",), "compact").get("probe")
        ok = (reply.status == 200 and reply.usage is not None and parsed == "DELIVERY"
              and reply.stop != "max_tokens" and reply.served_model == model)
        data[model] = {"ok": ok, "status": reply.status, "transport_code": reply.transport_code,
                       "served_model": reply.served_model, "stop": reply.stop, "usage": reply.usage,
                       "seconds": round(reply.elapsed, 6), "label": parsed}
        write_json(OUT / "pilot.json", data)
    print(json.dumps(data, ensure_ascii=False), flush=True)
    return {model: bool(row["ok"]) for model, row in data.items()}


def run_series(client: Gateway, name: str, examples: list[Example], variant: Variant,
               fingerprint: str, guide: str = GUIDE) -> None:
    """Пройти фиксированное множество примеров и сохранить даже неполный прогон.

    Args:
        client (Gateway): Клиент с общим журналом попыток.
        name (str): Имя серии; также префикс записи в журнале.
        examples (list[Example]): Оценочный набор.
        variant (Variant): Конфигурация разметки.
        fingerprint (str): Контрольная сумма набора.
        guide (str): Зафиксированная дополнительная инструкция.

    Raises:
        GatewayError: При остановке серии или несоответствии повторно используемого файла.
    """
    file = OUT / f"{name}.json"
    prompt_fingerprint = sha256(system_prompt(variant, guide).encode()).hexdigest()
    if file.exists():
        old = json.loads(file.read_text(encoding="utf-8"))
        if (old.get("fingerprint") != fingerprint or old.get("prompt_fingerprint") != prompt_fingerprint):
            raise GatewayError(f"Серия {name} существует с другими данными или промптом.")
        if old.get("complete"):
            print(f"{name}: используется сохранённый результат.", flush=True)
            return
    shuffled = examples.copy()
    random.Random(42).shuffle(shuffled)
    records: list[dict[str, object]] = []
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    first_attempt = client.count + 1
    error_streak = 0
    try:
        for start in range(0, len(shuffled), variant.batch_size):
            rows = classify(client, shuffled[start:start + variant.batch_size], variant, name, guide)
            records.extend(rows)
            status = rows[0]["http"]
            error_streak = error_streak + 1 if isinstance(status, int) and (status == 0 or status >= 500) else 0
            if error_streak >= 3:
                raise GatewayError(f"{name}: три последовательные сетевые или серверные ошибки.")
    finally:
        complete = len(records) == len(examples)
        write_json(file, {"name": name, "variant": variant.name, "model": MODELS[variant.model_index],
                          "fingerprint": fingerprint, "prompt_fingerprint": prompt_fingerprint,
                          "started_utc": started_at, "seconds": round(time.perf_counter() - started, 6),
                          "interval_s": client.interval,
                          "first_attempt": first_attempt, "last_attempt": client.count,
                          "expected": len(examples), "complete": complete, "predictions": records})
        valid = sum(row["predicted"] is not None for row in records)
        print(f"{name}: {len(records)}/{len(examples)} ответов, валидных меток {valid}.", flush=True)


def checked_pilot() -> dict[str, bool]:
    """Прочитать результаты пилота перед основным экспериментом.

    Returns:
        dict[str, bool]: Модели, прошедшие пилотную проверку.

    Raises:
        GatewayError: Если пилот не зарегистрирован или основная модель не готова.
    """
    path = OUT / "pilot.json"
    if not path.exists():
        raise GatewayError("Сначала запустите pilot и проверьте наличие usage.")
    results = json.loads(path.read_text(encoding="utf-8"))
    ok = {model: bool(results.get(model, {}).get("ok")) for model in MODELS}
    if not ok[MODELS[0]]:
        raise GatewayError(f"Пилот {MODELS[0]} не подтвердил формат ответа или наличие usage.")
    return ok


def main() -> None:
    """Выполнить один явно выбранный режим и не сохранять токен.

    Raises:
        SystemExit: Если CLI-вызов некорректен или эксперимент заблокирован.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "run", "window"))
    parser.add_argument("--clipboard", action="store_true", help="Взять токен из буфера обмена Mac.")
    parser.add_argument("--window", choices=tuple(WINDOWS), help="Фиксированное окно UTC для серии window.")
    parser.add_argument("--interval", type=float, default=18.0, help="Секунды между началами запросов (по умолчанию 18).")
    parser.add_argument("--phase", choices=("all", "dev", "tune", "test"), default="all")
    parser.add_argument("--variant", action="append", choices=[v.name for v in VARIANTS])
    parser.add_argument("--gepa-pilot", action="store_true", help="Один шаг GEPA на сокращённой dev-проверке.")
    args = parser.parse_args()
    if args.gepa_pilot and (args.mode != "run" or args.phase != "tune"):
        parser.error("--gepa-pilot применим только к run --phase tune.")
    parts = load_dataset(DATA)
    fingerprint = sha256(DATA.read_bytes()).hexdigest()
    try:
        if args.mode == "window":
            if args.window not in WINDOWS:
                parser.error("Для window нужен --window early или --window late.")
            start, end = WINDOWS[args.window]
            now = datetime.now(timezone.utc)
            if not start <= now.hour < end:
                raise GatewayError(f"Окно {args.window}: {start:02}:00–{end:02}:00 UTC. Сейчас {now:%H:%M} UTC.")
        if not 0.5 <= args.interval <= 60:
            parser.error("--interval должен лежать в диапазоне от 0,5 до 60 секунд.")
        load_endpoint()
        with Gateway(load_token(args.clipboard), OUT / "requests.jsonl",
                     limit=MAX_ATTEMPTS - PRIOR_AVAILABILITY_ATTEMPTS, interval=args.interval) as client:
            if args.mode == "pilot":
                pilot(client)
                return
            models_ok = checked_pilot()
            if args.mode == "window":
                run_series(client, f"window__{args.window}", parts["dev"], VARIANTS[3], fingerprint)
                return
            selected = tuple(v for v in VARIANTS if (v.name in args.variant if args.variant else not v.unwrap))
            if args.phase in ("all", "dev"):
                for variant in selected:
                    # Сравнительную модель на dev запускаем только по явному выбору.
                    explicit_model = args.phase == "dev" and args.variant and models_ok[MODELS[variant.model_index]]
                    if not variant.optimized and (variant.model_index == 0 or explicit_model):
                        run_series(client, f"dev__{variant.name}", parts["dev"], variant, fingerprint)
            if args.phase in ("all", "tune"):
                from optimize import optimize_guide

                optimize_guide(client, parts["train"], parts["dev"], fingerprint, OUT,
                               reflection_model=MODELS[0], pilot_run=args.gepa_pilot)
            if args.phase in ("all", "test"):
                path = OUT / "gepa.json"
                tuned = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
                guide = tuned.get("guide") if (tuned.get("status") == "complete"
                                              and tuned.get("fingerprint") == fingerprint) else None
                for variant in selected:
                    if models_ok[MODELS[variant.model_index]] and (not variant.optimized or guide is not None):
                        run_series(client, f"test__{variant.name}", parts["test"], variant, fingerprint,
                                   guide=guide if variant.optimized and guide is not None else GUIDE)
    except (GatewayError, ImportError) as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
