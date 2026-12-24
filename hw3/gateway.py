"""Измеряемые запросы к шлюзу: токен в памяти, общий лимит на попытки."""

from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from types import TracebackType

MODELS = ("gemini-4-hydrogen", "gpt-6.2-sol")
MAX_ATTEMPTS = 550
OUTPUT_GUARD = 2048
OUTPUT_BUDGET = 55_000
SECONDARY_ATTEMPTS = 42
_MARKER = "\nLAB_HTTP_META:"


class GatewayError(RuntimeError):
    """Ошибка доступа, несовместимого ответа или превышения бюджета попыток."""


@dataclass(frozen=True)
class Reply:
    """Результат одной попытки без необработанных заголовков и ошибок.

    Args:
        status (int): Код HTTP, либо 0, если ответ не получен.
        text (str): Видимый текст ответа, без размышлений.
        stop (str | None): Код причины остановки, если известен.
        served_model (str | None): Идентификатор модели из ответа.
        usage (dict[str, int] | None): Счётчики шлюза либо None при их отсутствии.
        elapsed (float): Полное время HTTP-вызова в секундах.
        retry_after (float | None): Пауза до допустимого повтора в секундах.
        transport_code (int): Код выхода curl, -1 при исключении транспорта.
    """

    status: int
    text: str
    stop: str | None
    served_model: str | None
    usage: dict[str, int] | None
    elapsed: float
    retry_after: float | None = None
    transport_code: int = 0


def load_endpoint() -> str:
    """Проверить адрес API, заданный пользователем в окружении.

    Returns:
        str: HTTPS-адрес `/v1/messages` без параметров и учётных данных.

    Raises:
        GatewayError: Если `LLM_API_ENDPOINT` отсутствует или имеет неверный формат.
    """
    value = os.environ.get("LLM_API_ENDPOINT", "").strip()
    if re.fullmatch(r"https://[a-zA-Z0-9.-]+(?::[0-9]{1,5})?/v1/messages", value) is None:
        raise GatewayError("Задайте LLM_API_ENDPOINT: полный HTTPS-адрес /v1/messages без параметров.")
    return value


def load_token(clipboard: bool) -> str:
    """Взять токен из буфера либо переменной GATEWAY_TOKEN в память процесса.

    Args:
        clipboard (bool): Использовать буфер обмена macOS вместо переменной.

    Returns:
        str: Bearer-токен без пробельных символов.

    Raises:
        GatewayError: Если токен не задан, буфер недоступен или формат некорректен.
    """
    if clipboard:
        try:
            proc = subprocess.run(["/usr/bin/pbpaste"], capture_output=True, timeout=5, check=False)
            value = proc.stdout.decode("ascii", errors="replace").strip() if proc.returncode == 0 else ""
        except (OSError, subprocess.TimeoutExpired):
            value = ""
    else:
        value = os.environ.get("GATEWAY_TOKEN", "").strip()
    if re.fullmatch(r"[A-Za-z0-9._~+\-/=]{8,4096}", value) is None:
        raise GatewayError("Не найден Bearer-токен в указанном источнике. Не вставляйте ключ в логи или чат.")
    return value


def parse_usage(data: object) -> dict[str, int] | None:
    """Прочитать только документируемые счётчики токенов из ответа.

    Args:
        data (object): Значение JSON-поля usage.

    Returns:
        dict[str, int] | None: Фактические счётчики либо None, если базовых полей нет.
    """
    if not isinstance(data, dict):
        return None
    names = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
    result = {key: data[key] for key in names if type(data.get(key)) is int and data[key] >= 0}
    return result if all(key in result for key in names[:2]) else None


def retry_seconds(value: str) -> float | None:
    """Разобрать Retry-After в секундах или в формате HTTP-даты.

    Args:
        value (str): Строковое значение заголовка.

    Returns:
        float | None: Число секунд до повтора либо None при неизвестном формате.
    """
    try:
        if re.fullmatch(r"[0-9]{1,9}", value):
            return float(value)
        stamp = parsedate_to_datetime(value)
        if stamp.tzinfo is not None:
            return max(0.0, stamp.timestamp() - time.time())
    except (ValueError, TypeError, OverflowError):
        pass
    return None


def post(token: str, model: str, system: str, user: str, max_tokens: int) -> Reply:
    """Выполнить один POST; передать Authorization через stdin, не в аргументах.

    Args:
        token (str): Bearer-токен для API, указанного в `LLM_API_ENDPOINT`.
        model (str): Идентификатор модели на шлюзе.
        system (str): Системная инструкция.
        user (str): Синтетический запрос или запрос оптимизации.
        max_tokens (int): Верхний предел длины ответа.

    Returns:
        Reply: Разобранный ответ либо результат ошибки без тела и заголовков доступа.

    Raises:
        GatewayError: Если не задан допустимый адрес API.
    """
    endpoint = load_endpoint()
    payload = json.dumps({
        "model": model, "max_tokens": max_tokens, "system": system,
        "messages": [{"role": "user", "content": user}],
    }, ensure_ascii=False, separators=(",", ":"))
    argv = [
        "/usr/bin/curl", "-q", "-sS", "--fail-with-body", "--proto", "=https",
        "--connect-timeout", "8", "--max-time", "40", "--header", "@-",
        "--header", "Content-Type: application/json", "--header", "anthropic-version: 2023-06-01",
        "--data-binary", payload, "--write-out", _MARKER + "%{http_code}\t%header{retry-after}\n", endpoint,
    ]
    started = time.perf_counter()
    env = dict(os.environ)
    env.pop("GATEWAY_TOKEN", None)
    try:
        proc = subprocess.run(argv, input=f"Authorization: Bearer {token}\n".encode(),
                              capture_output=True, timeout=45, env=env, check=False)
    except (subprocess.TimeoutExpired, OSError):
        return Reply(0, "", None, None, None, time.perf_counter() - started, transport_code=-1)
    elapsed = time.perf_counter() - started
    body, sep, meta = proc.stdout.decode("utf-8", errors="replace").rpartition(_MARKER)
    code, _, retry = meta.rstrip("\r\n").partition("\t")
    status = int(code) if sep and re.fullmatch(r"[0-9]{3}", code) else 0
    if proc.returncode != 0 or status != 200:
        return Reply(status, "", None, None, None, elapsed, retry_seconds(retry), proc.returncode)
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return Reply(status, "", None, None, None, elapsed)
    if not isinstance(data, dict) or not isinstance(data.get("content"), list):
        return Reply(status, "", None, None, None, elapsed)
    text = "".join(block["text"] for block in data["content"] if isinstance(block, dict)
                   and block.get("type") == "text" and isinstance(block.get("text"), str))
    served = data.get("model")
    stop = data.get("stop_reason")
    # Не сохраняем произвольные строки из метаданных или вывод с токеном.
    if token in text:
        text = ""
    if not isinstance(served, str) or token in served or re.fullmatch(r"[\w./:@\-]{1,160}", served) is None:
        served = None
    if stop not in ("end_turn", "max_tokens", "stop_sequence", "refusal", "tool_use", "pause_turn"):
        stop = None
    return Reply(status, text, stop, served, parse_usage(data.get("usage")), elapsed)


class Gateway:
    """Один последовательный клиент с журналом, блокировкой и общим лимитом.

    Args:
        token (str): Токен только для заданного шлюза.
        ledger (Path): Путь для общего JSONL-журнала попыток этого эксперимента.
        limit (int): Допустимое суммарное число HTTP-попыток, не более 550.
        interval (float): Минимальный интервал между началами попыток в секундах.
    """

    def __init__(self, token: str, ledger: Path, limit: int = MAX_ATTEMPTS, interval: float = 0.5) -> None:
        if not 1 <= limit <= MAX_ATTEMPTS or interval < 0:
            raise ValueError("Лимит должен быть от 1 до 550, интервал — неотрицательным.")
        self._token = token
        self.ledger = ledger
        self.limit = limit
        self.interval = interval
        self.count = 0
        self._output = 0
        self._secondary = 0
        self.blocked_reason: str | None = None
        self._last_start = 0.0
        self._file = None

    def __enter__(self) -> Gateway:
        """Заблокировать журнал и восстановить число начатых попыток.

        Returns:
            Gateway: Клиент с открытым журналом.

        Raises:
            GatewayError: Если журнал занят или повреждён.
        """
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        fp = self.ledger.open("a+", encoding="utf-8")
        try:
            fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fp.seek(0)
            rows = [json.loads(line) for line in fp]
            self.count = sum(row.get("event") == "attempt" for row in rows)
            self._secondary = sum(row.get("event") == "attempt" and row.get("model") == MODELS[1] for row in rows)
            self._output = sum((row.get("usage") or {}).get("output_tokens", 0) for row in rows
                               if row.get("event") == "reply")
        except (BlockingIOError, json.JSONDecodeError, AttributeError) as err:
            fp.close()
            raise GatewayError("Журнал занят другим запуском либо повреждён.") from err
        self._file = fp
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 traceback: TracebackType | None) -> None:
        """Закрыть журнал и снять блокировку, не подавляя ошибку.

        Args:
            exc_type (type[BaseException] | None): Тип ошибки внутри блока.
            exc (BaseException | None): Ошибка внутри блока.
            traceback (TracebackType | None): Стек ошибки.
        """
        if self._file is not None:
            self._file.close()
            self._file = None
        self._token = ""

    def _record(self, fields: dict[str, object]) -> None:
        """Добавить безопасную запись в открытый журнал.

        Args:
            fields (dict[str, object]): Метаданные без текста запроса и Bearer.

        Raises:
            GatewayError: Если журнал не открыт.
        """
        if self._file is None:
            raise GatewayError("Откройте Gateway через with.")
        self._file.write(json.dumps(fields, ensure_ascii=False) + "\n")
        self._file.flush()

    def call(self, model: str, system: str, user: str, max_tokens: int, stage: str,
             ids: tuple[str, ...] = ()) -> Reply:
        """Сделать запрос с учётом бюджета и максимум одним повтором на 429.

        Args:
            model (str): Одна из двух разрешённых моделей.
            system (str): Системная инструкция.
            user (str): Вход запроса.
            max_tokens (int): Лимит ответа, от 1 до 512.
            stage (str): Идентификатор стадии для журнала.
            ids (tuple[str, ...]): Идентификаторы обрабатываемых записей.

        Returns:
            Reply: Ответ последней фактической попытки.

        Raises:
            GatewayError: При остановке по лимиту, отказе доступа или повторном 429.
            ValueError: Если модель или лимит ответа вне заданного эксперимента.
        """
        if model not in MODELS or not 1 <= max_tokens <= 512:
            raise ValueError("Модель или лимит ответа вне эксперимента.")
        if self.blocked_reason is not None:
            raise GatewayError(self.blocked_reason)
        for retry in range(2):
            if self.count >= self.limit:
                raise GatewayError(f"Достигнут общий лимит: {self.limit} попыток.")
            if self._output >= OUTPUT_BUDGET:
                raise GatewayError("Достигнут предел учтённых выходных токенов.")
            if model == MODELS[1] and self._secondary >= SECONDARY_ATTEMPTS:
                raise GatewayError("Достигнут предел попыток сравнительной модели.")
            time.sleep(max(0.0, self.interval - (time.perf_counter() - self._last_start)))
            self.count += 1
            self._secondary += int(model == MODELS[1])
            self._last_start = time.perf_counter()
            stamp = datetime.now(timezone.utc).isoformat()
            common = {"attempt": self.count, "utc": stamp, "stage": stage, "model": model, "ids": ids}
            self._record(dict(common, event="attempt", max_tokens=max_tokens))
            result = post(self._token, model, system, user, max_tokens)
            self._record(dict(common, event="reply", status=result.status,
                              transport_code=result.transport_code, seconds=round(result.elapsed, 6),
                              served_model=result.served_model, stop=result.stop, usage=result.usage))
            if result.usage is not None:
                self._output += result.usage["output_tokens"]
                if result.usage["output_tokens"] > OUTPUT_GUARD:
                    self.blocked_reason = "Неожиданно большой расход выходных токенов; серия остановлена."
                    raise GatewayError(self.blocked_reason)
            if result.status in (401, 403):
                self.blocked_reason = f"Шлюз отклонил доступ (HTTP {result.status})."
                raise GatewayError(self.blocked_reason)
            if result.status != 429:
                return result
            delay = 20.0 if result.retry_after is None else max(0.5, result.retry_after)
            if retry or delay > 30:
                self.blocked_reason = "Серия остановлена из-за ограничения шлюза (HTTP 429)."
                raise GatewayError(self.blocked_reason)
            time.sleep(delay)
        raise AssertionError("Недостижимая ветвь после обработки повторов.")
