"""Офлайн-проверки разбиения, формата ответа и лимитов шлюза."""

import sys
from pathlib import Path

import pytest
from _pytest.monkeypatch import MonkeyPatch

import experiment
import gateway
from experiment import classify
from labeling import VARIANTS, Example, load_dataset, parse_labels, system_prompt, user_message

LAB = Path(__file__).resolve().parents[1]


def test_data_and_prompt_without_labels() -> None:
    """Проверить размеры и совпадение входа при смене языка промпта."""
    parts = load_dataset(LAB / "data/benchmark.tsv")
    assert {split: len(items) for split, items in parts.items()} == {"train": 20, "dev": 20, "test": 40}
    example = [parts["test"][0]]
    assert user_message(example, VARIANTS[0]) == user_message(example, VARIANTS[1]) == example[0].text
    assert system_prompt(VARIANTS[0]) != system_prompt(VARIANTS[1])


def test_label_formats() -> None:
    """Проверить запрет лишнего текста и корректную привязку пакетных меток."""
    assert parse_labels("DELIVERY\n", ("x",), "compact") == {"x": "DELIVERY"}
    assert parse_labels("DELIVERY because...", ("x",), "compact") == {}
    assert parse_labels('{"label":"RETURN","reason":"Просит обмен."}', ("x",), "explain") == {"x": "RETURN"}
    assert parse_labels('{"label":"RETURN","reason":""}', ("x",), "explain") == {}
    assert parse_labels('{"y":"RETURN","x":"PAYMENT"}', ("x", "y"), "batch") == {"x": "PAYMENT", "y": "RETURN"}
    assert parse_labels('{"y":"RETURN","y":"PAYMENT"}', ("y",), "batch") == {}
    assert parse_labels('{"z":"RETURN","x":"PAYMENT"}', ("x",), "batch") == {}
    assert parse_labels('{"y":"OTHER"}', ("x", "y"), "batch") == {"y": "OTHER"}
    fenced = '```json\n{"x":"DELIVERY"}\n```'
    assert parse_labels(fenced, ("x",), "batch") == {}
    assert parse_labels(fenced, ("x",), "batch", unwrap=True) == {"x": "DELIVERY"}
    assert parse_labels('extra\n' + fenced, ("x",), "batch", unwrap=True) == {}
    assert parse_labels(fenced + '\n' + fenced, ("x",), "batch", unwrap=True) == {}
    assert parse_labels('```json\n{"x":"DELIVERY","x":"RETURN"}\n```',
                        ("x",), "batch", unwrap=True) == {}
    assert parse_labels('```json\n{"x":"DELIVERY","z":"RETURN"}\n```',
                        ("x",), "batch", unwrap=True) == {}
    assert parse_labels('```json\n{"x":"UNKNOWN"}\n```', ("x",), "batch", unwrap=True) == {}


def test_classify_compares_parsers_in_one_request(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """Проверить два разбора одного ответа при неизменных промпте и данных.

    Args:
        tmp_path (Path): Временный каталог журнала запросов.
        monkeypatch (MonkeyPatch): Подмена HTTP-вызова для офлайн-теста.
    """
    strict, unwrap = VARIANTS[-2:]
    examples = [Example("x", "dev", "delivery", "DELIVERY", "Когда доставят заказ?")]
    assert system_prompt(strict) == system_prompt(unwrap)
    assert user_message(examples, strict) == user_message(examples, unwrap)
    dummy = gateway.Reply(200, '```json\n{"x":"DELIVERY"}\n```', "end_turn", gateway.MODELS[0],
                          {"input_tokens": 30, "output_tokens": 12}, 0.1)
    monkeypatch.setattr(gateway, "post", lambda *args: dummy)
    with gateway.Gateway("offline-token", tmp_path / "ledger.jsonl", limit=1, interval=0) as client:
        [result] = classify(client, examples, unwrap, "test")
        assert client.count == 1
    assert result["predicted"] == "DELIVERY"
    assert result["strict_predicted"] is None


def test_secondary_model_requires_explicit_dev_choice(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """Не расходовать бюджет сравнительной модели по умолчанию на dev.

    Args:
        tmp_path (Path): Каталог для временного журнала и пилота.
        monkeypatch (MonkeyPatch): Подмена CLI, окружения и запусков серий.
    """
    monkeypatch.setattr(experiment, "OUT", tmp_path)
    monkeypatch.setenv("LLM_API_ENDPOINT", "https://api.example.invalid/v1/messages")
    monkeypatch.setenv("GATEWAY_TOKEN", "offline-token")
    experiment.write_json(tmp_path / "pilot.json", {model: {"ok": True} for model in gateway.MODELS})
    stages: list[str] = []
    monkeypatch.setattr(experiment, "run_series", lambda *args: stages.append(args[1]))
    cli = ["experiment.py", "run", "--phase", "dev"]
    monkeypatch.setattr(sys, "argv", cli)
    experiment.main()
    assert "dev__comparison_compact" not in stages
    stages.clear()
    monkeypatch.setattr(sys, "argv", [*cli, "--variant", "comparison_compact"])
    experiment.main()
    assert stages == ["dev__comparison_compact"]


@pytest.mark.parametrize("value", ["", "http://api.example.invalid/v1/messages",
                                    "https://someone@api.example.invalid/v1/messages",
                                    "https://api.example.invalid/v1/messages?param=value"])
def test_load_endpoint_rejects_invalid_addresses(value: str, monkeypatch: MonkeyPatch) -> None:
    """Отклонить отсутствующий адрес, открытый HTTP и лишние части URL.

    Args:
        value (str): Недопустимое значение переменной окружения.
        monkeypatch (MonkeyPatch): Подмена переменной окружения для офлайн-теста.
    """
    monkeypatch.setenv("LLM_API_ENDPOINT", value)
    with pytest.raises(gateway.GatewayError, match="LLM_API_ENDPOINT"):
        gateway.load_endpoint()


def test_usage() -> None:
    """Не превращать пропущенные или неверные счётчики в нули."""
    assert gateway.parse_usage({"input_tokens": 30, "output_tokens": 2, "cache_read_input_tokens": 4}) == {
        "input_tokens": 30, "output_tokens": 2, "cache_read_input_tokens": 4,
    }
    assert gateway.parse_usage({"input_tokens": 30}) is None
    assert gateway.parse_usage({"input_tokens": True, "output_tokens": 2}) is None
    assert gateway.retry_seconds("17") == 17


def test_budget_persists(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """Сохранить использованный бюджет между запусками; исключить токен из журнала.

    Args:
        tmp_path (Path): Временный каталог pytest.
        monkeypatch (MonkeyPatch): Подмена HTTP-вызова для офлайн-теста.
    """
    dummy = gateway.Reply(200, "OTHER", "end_turn", gateway.MODELS[0], {"input_tokens": 4, "output_tokens": 1}, 0.1)
    monkeypatch.setattr(gateway, "post", lambda *args: dummy)
    ledger = tmp_path / "ledger.jsonl"
    with gateway.Gateway("offline-token", ledger, limit=1, interval=0) as client:
        assert client.call(gateway.MODELS[0], "instruction", "message", 24, "test") == dummy
    with gateway.Gateway("offline-token", ledger, limit=1, interval=0) as client:
        with pytest.raises(gateway.GatewayError, match="общий лимит"):
            client.call(gateway.MODELS[0], "instruction", "message", 24, "test")
    assert "offline-token" not in ledger.read_text()


def test_retry_after_stops_before_long_wait(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """Остановить серию после длинного Retry-After, не делая второй запрос.

    Args:
        tmp_path (Path): Временный каталог pytest.
        monkeypatch (MonkeyPatch): Подмена транспорта ответом с 429.
    """
    dummy = gateway.Reply(429, "", None, None, None, 0.1, retry_after=61)
    monkeypatch.setattr(gateway, "post", lambda *args: dummy)
    with gateway.Gateway("offline-token", tmp_path / "429.jsonl", interval=0) as client:
        with pytest.raises(gateway.GatewayError, match="429"):
            client.call(gateway.MODELS[0], "instruction", "message", 24, "test")
        assert client.count == 1
