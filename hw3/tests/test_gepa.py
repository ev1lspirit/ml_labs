"""Проверки реальной библиотеки GEPA с подменённым сетевым транспортом."""

import json
from pathlib import Path

import pytest
from _pytest.monkeypatch import MonkeyPatch

import gateway
from labeling import GUIDE, load_dataset
from optimize import AnnotationAdapter, Reflection, optimize_guide

LAB = Path(__file__).resolve().parents[1]


def test_holdout_rejected(tmp_path: Path) -> None:
    """Отклонить доступ тюнера к test ещё до вызова шлюза.

    Args:
        tmp_path (Path): Временный каталог pytest.
    """
    parts = load_dataset(LAB / "data/benchmark.tsv")
    client = gateway.Gateway("offline-token", tmp_path / "absent.jsonl")
    adapter = AnnotationAdapter(client)
    with pytest.raises(gateway.GatewayError, match="отложенному тесту"):
        adapter.evaluate(parts["test"][:1], {"guide": GUIDE})
    assert adapter.evals == 0


@pytest.mark.parametrize("pilot_run", [False, True])
def test_gepa_selects_improvement(tmp_path: Path, monkeypatch: MonkeyPatch, pilot_run: bool) -> None:
    """Запустить GEPA с игрушечной обратной связью, тестовые тексты недоступны.

    Args:
        tmp_path (Path): Временный каталог для журнала и результата.
        monkeypatch (MonkeyPatch): Подмена HTTP-вызова для офлайн-теста.
        pilot_run (bool): Проверять режим одного шага вместо полного отбора.
    """
    parts = load_dataset(LAB / "data/benchmark.tsv")
    labels = {row.text: row.label for key in ("train", "dev") for row in parts[key]}
    hint = "Follow the verified routing rule."

    def reply(token: str, model: str, system: str, user: str, max_tokens: int) -> gateway.Reply:
        """Вернуть контролируемый ответ без внешнего запроса.

        Args:
            token (str): Фиктивный токен.
            model (str): Имя фиктивной модели.
            system (str): Текущий промпт.
            user (str): Текст задачи либо рефлексивного запроса.
            max_tokens (int): Лимит ответа; 512 означает рефлексию.

        Returns:
            gateway.Reply: Игрушечная метка либо кандидат GEPA.
        """
        if max_tokens == 512:
            assert all(row.text not in user for row in parts["test"])
            text = f"```\n{hint}\n```"
        else:
            assert user in labels
            text = labels[user] if hint in system else "OTHER"
        return gateway.Reply(200, text, "end_turn", model, {"input_tokens": 30, "output_tokens": 2}, 0.01)

    monkeypatch.setattr(gateway, "post", reply)
    with gateway.Gateway("offline-token", tmp_path / "ledger.jsonl", interval=0) as client:
        selected = optimize_guide(client, parts["train"], parts["dev"], "fixture", tmp_path,
                                  gateway.MODELS[0], pilot_run=pilot_run)
    assert selected == hint
    assert client.count <= (17 if pilot_run else 126)
    artifact = tmp_path / ("gepa-pilot.json" if pilot_run else "gepa.json")
    result = json.loads(artifact.read_text(encoding="utf-8"))
    assert len(result["validation_ids"]) == (5 if pilot_run else 20)
    if pilot_run:
        assert result["reflection_calls"] == result["reflection_successes"] == 1
        assert not (tmp_path / "gepa.json").exists()


def test_reflection_timeout_stops_outbound_attempts(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """После тайм-аута рефлексии не начинать следующие запросы этой серии.

    Args:
        tmp_path (Path): Каталог для временного журнала.
        monkeypatch (MonkeyPatch): Подмена HTTP-вызова тайм-аутом curl.
    """
    timeout = gateway.Reply(0, "", None, None, None, 8.0, transport_code=28)
    monkeypatch.setattr(gateway, "post", lambda *args: timeout)
    with gateway.Gateway("offline-token", tmp_path / "ledger.jsonl", interval=0) as client:
        reflect = Reflection(client, gateway.MODELS[0], AnnotationAdapter(client), one_iteration=True)
        with pytest.raises(gateway.GatewayError, match="код curl 28"):
            reflect("synthetic feedback")
        with pytest.raises(gateway.GatewayError, match="код curl 28"):
            client.call(gateway.MODELS[0], "instruction", "synthetic ticket", 30, "gepa_eval")
        assert client.count == 1
        assert reflect.successes == 0
