"""pplx-decider-flash: prompt protocol, detection, serving.

No weights are loaded: the processor is a stub and the backbone returns known hidden states.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient

from strands_decider import pplx, server
from strands_decider.schema import ChoiceQuestion, NoulQuestion, ScoreQuestion, SystemOneRequest


class StubTokenizer:
    pad_token_id = 0
    all_special_tokens = (pplx.MARKER, pplx.SEPARATOR, "<|im_start|>")

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == pplx.MARKER:
            return [1000]
        if text == pplx.SEPARATOR:
            return [1001]
        tokens: list[int] = []
        i = 0
        while i < len(text):
            if text.startswith(pplx.MARKER, i):
                tokens.append(1000)
                i += len(pplx.MARKER)
            elif text.startswith(pplx.SEPARATOR, i):
                tokens.append(1001)
                i += len(pplx.SEPARATOR)
            else:
                tokens.append(ord(text[i]))
                i += 1
        return tokens

    def convert_ids_to_tokens(self, token_id: int) -> str:
        if token_id == 1000:
            return pplx.MARKER
        if token_id == 1001:
            return pplx.SEPARATOR
        return str(token_id)


class StubProcessor:
    tokenizer = StubTokenizer()

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        content = messages[-1]["content"][-1]["text"]
        if not add_generation_prompt:
            return "SYS\n" + content
        return content + ("\n" if add_generation_prompt else "")

    def __call__(self, text, return_tensors="pt"):
        body = text[0]
        ids = torch.tensor([self.tokenizer.encode(body)])
        return {"input_ids": ids}


class StubBackbone(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0
        self.weight = torch.nn.Parameter(torch.zeros(()))

    def forward(self, input_ids, use_cache=False):
        self.calls += 1
        hidden = torch.zeros(*input_ids.shape, 4)
        hidden[..., 1] = 1.0
        return SimpleNamespace(last_hidden_state=hidden)


class StubReadout(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))

    def forward(self, hidden):
        logits = torch.zeros(*hidden.shape[:-1], pplx.MAX_OPTIONS)
        logits[..., 1] = 5.0  # code B
        return logits


def _codes() -> list[str]:
    codes = [chr(ord("A") + i) for i in range(26)]
    codes += [a + b for a in "ABCDEFGHI" for b in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
    return codes[: pplx.MAX_OPTIONS]


def _engine(protocol_version: int = 3) -> pplx.PplxEngine:
    return pplx.PplxEngine(
        StubBackbone(),
        StubReadout(),
        StubProcessor(),
        _codes(),
        pplx.PplxEngineConfig(
            device="cpu",
            model_name=(
                "pplx-decider-flash-v1.3" if protocol_version == 4 else "pplx-decider-flash-v1.2"
            ),
            temperature=1.0,
            protocol_version=protocol_version,
            max_length=pplx.DEFAULT_MAX_LENGTH_V4
            if protocol_version == 4
            else pplx.DEFAULT_MAX_LENGTH,
        ),
    )


def test_choice_options_keep_names_and_none_descriptions():
    keys, texts = pplx.options_of(
        ChoiceQuestion(instructions="?", criteria={"lift": "Raise it.", "done": None})
    )
    assert keys == ["lift", "done"]
    assert texts == ["lift: Raise it.", "done"]


def test_noul_options_are_false_then_true():
    keys, texts = pplx.options_of(NoulQuestion(instructions="?"))
    assert keys == ["false", "true"]
    assert texts == ["No / false", "Yes / true"]


def test_engine_answers_every_question_in_one_forward():
    engine = _engine()
    response = engine.evaluate(
        SystemOneRequest(
            state="s",
            questions={
                "skill": ChoiceQuestion(instructions="?", criteria={"x": None, "y": None}),
                "ok": NoulQuestion(instructions="?"),
                "grip": ScoreQuestion(instructions="?", criteria=["low", "high"]),
            },
        )
    )
    assert engine.backbone.calls == 1
    assert response.answers["skill"].choice == "y"
    assert response.answers["ok"].noul > 0.5
    assert response.answers["grip"].score > 0.5


def test_v13_separate_mode_runs_one_sequence_per_question():
    engine = _engine(4)
    response = engine.evaluate(
        SystemOneRequest(
            state="s",
            questions={
                "skill": ChoiceQuestion(instructions="?", criteria={"x": None, "y": None}),
                "ok": NoulQuestion(instructions="?"),
            },
        )
    )
    assert engine.backbone.calls == 2
    assert response.answers["skill"].choice == "y"
    assert response.answers["ok"].noul > 0.5
    assert engine.health_fields()["mode"] == "separate"


def test_images_are_refused():
    with pytest.raises(ValueError, match="images"):
        _engine().evaluate(
            SystemOneRequest(
                state="s", questions={"q": NoulQuestion(instructions="?")}, images=["x"]
            )
        )


def test_detection(tmp_path):
    good = tmp_path / "p"
    good.mkdir()
    (good / pplx.JOINT_CONFIG).write_text(json.dumps(pplx.PROTOCOL))
    (good / pplx.DECISION_CONFIG).write_text("{}")
    (good / pplx.READOUT).write_bytes(b"x")
    assert pplx.resolve(str(good)) == str(good)
    (good / pplx.JOINT_CONFIG).write_text(json.dumps(pplx.PROTOCOL_V4))
    assert pplx.is_pplx(str(good))
    (good / "strands_decider_config.json").write_text("{}")
    assert not pplx.is_pplx(str(good))


def test_a_hub_id_that_cannot_be_fetched_is_not_pplx(monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(pplx, "hf_hub_download", fail)
    assert not pplx.is_pplx("org/not-there")


def test_server_serves_a_pplx_engine():
    engine = _engine()
    app = server.create_app(
        "perplexity-ai/pplx-decider-flash-v1.2", device="cpu", build_engine=lambda: engine
    )
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["base_model"] == "pplx-decider-flash-v1.2"
        body = {
            "state": "s",
            "questions": {
                "q": {"type": "choice", "instructions": "?", "criteria": {"x": None, "y": None}}
            },
        }
        answer = client.post("/v1/systemone", json=body).json()
        assert answer["model"] == "pplx-decider-flash-v1.2"
        assert answer["answers"]["q"]["choice"] == "y"
