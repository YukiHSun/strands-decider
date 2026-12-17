"""Intern-Decision: compile, temperature, detection, serving.

No weights are loaded: the tokenizer maps the decision marker and answer symbols, and the
language model returns known logits.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient

from strands_decider import intern, server
from strands_decider.schema import ChoiceQuestion, NoulQuestion, ScoreQuestion, SystemOneRequest


class StubTokenizer:
    marker = intern.DECISION_TOKEN

    def get_added_vocab(self) -> dict[str, int]:
        return {self.marker: 1}

    def get_vocab(self) -> dict[str, int]:
        return {self.marker: 1, **{ch: 10 + i for i, ch in enumerate(intern.ANSWER_SYMBOLS)}}

    def convert_tokens_to_ids(self, token: str) -> int:
        return 1 if token == self.marker else self.get_vocab()[token]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self.get_vocab()[text]]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        return messages[-1]["content"]

    def __call__(self, text, add_special_tokens=False, return_tensors="pt"):
        # Tokenize the marker as one id and every other character as its code point.
        tokens: list[int] = []
        i = 0
        while i < len(text):
            if text.startswith(self.marker, i):
                tokens.append(1)
                i += len(self.marker)
            else:
                tokens.append(ord(text[i]))
                i += 1
        tensor = torch.tensor([tokens])
        return {"input_ids": tensor, "attention_mask": torch.ones_like(tensor)}


class StubLM(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0
        self.weight = torch.nn.Parameter(torch.zeros(()))

    def forward(self, input_ids, attention_mask=None, use_cache=False, logits_to_keep=None):
        self.calls += 1
        vocab = 80
        length = int(input_ids.shape[-1])
        logits = torch.zeros(1, length, vocab)
        # Answer symbol B is favoured at every position.
        logits[..., 11] = 5.0  # B is ANSWER_SYMBOLS[1]
        if logits_to_keep is not None:
            logits = logits[:, logits_to_keep]
        return SimpleNamespace(logits=logits)


def _engine() -> intern.InternEngine:
    return intern.InternEngine(
        StubLM(),
        StubTokenizer(),
        intern.InternEngineConfig(device="cpu", model_name="Intern-Decision-4B", temperature=1.0),
    )


def test_compile_uses_letter_symbols_and_a_json_skeleton():
    request = SystemOneRequest(
        state={"door": "open"},
        questions={
            "skill": ChoiceQuestion(instructions="Next?", criteria={"lift": None, "done": None}),
            "ok": NoulQuestion(instructions="Safe?"),
        },
    )
    messages, fields, symbols = intern.compile_request(request)
    assert fields == ["skill", "ok"]
    assert symbols["skill"] == ("A", "B")
    assert intern.DECISION_TOKEN in messages[-1]["content"]
    assert "A = lift: None" in messages[1]["content"]
    assert "A = no:" in messages[1]["content"]


def test_scale_probs_keeps_argmax():
    scaled = intern.scale_probs([0.2, 0.8], 2.0)
    assert scaled[1] > scaled[0]
    assert abs(sum(scaled) - 1) < 1e-9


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
    assert engine.model.calls == 1
    assert response.answers["skill"].choice == "y"
    assert response.answers["ok"].noul > 0.5
    assert response.answers["grip"].score > 0.5


def test_images_are_refused():
    with pytest.raises(ValueError, match="images"):
        _engine().evaluate(
            SystemOneRequest(
                state="s", questions={"q": NoulQuestion(instructions="?")}, images=["x"]
            )
        )


def test_detection(tmp_path):
    good = tmp_path / "i"
    good.mkdir()
    (good / intern.INFERENCE).write_text(
        "DECISION_TOKEN = '<decision>'\nMODEL_NAME = 'Intern-Decision-4B'\n"
    )
    assert intern.resolve(str(good)) == str(good)
    (good / "strands_decider_config.json").write_text("{}")
    assert not intern.is_intern(str(good))


def test_a_hub_id_that_cannot_be_fetched_is_not_intern(monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(intern, "hf_hub_download", fail)
    assert not intern.is_intern("org/not-there")


def test_server_serves_an_intern_engine():
    engine = _engine()
    app = server.create_app(
        "internlm/Intern-Decision-4B", device="cpu", build_engine=lambda: engine
    )
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["base_model"] == "Intern-Decision-4B"
        body = {
            "state": "s",
            "questions": {
                "q": {"type": "choice", "instructions": "?", "criteria": {"x": None, "y": None}}
            },
        }
        answer = client.post("/v1/systemone", json=body).json()
        assert answer["model"] == "Intern-Decision-4B"
        assert answer["answers"]["q"]["choice"] == "y"
