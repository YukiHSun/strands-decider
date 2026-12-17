"""Wald-4B: rendering, letter readout, temperatures, noul floor, detection, serving.

No weights are loaded: the tokenizer is a stub and the language model returns known logits.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient

from strands_decider import server, wald
from strands_decider.confidence import derive_confidence
from strands_decider.schema import ChoiceQuestion, NoulQuestion, ScoreQuestion, SystemOneRequest


class LetterTokenizer:
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in wald.LETTERS:
            return [100 + ord(text)]
        if text.startswith(" ") and text[1:] in wald.LETTERS and len(text) == 2:
            return [200 + ord(text[1])]
        if text == "(":
            return [40]
        if text.startswith("(") and text[1:] in wald.LETTERS and len(text) == 2:
            return [40, 300 + ord(text[1])]
        return [ord(c) for c in text]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        user = messages[-1]["content"]
        return f"<s>{user}<a>"


class StubLM(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0
        self.weight = torch.nn.Parameter(torch.zeros(()))

    def forward(self, input_ids, use_cache=False):
        self.calls += 1
        vocab = 400
        logits = torch.zeros(*input_ids.shape, vocab)
        # Favour letter B / the second option.
        logits[..., 100 + ord("B")] = 0.4
        logits[..., 200 + ord("B")] = 0.4
        logits[..., 300 + ord("B")] = 0.4
        return SimpleNamespace(logits=logits)


def _engine(**kwargs) -> wald.WaldEngine:
    table = {
        "single": 1.0,
        "buckets": {
            "choice|2": {"temperature": 1.0},
            "noul|2": {"temperature": 1.0},
            "score|2": {"temperature": 1.0},
        },
    }
    cfg = wald.WaldEngineConfig(device="cpu", model_name="Wald-4B", noul_floor=0.81, **kwargs)
    return wald.WaldEngine(StubLM(), LetterTokenizer(), table, cfg)


def test_repeat_state_plain_writes_the_state_twice():
    user = wald.chat_user("door open", "Open?", ["no", "yes"], "repeat_state_plain")
    assert user.count("door open") == 2
    assert wald.STATE_REPEAT.strip() in user
    assert user.endswith("Answer with the letter of one option.")


def test_positional_choice_keys_drop_the_prefix():
    q = ChoiceQuestion(instructions="?", criteria={"a": "left", "b": "right"})
    _instructions, options, keys = wald.question_parts(q)
    assert keys == ["a", "b"]
    assert options == ["left", "right"]
    named = ChoiceQuestion(instructions="?", criteria={"lift": "Raise it.", "done": None})
    assert wald.question_parts(named)[1] == ["lift: Raise it.", "done"]


def test_noul_options_are_no_then_yes():
    q = NoulQuestion(instructions="Lifted?", criteria={"true": "Off the table."})
    assert wald.question_parts(q)[1] == ["no", "yes: Off the table."]


def test_temperature_bucket_and_noul_floor():
    table = {"single": 2.0, "buckets": {"noul|2": {"temperature": 2.0}}}
    assert wald.temperature_of(table, "noul", 2) == 2.0
    assert wald.temperature_of(table, "choice", 9) == 2.0
    assert wald.decisive_noul(0.6, 0.81) == 0.81
    assert wald.decisive_noul(0.4, 0.81) == pytest.approx(0.19)
    assert wald.decisive_noul(0.6, None) == 0.6


def test_letter_probs_logsumexp_plain_and_space():
    logprobs = torch.full((400,), -10.0)
    logprobs[100 + ord("A")] = 0.0
    logprobs[200 + ord("B")] = 0.0
    tok = LetterTokenizer()
    probs = wald.letter_probs(logprobs, wald.letter_token_ids(tok), 2)
    assert abs(sum(probs) - 1) < 1e-6
    assert probs[0] == pytest.approx(probs[1], abs=1e-5)


def test_engine_answers_choice_noul_and_score():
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
    assert engine.model.calls == 3
    assert response.answers["skill"].choice == "y"
    assert response.answers["skill"].confidence == round(
        derive_confidence(list(response.answers["skill"].probabilities.values())), 4
    )
    assert response.answers["ok"].noul >= 0.81
    assert response.answers["grip"].score > 0.5
    assert response.usage.input_tokens > 0


def test_noul_floor_off_keeps_raw_probability():
    engine = _engine()
    engine.cfg.noul_floor = None
    raw = (
        engine.evaluate(
            SystemOneRequest(state="s", questions={"ok": NoulQuestion(instructions="?")})
        )
        .answers["ok"]
        .noul
    )
    engine.cfg.noul_floor = 0.81
    floored = (
        engine.evaluate(
            SystemOneRequest(state="s", questions={"ok": NoulQuestion(instructions="?")})
        )
        .answers["ok"]
        .noul
    )
    assert raw < 0.81
    assert floored == 0.81


def test_images_are_refused():
    with pytest.raises(ValueError, match="images"):
        _engine().evaluate(
            SystemOneRequest(
                state="s", questions={"q": NoulQuestion(instructions="?")}, images=["x"]
            )
        )


def test_detection(tmp_path):
    good = tmp_path / "w"
    good.mkdir()
    (good / wald.SERVING).write_text(json.dumps({"engine": "native-v2-vision"}))
    (good / wald.TEMPERATURE).write_text("{}")
    assert wald.resolve(str(good)) == str(good)
    (good / "strands_decider_config.json").write_text("{}")
    assert not wald.is_wald(str(good))


def test_a_hub_id_that_cannot_be_fetched_is_not_wald(monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(wald, "hf_hub_download", fail)
    assert not wald.is_wald("org/not-there")


def test_server_serves_a_wald_engine():
    engine = _engine()
    app = server.create_app("org2ai/Wald-4B", device="cpu", build_engine=lambda: engine)
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["base_model"] == "Wald-4B"
        assert health["temperature"]["noul_floor"] == 0.81
        body = {
            "state": "s",
            "questions": {
                "q": {"type": "choice", "instructions": "?", "criteria": {"x": None, "y": None}}
            },
        }
        answer = client.post("/v1/systemone", json=body).json()
        assert answer["model"] == "Wald-4B"
        assert answer["answers"]["q"]["choice"] == "y"
