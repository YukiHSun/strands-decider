"""Serving Intern-Decision checkpoints through `ask` and `serve`.

Intern-Decision-4B, Intern-Decision-2B and Intern-Decision-0.8B are Qwen3.5 decision
checkpoints. Their published reader is the checkpoint's `inference.py` (Apache-2.0):
one causal forward over a chat with a masked assistant JSON skeleton, then the logits
immediately before each `<decision>` marker, restricted to that field's answer symbols
and temperature-scaled.

This module ports that reader. It does not import the checkpoint's Python. Images are
refused here; the release reads up to eight local image paths. Answers keep this
package's shape: `derive_confidence` for choice and `derive_score_confidence` for score.
The release reports the top probability as confidence.

Default temperatures, from each release's `inference.py`:

- Intern-Decision-4B: 1.99241824
- Intern-Decision-2B: 2.100509348278
- Intern-Decision-0.8B: 2.747760550703
"""

from __future__ import annotations

import json
import math
import os
import threading
from dataclasses import dataclass
from typing import Any

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.errors import EntryNotFoundError

from .confidence import derive_confidence, derive_score_confidence
from .modeling import CONFIG_NAME, LEGACY_CONFIG_NAME
from .schema import (
    Answer,
    ChoiceAnswer,
    ChoiceQuestion,
    Content,
    NoulAnswer,
    NoulQuestion,
    Question,
    ScoreAnswer,
    ScoreQuestion,
    SystemOneRequest,
    SystemOneResponse,
    Usage,
)

INFERENCE = "inference.py"
DECISION_TOKEN = "<decision>"
ANSWER_SYMBOLS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
SYSTEM_PROMPT = (
    "You are a careful decision assistant. Use the state and decision schema in the user "
    "message to make the requested decisions. For every field, choose exactly one answer "
    "symbol (e.g. A, B, C, ...) from its listed options and return one valid JSON object "
    "mapping each field name to its chosen symbol. Use the field names and symbols exactly "
    "as given. Do not include explanations, Markdown, or extra text."
)
TEMPERATURES = {
    "Intern-Decision-4B": 1.99241824,
    "Intern-Decision-2B": 2.100509348278,
    "Intern-Decision-0.8B": 2.747760550703,
}
INTERN_FILES = (
    "*.json",
    "*.jinja",
    "*.txt",
    "*.py",
    "model*.safetensors",
    "LICENSE",
    "LICENSE-QWEN",
)
MAX_QUESTIONS = 16
MAX_LENGTH = 8192


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=False)


def options_of(question: Question) -> list[tuple[str, str]]:
    if isinstance(question, ChoiceQuestion):
        return [(str(key), str(value)) for key, value in question.criteria.items()]
    if isinstance(question, ScoreQuestion):
        return [(str(index), str(value)) for index, value in enumerate(question.criteria)]
    if isinstance(question, NoulQuestion):
        criteria = question.criteria or {}
        yes = next(
            (
                str(criteria[key])
                for key in criteria
                if str(key).lower() in {"yes", "true", "1"} and criteria[key] is not None
            ),
            "The answer is yes (affirmative, or align with the claim).",
        )
        no = next(
            (
                str(criteria[key])
                for key in criteria
                if str(key).lower() in {"no", "false", "0"} and criteria[key] is not None
            ),
            "The answer is no (negative, or disagree with the claim).",
        )
        return [("no", no), ("yes", yes)]
    raise ValueError(f"unsupported question {type(question).__name__}")


def compile_request(
    request: SystemOneRequest,
) -> tuple[list[dict[str, Any]], list[str], dict[str, tuple[str, ...]]]:
    if not 1 <= len(request.questions) <= MAX_QUESTIONS:
        raise ValueError(f"Intern-Decision accepts 1..{MAX_QUESTIONS} questions")
    fields: list[str] = []
    symbols: dict[str, tuple[str, ...]] = {}
    schema_lines: list[str] = []
    for field, question in request.questions.items():
        options = options_of(question)
        if not options:
            raise ValueError(f"question {field!r} has no options")
        if len(options) > len(ANSWER_SYMBOLS):
            raise ValueError(f"at most {len(ANSWER_SYMBOLS)} answer symbols are supported")
        fields.append(field)
        field_symbols = tuple(ANSWER_SYMBOLS[: len(options)])
        symbols[field] = field_symbols
        instructions = question.instructions
        shown = instructions if isinstance(instructions, str) else _json(instructions)
        schema_lines.append(f"{field}: {shown}")
        for symbol, (value, description) in zip(field_symbols, options, strict=True):
            schema_lines.append(f"    {symbol} = {value}: {description}")
    user_text = (
        "Return one answer for every field using the supplied answer symbols.\n\n"
        f"## State\n{_json(request.state)}\n## Decision schema\n" + "\n".join(schema_lines)
    )
    if DECISION_TOKEN in user_text:
        raise ValueError("reserved decision marker appears in the request")
    skeleton = json.dumps(dict.fromkeys(fields, DECISION_TOKEN), ensure_ascii=False, indent=4)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": skeleton},
    ]
    return messages, fields, symbols


def scale_probs(probs: list[float], temperature: float) -> list[float]:
    if temperature == 1.0:
        return list(probs)
    logs = [math.log(value) if value else -math.inf for value in probs]
    peak = max(logs)
    weights = [math.exp((value - peak) / temperature) for value in logs]
    total = sum(weights) or 1.0
    return [value / total for value in weights]


def _inference_is_intern(path: str) -> bool:
    try:
        with open(path, encoding="utf-8") as handle:
            text = handle.read(4000)
    except OSError:
        return False
    return "DECISION_TOKEN" in text and DECISION_TOKEN in text and "Intern-Decision" in text


def _local_is_intern(path: str) -> bool:
    if os.path.exists(os.path.join(path, CONFIG_NAME)) or os.path.exists(
        os.path.join(path, LEGACY_CONFIG_NAME)
    ):
        return False
    return _inference_is_intern(os.path.join(path, INFERENCE))


def is_intern(checkpoint: str, revision: str | None = None) -> bool:
    """True when the checkpoint ships Intern-Decision's `inference.py`."""
    if os.path.isdir(checkpoint):
        return _local_is_intern(checkpoint)
    try:
        inference = hf_hub_download(checkpoint, INFERENCE, revision=revision)
    except Exception:
        return False
    if not _inference_is_intern(inference):
        return False
    for name in (CONFIG_NAME, LEGACY_CONFIG_NAME):
        try:
            hf_hub_download(checkpoint, name, revision=revision)
        except EntryNotFoundError:
            continue
        return False
    return True


def resolve(checkpoint: str, revision: str | None = None) -> str | None:
    if not is_intern(checkpoint, revision):
        return None
    if os.path.isdir(checkpoint):
        return checkpoint
    try:
        return str(
            snapshot_download(checkpoint, revision=revision, allow_patterns=list(INTERN_FILES))
        )
    except Exception as exc:
        raise FileNotFoundError(
            f"{checkpoint}: an Intern-Decision checkpoint, but downloading its files failed "
            f"on the Hugging Face Hub: {type(exc).__name__}: {exc}"
        ) from exc


def temperature_for(path: str, model_name: str) -> float:
    inference = os.path.join(path, INFERENCE)
    if os.path.isfile(inference):
        with open(inference, encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("DEFAULT_TEMPERATURE"):
                    return float(line.split("=", 1)[1].strip())
                if line.startswith("MODEL_NAME") and "Intern-Decision" in line:
                    model_name = line.split("=", 1)[1].strip().strip("'\"")
    for key, value in TEMPERATURES.items():
        if key in model_name or key in path:
            return value
    return TEMPERATURES["Intern-Decision-4B"]


@dataclass
class InternEngineConfig:
    device: str = "cuda"
    model_name: str = "Intern-Decision-4B"
    use_prefix_cache: bool = False
    temperature: float = 1.99241824
    max_length: int = MAX_LENGTH


class InternEngine:
    def __init__(self, model: Any, tok: Any, config: InternEngineConfig) -> None:
        self.model = model
        self.tok = tok
        self.cfg = config
        vocab = tok.get_added_vocab() if hasattr(tok, "get_added_vocab") else {}
        if DECISION_TOKEN not in vocab and DECISION_TOKEN not in tok.get_vocab():
            raise ValueError("checkpoint must include its trained decision tokenizer")
        self.marker_id = tok.convert_tokens_to_ids(DECISION_TOKEN)
        self._lock = threading.Lock()

    def health_fields(self) -> dict[str, Any]:
        return {
            "base_model": self.cfg.model_name,
            "max_length": self.cfg.max_length,
            "temperature": self.cfg.temperature,
        }

    def _encode(
        self, request: SystemOneRequest
    ) -> tuple[Any, torch.Tensor, list[str], dict[str, tuple[str, ...]], int]:
        messages, fields, symbols = compile_request(request)
        text = self.tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        batch = self.tok(text, add_special_tokens=False, return_tensors="pt")
        length = int(batch["input_ids"].shape[-1])
        if length > self.cfg.max_length:
            raise ValueError(
                f"request has {length} tokens, above {self.cfg.max_length}; truncation is refused"
            )
        positions = (batch["input_ids"][0] == self.marker_id).nonzero().flatten() - 1
        if len(positions) != len(fields) or bool((positions < 0).any()):
            raise ValueError("decision marker count or position mismatch")
        return batch, positions, fields, symbols, length

    @torch.inference_mode()  # type: ignore[untyped-decorator, unused-ignore]
    def evaluate(self, request: SystemOneRequest) -> SystemOneResponse:
        if request.images:
            raise ValueError("images are not supported for an Intern-Decision checkpoint here")
        with self._lock:
            batch, positions, fields, symbols, length = self._encode(request)
            device = next(self.model.parameters()).device
            batch = (
                batch.to(device)
                if hasattr(batch, "to")
                else {key: value.to(device) for key, value in batch.items()}
            )
            kept = positions.to(device)
            try:
                logits = self.model(**batch, use_cache=False, logits_to_keep=kept).logits[0]
            except TypeError:
                logits = self.model(**batch, use_cache=False).logits[0, kept]
        answers: dict[str, Answer] = {}
        for index, field in enumerate(fields):
            question = request.questions[field]
            options = options_of(question)
            keys = [value for value, _ in options]
            encoded = [
                self.tok.encode(symbol, add_special_tokens=False) for symbol in symbols[field]
            ]
            if any(len(ids) != 1 for ids in encoded):
                raise ValueError("candidate symbols must each encode to a single token")
            raw = torch.softmax(logits[index, [ids[0] for ids in encoded]].float(), dim=-1).tolist()
            probs = scale_probs(raw, self.cfg.temperature)
            if isinstance(question, NoulQuestion):
                answers[field] = NoulAnswer(noul=round(probs[keys.index("yes")], 4))
            elif isinstance(question, ChoiceQuestion):
                best = max(range(len(probs)), key=probs.__getitem__)
                answers[field] = ChoiceAnswer(
                    choice=keys[best],
                    probabilities={
                        key: round(value, 4) for key, value in zip(keys, probs, strict=True)
                    },
                    confidence=round(derive_confidence(probs), 4),
                )
            else:
                assert isinstance(question, ScoreQuestion)
                answers[field] = ScoreAnswer(
                    score=round(sum(i * value for i, value in enumerate(probs)), 4),
                    legend={str(i): question.criteria[i] for i in range(len(probs))},
                    probabilities={str(i): round(value, 4) for i, value in enumerate(probs)},
                    confidence=round(derive_score_confidence(probs), 4),
                )
        return SystemOneResponse(
            model=self.cfg.model_name,
            answers=answers,
            usage=Usage(input_tokens=length, output_tokens=0),
        )

    def ask(self, state: Content, questions: dict[str, Question]) -> SystemOneResponse:
        response: SystemOneResponse = self.evaluate(
            SystemOneRequest(state=state, questions=questions)
        )
        return response


def load_intern_engine(
    path: str,
    *,
    device: str = "cuda",
    model_name: str = "Intern-Decision-4B",
    attn_implementation: str | None = None,
) -> InternEngine:
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    if device == "mlx":
        raise ValueError(
            "an Intern-Decision checkpoint runs on torch devices (cuda, mps, cpu), not mlx"
        )
    extra: dict[str, Any] = {}
    if attn_implementation is not None:
        extra["attn_implementation"] = attn_implementation
    else:
        extra["attn_implementation"] = "sdpa"
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    tok = AutoTokenizer.from_pretrained(path)
    model: Any = Qwen3_5ForConditionalGeneration.from_pretrained(path, dtype=dtype, **extra)
    model.to(device).eval()
    name = model_name
    inference = os.path.join(path, INFERENCE)
    if os.path.isfile(inference):
        with open(inference, encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MODEL_NAME"):
                    name = line.split("=", 1)[1].strip().strip("'\"")
                    break
    return InternEngine(
        model,
        tok,
        InternEngineConfig(
            device=device,
            model_name=name if model_name == "Intern-Decision-4B" else model_name,
            temperature=temperature_for(path, name),
        ),
    )
