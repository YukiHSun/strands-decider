"""Serving org2ai/Wald-4B through `ask` and `serve`.

Wald-4B v2.1 is a Qwen3.5-4B decision checkpoint (`serving.json` engine `native-v2-vision`,
`temperature.json`). Its published server is wald-serve: a native Qwen chat reader, one
prefill per question, option-letter logits, then the frozen temperature table. The
checkpoint's own `serving.json` sets effort `none` and prompt format `repeat_state_plain`,
which is the path this module follows.

The rendering and readout follow the release (Apache-2.0: `server/src/wald_serve/native.py`,
`native_reference/eval/native_answer_acceptance_v1.py`, `eval/vllm_letter.py`,
`eval/systemone_vllm.py`, `midtrain/rawprompt.py`, `kev/api.py`):

- each question is one chat: the system turn, then a user turn of `State:` (written twice
  when the prompt format is `repeat_state_plain`), `Question:`, lettered options, and
  `Answer with the letter of one option.`;
- the chat template is applied with the generation prompt and thinking off;
- the answer is `z_L = logsumexp` of the next-token log-probabilities of `L` and ` L`
  (and of the letter as it tokenizes after `(`), softmaxed over the question's letters;
- probabilities are tempered with table `A` (bucket = question type and option count);
- a yes/no probability inside `(1 - floor, floor)` moves to the nearer edge. The
  checkpoint floor is 0.81. `--noul-floor 0` leaves the tempered probability unchanged.

This module runs the one-pass reader on torch (`cuda`, `mps`, `cpu`). It does not start
vLLM, does not generate a thought, and does not read images. Answers keep this package's
shape: `derive_confidence` for choice and `derive_score_confidence` for score. The
release's own server reports the top probability as confidence.
"""

from __future__ import annotations

import json
import math
import os
import re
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

SERVING = "serving.json"
TEMPERATURE = "temperature.json"
WALD_FILES = (
    "*.json",
    "*.jinja",
    "*.txt",
    "model*.safetensors",
    "LICENSE",
    "NOTICE",
)
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
SYSTEM = (
    "You are a calibration engine inside a decision system. You are given a state, a question "
    "and lettered options. Choose exactly one option and reply with its letter only: one "
    "capital letter, no words, no punctuation, no explanation."
)
STATE_REPEAT = (
    "\n\nRead the same context again before answering. This is a repeated copy, not additional "
    "events or independent evidence:\n"
)
_SPECIAL = re.compile(r"<\|([A-Za-z0-9_]+)\|>")
_POSITIONAL = re.compile(r"[a-z]|o[0-9]+")
_SLUG = re.compile(r"[a-z0-9][a-z0-9_.-]{0,39}")
BUCKETS = ((2, "2"), (4, "3-4"), (8, "5-8"), (math.inf, "9+"))


def plain(text: object) -> str:
    return _SPECIAL.sub(r"<¦\1¦>", str(text))


def render(value: Any, indent: int = 0) -> str:
    pad = "  " * indent
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return str(value)
    if isinstance(value, list):
        return "\n".join(f"{pad}- {render(item, indent + 1).lstrip()}" for item in value)
    if isinstance(value, dict):
        return "\n".join(
            f"{pad}{key}:\n{render(item, indent + 1)}"
            if isinstance(item, (dict, list))
            else f"{pad}{key}: {render(item)}"
            for key, item in value.items()
        )
    return str(value)


def option_text(name: str, desc: Any) -> str:
    return name if desc is None or desc == "" else f"{name}: {render(desc)}"


def choice_keys(options: list[str]) -> list[str]:
    if (
        options
        and len(set(options)) == len(options)
        and all(isinstance(option, str) and _SLUG.fullmatch(option) for option in options)
    ):
        return options
    return [chr(ord("a") + i) if len(options) <= 26 else f"o{i + 1}" for i in range(len(options))]


def raw_options(qtype: str, keys: list[str] | None, texts: list[str]) -> list[str]:
    if qtype == "choice" and keys is not None and all(_POSITIONAL.fullmatch(key) for key in keys):
        return [
            text[len(key) + 2 :] if text.startswith(f"{key}: ") else text
            for key, text in zip(keys, texts, strict=True)
        ]
    return list(texts)


def user_message(state: str, instructions: str, options: list[str]) -> str:
    if len(options) > len(LETTERS):
        raise ValueError(f"{len(options)} options: the letter readout has {len(LETTERS)} letters")
    head = f"State:\n{plain(state)}\n\n" if str(state).strip() else ""
    lines = [f"{LETTERS[j]}. {plain(option)}" for j, option in enumerate(options)]
    return (
        head
        + f"Question: {plain(instructions)}\nOptions:\n"
        + "\n".join(lines)
        + "\n\nAnswer with the letter of one option."
    )


def chat_user(state: str, instructions: str, options: list[str], fmt: str) -> str:
    user = user_message(state, instructions, options)
    if fmt == "plain":
        return user
    if fmt != "repeat_state_plain":
        raise ValueError(f"prompt format must be plain or repeat_state_plain, got {fmt!r}")
    if user.startswith("State:\n") and "\n\nQuestion:" in user:
        cut = user.index("\n\nQuestion:")
        state_text = user[len("State:\n") : cut]
        return "State:\n" + state_text + STATE_REPEAT + state_text + user[cut:]
    return user


def question_parts(question: Question) -> tuple[str, list[str], list[str]]:
    if isinstance(question, NoulQuestion):
        criteria = question.criteria or {}
        texts = [
            option_text("no", criteria.get("false")),
            option_text("yes", criteria.get("true")),
        ]
        return render(question.instructions), texts, ["false", "true"]
    if isinstance(question, ChoiceQuestion):
        keys = list(question.criteria)
        texts = [option_text(key, question.criteria[key]) for key in keys]
        shown = raw_options("choice", choice_keys(keys), texts)
        return render(question.instructions), shown, keys
    if isinstance(question, ScoreQuestion):
        texts = [render(level) for level in question.criteria]
        return render(question.instructions), texts, [str(i) for i in range(len(texts))]
    raise ValueError(f"unsupported question {type(question).__name__}")


def bucket_key(qtype: str, n: int) -> str:
    return f"{qtype}|" + next(name for upper, name in BUCKETS if n <= upper)


def temperature_of(table: dict[str, Any] | None, qtype: str, n: int) -> float:
    if not table:
        return 1.0
    bucket = (table.get("buckets") or {}).get(bucket_key(qtype, n))
    return float(bucket["temperature"]) if bucket else float(table.get("single", 1.0))


def temper(probs: list[float], temperature: float) -> list[float]:
    if temperature == 1.0:
        return list(probs)
    logits = [math.log(max(value, 1e-12)) / temperature for value in probs]
    peak = max(logits)
    weights = [math.exp(value - peak) for value in logits]
    total = sum(weights)
    return [value / total for value in weights]


def decisive_noul(probability: float, floor: float | None) -> float:
    if not floor:
        return probability
    low = round(1.0 - floor, 12)
    if low < probability < floor:
        return floor if probability > 0.5 else low
    return probability


def chunks(n: int, size: int = 26) -> list[list[int]]:
    groups = math.ceil(n / size)
    base, extra = divmod(n, groups)
    out: list[list[int]] = []
    start = 0
    for index in range(groups):
        width = base + (1 if index < extra else 0)
        out.append(list(range(start, start + width)))
        start += width
    return out


def wide_read(n: int, read: Any) -> list[float]:
    groups = chunks(n)
    within: list[list[float]] = []
    winners: list[int] = []
    for group in groups:
        probs = read(group)
        within.append(probs)
        winners.append(group[max(range(len(group)), key=lambda j: probs[j])])
    top = read(winners)
    out = [0.0] * n
    for index, group in enumerate(groups):
        for offset, option in enumerate(group):
            out[option] = top[index] * within[index][offset]
    total = sum(out) or 1.0
    return [value / total for value in out]


def letter_token_ids(tok: Any) -> list[list[int]]:
    ids_for: list[list[int]] = []
    paren = list(tok.encode("(", add_special_tokens=False))
    for letter in LETTERS:
        found: list[int] = []
        for variant in (letter, " " + letter):
            encoded = list(tok.encode(variant, add_special_tokens=False))
            if len(encoded) == 1 and encoded[0] not in found:
                found.append(encoded[0])
        after = list(tok.encode("(" + letter, add_special_tokens=False))
        if len(after) == len(paren) + 1 and after[:-1] == paren and after[-1] not in found:
            found.append(after[-1])
        if not found:
            raise ValueError(f"no single-token encoding of letter {letter!r}")
        ids_for.append(found)
    return ids_for


def letter_probs(logprobs: torch.Tensor, letter_ids: list[list[int]], n: int) -> list[float]:
    scores = []
    for ids in letter_ids[:n]:
        values = torch.stack([logprobs[token] for token in ids])
        scores.append(torch.logsumexp(values, dim=0))
    stacked = torch.stack(scores)
    probs: list[float] = torch.softmax(stacked, dim=0).tolist()
    return probs


def _local_is_wald(path: str) -> bool:
    serving = os.path.join(path, SERVING)
    if not os.path.isfile(serving) or not os.path.isfile(os.path.join(path, TEMPERATURE)):
        return False
    if os.path.exists(os.path.join(path, CONFIG_NAME)) or os.path.exists(
        os.path.join(path, LEGACY_CONFIG_NAME)
    ):
        return False
    try:
        with open(serving, encoding="utf-8") as handle:
            cfg = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return False
    return str(cfg.get("engine", "")).startswith("native-v2")


def is_wald(checkpoint: str, revision: str | None = None) -> bool:
    """True when the checkpoint is Wald-4B: `serving.json` names a native-v2 engine and
    `temperature.json` is present. A Hub id is probed by those two files."""
    if os.path.isdir(checkpoint):
        return _local_is_wald(checkpoint)
    try:
        serving = hf_hub_download(checkpoint, SERVING, revision=revision)
        hf_hub_download(checkpoint, TEMPERATURE, revision=revision)
    except Exception:
        return False
    try:
        with open(serving, encoding="utf-8") as handle:
            cfg = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return False
    if not str(cfg.get("engine", "")).startswith("native-v2"):
        return False
    for name in (CONFIG_NAME, LEGACY_CONFIG_NAME):
        try:
            hf_hub_download(checkpoint, name, revision=revision)
        except EntryNotFoundError:
            continue
        return False
    return True


def resolve(checkpoint: str, revision: str | None = None) -> str | None:
    if not is_wald(checkpoint, revision):
        return None
    if os.path.isdir(checkpoint):
        return checkpoint
    try:
        return str(
            snapshot_download(checkpoint, revision=revision, allow_patterns=list(WALD_FILES))
        )
    except Exception as exc:
        raise FileNotFoundError(
            f"{checkpoint}: a Wald checkpoint, but downloading its files failed on the "
            f"Hugging Face Hub: {type(exc).__name__}: {exc}"
        ) from exc


@dataclass
class WaldEngineConfig:
    device: str = "cuda"
    model_name: str = "Wald-4B"
    use_prefix_cache: bool = False
    noul_floor: float | None = 0.81
    prompt_format: str = "repeat_state_plain"
    max_length: int = 131072


class WaldEngine:
    def __init__(
        self,
        model: Any,
        tok: Any,
        table: dict[str, Any],
        config: WaldEngineConfig,
    ) -> None:
        self.model = model
        self.tok = tok
        self.table = table
        self.cfg = config
        self.letter_ids = letter_token_ids(tok)
        self._lock = threading.Lock()

    def health_fields(self) -> dict[str, Any]:
        return {
            "base_model": self.cfg.model_name,
            "max_length": self.cfg.max_length,
            "temperature": {
                "readout": "A",
                "single": self.table.get("single"),
                "noul_floor": self.cfg.noul_floor,
                "prompt_format": self.cfg.prompt_format,
            },
        }

    def _prompt_ids(self, state: str, instructions: str, options: list[str]) -> list[int]:
        user = chat_user(state, instructions, options, self.cfg.prompt_format)
        text = self.tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return list(self.tok.encode(text, add_special_tokens=False))

    @torch.inference_mode()  # type: ignore[untyped-decorator, unused-ignore]
    def _read(self, ids: list[int], n: int) -> list[float]:
        if len(ids) + 1 > self.cfg.max_length:
            raise ValueError(
                f"prompt of {len(ids)} tokens is longer than the maximum context length "
                f"{self.cfg.max_length}"
            )
        device = next(self.model.parameters()).device
        input_ids = torch.tensor([ids], device=device)
        logits = self.model(input_ids=input_ids, use_cache=False).logits[0, -1]
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        return letter_probs(logprobs, self.letter_ids, n)

    def _probabilities(
        self, state: str, question: Question
    ) -> tuple[list[float], list[str], str, int]:
        instructions, options, keys = question_parts(question)
        kind = question.type
        tokens = 0
        if len(options) <= len(LETTERS):
            ids = self._prompt_ids(state, instructions, options)
            tokens = len(ids)
            return self._read(ids, len(options)), keys, kind, tokens
        if len(chunks(len(options))) > len(LETTERS):
            raise ValueError(f"{len(options)} options: at most {len(LETTERS) ** 2} options")

        def read(indexes: list[int]) -> list[float]:
            nonlocal tokens
            shown = [options[i] for i in indexes]
            ids = self._prompt_ids(state, instructions, shown)
            tokens += len(ids)
            probs: list[float] = self._read(ids, len(shown))
            return probs

        return wide_read(len(options), read), keys, kind, tokens

    def evaluate(self, request: SystemOneRequest) -> SystemOneResponse:
        if request.images:
            raise ValueError("images are not supported for a Wald checkpoint here")
        state = render(request.state)
        answers: dict[str, Answer] = {}
        tokens = 0
        with self._lock:
            for name, question in request.questions.items():
                probs, keys, kind, used = self._probabilities(state, question)
                tokens += used
                tempered = temper(probs, temperature_of(self.table, kind, len(keys)))
                if kind == "noul":
                    yes = decisive_noul(tempered[keys.index("true")], self.cfg.noul_floor)
                    answers[name] = NoulAnswer(noul=round(yes, 4))
                elif kind == "choice":
                    best = max(range(len(tempered)), key=tempered.__getitem__)
                    answers[name] = ChoiceAnswer(
                        choice=keys[best],
                        probabilities={
                            key: round(value, 4) for key, value in zip(keys, tempered, strict=True)
                        },
                        confidence=round(derive_confidence(tempered), 4),
                    )
                else:
                    assert isinstance(question, ScoreQuestion)
                    answers[name] = ScoreAnswer(
                        score=round(sum(i * value for i, value in enumerate(tempered)), 4),
                        legend={str(i): question.criteria[i] for i in range(len(tempered))},
                        probabilities={str(i): round(value, 4) for i, value in enumerate(tempered)},
                        confidence=round(derive_score_confidence(tempered), 4),
                    )
        return SystemOneResponse(
            model=self.cfg.model_name,
            answers=answers,
            usage=Usage(input_tokens=tokens, output_tokens=0),
        )

    def ask(self, state: Content, questions: dict[str, Question]) -> SystemOneResponse:
        return self.evaluate(SystemOneRequest(state=state, questions=questions))


def load_wald_engine(
    path: str,
    *,
    device: str = "cuda",
    model_name: str = "Wald-4B",
    attn_implementation: str | None = None,
    noul_floor: float | None = None,
) -> WaldEngine:
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    if device == "mlx":
        raise ValueError("a Wald checkpoint runs on torch devices (cuda, mps, cpu), not mlx")
    with open(os.path.join(path, SERVING), encoding="utf-8") as handle:
        serving = json.load(handle)
    with open(os.path.join(path, TEMPERATURE), encoding="utf-8") as handle:
        tables = json.load(handle)
    table = tables.get("A") if isinstance(tables.get("A"), dict) else tables
    floor = serving.get("noul_decisive_floor", 0.81) if noul_floor is None else noul_floor
    if floor == 0:
        floor = None
    extra: dict[str, Any] = {"attn_implementation": attn_implementation or "sdpa"}
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    model: Any = Qwen3_5ForConditionalGeneration.from_pretrained(path, dtype=dtype, **extra)
    model.to(device).eval()
    tok = AutoTokenizer.from_pretrained(path)
    return WaldEngine(
        model,
        tok,
        table,
        WaldEngineConfig(
            device=device,
            model_name=model_name,
            noul_floor=None if floor is None else float(floor),
            prompt_format=str(serving.get("prompt_format") or "repeat_state_plain"),
            max_length=int(serving.get("max_model_len") or 131072),
        ),
    )
