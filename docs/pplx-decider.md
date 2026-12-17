# pplx-decider-flash (perplexity-ai/pplx-decider-flash-v1.2 and v1.3)

This fork branch also reads
[`perplexity-ai/pplx-decider-flash-v1.2`](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2)
and
[`perplexity-ai/pplx-decider-flash-v1.3`](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3),
4B decision checkpoints from Perplexity built on Qwen3.5-4B (Apache-2.0), from Python
(`load_engine`), from `strands-decider ask` and from `strands-decider serve`. They are served
through the same `POST /v1/systemone` API, and their answers have the same shape as a
strands-decider checkpoint's. The release's Python is not imported: `src/strands_decider/pplx.py`
ports the published reader in `source/src/pplx_decider`.

A pplx-decider-flash checkpoint is recognised by `joint_config.json` matching protocol version 3
(v1.2) or version 4 (v1.3), plus `decision_config.json` and `readout.safetensors`, and no
`strands_decider_config.json`.

## Serving

```bash
strands-decider serve perplexity-ai/pplx-decider-flash-v1.2 --device mps
strands-decider serve perplexity-ai/pplx-decider-flash-v1.3 --device mps
strands-decider ask perplexity-ai/pplx-decider-flash-v1.2 --device mps --state "The door is open." --noul "Is the door open?"
```

- Torch devices only (`cuda`, `mps`, `cpu`); `--device mlx`, `--device-map` and `--vision` are
  refused. Images stay with the release's own reader.
- The release loads `AutoProcessor`, which needs torchvision for the Qwen3-VL video processor.
  This branch tokenizes text with the checkpoint tokenizer and chat template, so a Mac without
  torchvision can still load the checkpoint.
- The release's off-CUDA path uses float32. This branch uses bf16 on `mps` and `cuda`, and
  float32 on `cpu`.
- `--noul-floor` does not apply. The temperature is the checkpoint's `decision_config.json`
  (v1.2: 1.5539092221462472, v1.3: 1.3302962111834522).
- The CUDA packed fast path is not used. Full-attention layers attend to the whole non-padding
  sequence; linear-attention layers stay causal.
- v1.3 serves the release's default `separate` mode: one sequence per question. The isolated
  multi-question layout and Locate questions stay with the release's own reader.

## How a request is read

v1.2, as the release's reference `Decider`:

- one sequence holds the state and every question; each question is followed by its options
  and a `<|fim_suffix|>` marker;

v1.3, as the release's reference `Decider` in `separate` mode:

- the context is the system prompt, `State:` plus the state, then `<|fim_middle|>`;
- each question is its own sequence: that context, then `Question:`, the instructions, the
  lettered options, and a `<|fim_suffix|>` marker.

Both versions then:

- apply a 255-way linear readout to the hidden state at each marker; the first *n* logits of a
  question are divided by the checkpoint temperature and softmaxed;
- render a choice option as `name` or `name: <description>`; a yes/no question as
  `No / false` and `Yes / true`;
- rewrite a tokenizer special token in user text with full-width brackets, so user text cannot
  invent a marker or a separator.

The answer shape follows this package: `confidence` is `derive_confidence` for choice (the
release uses the same formula) and `derive_score_confidence` for score (the release uses a
distance formula).

## How it was checked

See the smoke notes in [docs/so101-kit-checks.md](so101-kit-checks.md). The SO-101 kit scores
for these checkpoints were not part of the earlier vendor-model table.
