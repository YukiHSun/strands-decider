# Intern-Decision (internlm/Intern-Decision-4B and its family)

This fork branch also reads the Intern-Decision checkpoints
[`internlm/Intern-Decision-4B`](https://huggingface.co/internlm/Intern-Decision-4B),
[`internlm/Intern-Decision-2B`](https://huggingface.co/internlm/Intern-Decision-2B) and
[`internlm/Intern-Decision-0.8B`](https://huggingface.co/internlm/Intern-Decision-0.8B)
(Apache-2.0), from Python (`load_engine`), from `strands-decider ask` and from
`strands-decider serve`. They are served through the same `POST /v1/systemone` API, and their
answers have the same shape as a strands-decider checkpoint's. The checkpoint's `inference.py`
is not imported: `src/strands_decider/intern.py` ports its reader.

An Intern-Decision checkpoint is recognised by `inference.py` that names the `<decision>` marker,
and no `strands_decider_config.json`.

## Serving

```bash
strands-decider serve internlm/Intern-Decision-4B --device mps     # or cuda / cpu; bf16
strands-decider serve internlm/Intern-Decision-0.8B --device mps
strands-decider ask internlm/Intern-Decision-4B --device mps --state "The door is open." --noul "Is the door open?"
```

- Torch devices only (`cuda`, `mps`, `cpu`); `--device mlx`, `--device-map` and `--vision` are
  refused. The release reads up to eight local image paths; images are not supported here.
- A request may carry 1 to 16 questions. A prompt longer than 8192 tokens is refused.
- `--noul-floor` does not apply. Temperatures come from each release's `inference.py`:
  4B 1.99241824, 2B 2.100509348278, 0.8B 2.747760550703.

## How a request is read

As `DecisionEngine.predict` in the release's `inference.py`:

- one causal forward over a chat whose assistant turn is a JSON skeleton with a `<decision>`
  marker per field;
- the logits immediately before each marker, restricted to that field's answer symbols
  (`A`–`Z`, `a`–`z`, `0`–`9`) and softmaxed, then temperature-scaled;
- a choice option is `name: description` (`None` stays the string `None`, as in the release).
  A yes/no question is `no` then `yes`. A score question uses the level index as the value.

The answer shape follows this package: `confidence` is `derive_confidence` for choice and
`derive_score_confidence` for score. The release reports the top probability as confidence.

## How it was checked

On this Mac (MPS bf16, 2026-12-17) Intern-Decision-4B and Intern-Decision-0.8B answered the
door smoke in [docs/so101-kit-checks.md](so101-kit-checks.md). Intern-Decision-2B uses the
same engine. The SO-101 kit scores were not part of the earlier vendor-model table.
