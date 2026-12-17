# Wald-4B (org2ai/Wald-4B)

This fork branch also reads [`org2ai/Wald-4B`](https://huggingface.co/org2ai/Wald-4B), a 4B
decision model from org2ai built on Qwen3.5-4B (Apache-2.0), from Python (`load_engine`), from
`strands-decider ask` and from `strands-decider serve`. It is served through the same
`POST /v1/systemone` API, and its answers have the same shape as a strands-decider checkpoint's.
No code from the model repo is run: `src/strands_decider/wald.py` ports the native one-pass
reader (effort `none`, prompt format `repeat_state_plain`) from the release's `wald-serve`
sources (Apache-2.0).

A Wald checkpoint is recognised by `serving.json` whose `engine` starts with `native-v2`, plus
`temperature.json`, and no `strands_decider_config.json`.

## Serving

```bash
strands-decider serve org2ai/Wald-4B --device mps        # or cuda / cpu; bf16, about 9 GB
strands-decider serve org2ai/Wald-4B --device mps --noul-floor 0
strands-decider ask org2ai/Wald-4B --device mps --state "The door is open." --noul "Is the door open?"
```

- Torch devices only (`cuda`, `mps`, `cpu`); `--device mlx`, `--device-map` and `--vision` are
  refused. Images and video stay with the release's own server.
- The checkpoint's `serving.json` sets effort `none`, so each question is one prefill. The
  thought policies (`auto`, `always`) are not run here.
- `--noul-floor` applies. Unset, the checkpoint floor 0.81 moves a yes/no probability inside
  `(0.19, 0.81)` to the nearer edge. `--noul-floor 0` keeps the tempered probability.

## How a request is read

As the release's native chat reader does with effort `none`:

- each question is one chat: the system turn, then `State:` (written twice), `Question:`,
  lettered options `A.` / `B.` / ..., and `Answer with the letter of one option.`;
- a choice option renders as `name` or `name: <description>`; positional keys `a`, `b`, ... drop
  that prefix. A yes/no question is `no` / `yes`. A score question uses the level texts;
- the answer is the log-sum-exp of the next-token log-probabilities of `L` and ` L` (and of the
  letter as it tokenizes after `(`), softmaxed over the question's letters;
- more than 26 options are read in near-equal chunks, then a final question over the chunk
  winners (the release's knockout);
- probabilities are tempered with table `A` in `temperature.json` (bucket = answer type and
  option count).

The answer shape follows this package: `confidence` is `derive_confidence` for choice and
`derive_score_confidence` for score. The release reports the top probability as confidence.

## How it was checked

On this Mac (MPS bf16, `--noul-floor 0`, 2026-12-17) Wald-4B answered the door smoke in
[docs/so101-kit-checks.md](so101-kit-checks.md). The SO-101 kit scores for Wald-4B were not
part of the earlier vendor-model table.
