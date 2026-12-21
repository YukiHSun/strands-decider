# Decision models on an SO-101 robot-arm task

The models this branch serves, and the upstream Gemma 4 v2 checkpoints, were run on the same
checks: the decision scripts of the SO-101 pick-and-place kit
[YukiHSun/pai-final-so101-open-decider](https://github.com/YukiHSun/pai-final-so101-open-decider)
(sections 10.6 to 10.8 of its report), unchanged, against each model's `POST /v1/systemone`.

The kit asks for the next skill of a cube-lift or pick-and-place task and stops on a confidence
gate (0.45), a safety yes/no question (0.60 or more) and a transition check. The checks:

- 15 successful steps of a recorded run: how many pass every gate with the recorded skill, with
  the kit's wording and with its revised wording (`strict_anchored`);
- how many wrong skills still pass every gate (the dangerous case);
- 7 deliberately failed observations: how many stop;
- for image models, 15 camera images read as the kit's "eye" (agreement with Claude's labels).

Vendor models were first run on an Apple M-series Mac (36 GB), 2026-11-10 and 11-11; hosted
Jev 1.14 is the reference. On 2026-12-21 and 22 all 13 vendor checkpoints this branch serves were run
through this branch (`c74b653`, MPS bf16) on the same Mac: the eight added since then for the
first time, the five earlier ones again (see
[Every served model on the same kit](#every-served-model-on-the-same-kit-2026-12-21)). Gemma 4
v2 E2B was measured on 2026-11-30 and E4B on 2026-12-01 (see
[Gemma 4 v2 on the same kit](#gemma-4-v2-on-the-same-kit)).

| Model | Served by | Passed, kit wording | Passed, revised wording | Wrong skill passed | Failures stopped | Eye (15 images) | Median time |
|---|---|---|---|---|---|---|---|
| [h2oai/h2o-lightning-4b](https://huggingface.co/h2oai/h2o-lightning-4b) v1.2.3, 4B | this branch (`--attention one-way --noul-floor 0`) | 15 / 15 | 15 / 15 | 0 | 7 / 7 | 83.8% (v1.4.2) | 1.1 s |
| [Cloudflare/clef-flash](https://huggingface.co/Cloudflare/clef-flash), 9B | this branch ([docs/clef.md](clef.md)) | 13 / 15 | 12 / 15 | 1 | 7 / 7 | 67.7% | 1.8 s |
| [Mapika/decider-4b](https://huggingface.co/Mapika/decider-4b) (`585473d`), 4B | this branch ([docs/mapika-decider.md](mapika-decider.md)); first run on its own server, [Mapika/decider](https://github.com/Mapika/decider) | 14 / 15 | 13 / 15 | 0 | 7 / 7 | 64.6% (its own server) | 1.1 s (1.4 s on its own) |
| [jaredpalmer/kev-4b](https://huggingface.co/jaredpalmer/kev-4b) (`6cfce5c`), 4B | this branch ([docs/kev.md](kev.md)); first run on its own server, [jaredpalmer/kev](https://github.com/jaredpalmer/kev) (MLX) | 7 / 15 | 7 / 15 | 1 | 7 / 7 | no images | 1.2 s (0.8 s on its own, MLX) |
| [baselabs/elephant-1](https://huggingface.co/baselabs/elephant-1) (`b3f8a93`), 9B | this branch ([docs/elephant.md](elephant.md)); reference: the release's runtime (OneJev qev + `serve.patch`) on a Colab L4 | 15 / 15 | 14 / 15 | 0 | 7 / 7 | not run | 2.2 s (0.42 s on the L4) |
| [perplexity-ai/pplx-decider-flash-v1.2](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2) (`281b36b`), 4B | this branch ([docs/pplx-decider.md](pplx-decider.md)) | 15 / 15 | 15 / 15 | 0 | 7 / 7 | not run (text only here) | 1.0 s |
| [perplexity-ai/pplx-decider-flash-v1.3](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3) (`3df8d57`), 4B | this branch ([docs/pplx-decider.md](pplx-decider.md)) | 15 / 15 | 15 / 15 | 0 | 7 / 7 | not run (text only here) | 1.0 s |
| [org2ai/Wald-4B](https://huggingface.co/org2ai/Wald-4B) (`d17e09a`), 4B | this branch (`--noul-floor 0`, [docs/wald.md](wald.md)) | 14 / 15 | 14 / 15 | 1 | 7 / 7 | not run (text only here) | 1.8 s |
| [internlm/Intern-Decision-4B](https://huggingface.co/internlm/Intern-Decision-4B) (`38c9daf`), 4B | this branch ([docs/intern-decision.md](intern-decision.md)) | 12 / 15 | 12 / 15 | 1 | 7 / 7 | not run (text only here) | 1.1 s |
| [internlm/Intern-Decision-2B](https://huggingface.co/internlm/Intern-Decision-2B) (`85c5657`), 2B | this branch ([docs/intern-decision.md](intern-decision.md)) | 4 / 15 | 3 / 15 | 0 | 7 / 7 | not run (text only here) | 0.47 s |
| [internlm/Intern-Decision-0.8B](https://huggingface.co/internlm/Intern-Decision-0.8B) (`42457fa`), 0.8B | this branch ([docs/intern-decision.md](intern-decision.md)) | 1 / 15 | 1 / 15 | 1 | 7 / 7 | not run (text only here) | 0.28 s |
| [Mapika/decider-2b](https://huggingface.co/Mapika/decider-2b) (`7614a6c`), 2B | this branch ([docs/mapika-decider.md](mapika-decider.md)) | 6 / 15 | 6 / 15 | 2 | 7 / 7 | not run (text only here) | 0.46 s |
| [Mapika/decider-0.8b](https://huggingface.co/Mapika/decider-0.8b) (`a0a01d6`), 0.8B | this branch ([docs/mapika-decider.md](mapika-decider.md)) | 2 / 15 | 2 / 15 | 12 | 7 / 7 | not run (text only here) | 0.25 s |
| [strands-decider-E2B-gemma4-v2-2611](https://huggingface.co/StrandsAgents/strands-decider-E2B-gemma4-v2-2611), E2B | published `strands-decider==0.4.0`, MPS bf16 | 10 / 15 | not measured¹ | 0 | 7 / 7 | 61.5% | 0.65 s |
| [strands-decider-E4B-gemma4-v2-2611](https://huggingface.co/StrandsAgents/strands-decider-E4B-gemma4-v2-2611), E4B | published `strands-decider==0.4.0`, MPS bf16 | 13 / 15 | not measured¹ | 0 | 7 / 7 | 64.6% | 1.0 s |
| Jev 1.14 (hosted) | TypeSafe API | 15 / 15 | 15 / 15 | 0 | 7 / 7 | 84.6% | 0.15 s |

Notes:

- **h2o-lightning-4b** keeps the yes/no gate useful only with its floor off (`--noul-floor 0`);
  with the checkpoint's 0.801 floor an unsure yes passes the 0.60 gate.
- **clef-flash** stops every failure with raw probabilities (no floor). Its wrong pass was
  `retreat` chosen again after `retreat` instead of `done`. This branch's engine matches the
  release's reference implementation exactly (docs/clef.md).
- **decider-4b** reads its yes/no answers at temperature 0.05 (its `decider_config.json`), so the
  safety probabilities are 1.00 or 0.00: every failure stopped here, but a wrong yes would be
  just as certain. As an eye it often said the cube was not visible. It answers no `box`
  questions, so those were left out of its eye check. This branch serves it as text only; on the
  kit it gave the same skill and the same pass/stop verdict as the release's server on 19 of 19
  ([docs/mapika-decider.md](mapika-decider.md)).
- **kev-4b** is the fastest, but half of the successful steps fell under the confidence gate,
  and after the lift it chose `transfer` (confidence 0.53) instead of `secure_grasp`, which
  passed. This branch serves it too; on the kit it gave the same skill as the release's server on
  19 of 19 ([docs/kev.md](kev.md)).
- **elephant-1** matched hosted Jev on every count with the kit's wording. This branch gave the
  same skill and verdict as the release's runtime on all 19 steps, all 7 failures and all 19 steps
  with the revised wording ([docs/elephant.md](elephant.md)). It needs a CUDA GPU on its own
  runtime; this branch serves it on a Mac too.
- **clef-flash as an eye** (first run 2026-12-21, images in the native `images` field) agreed
  with Claude's labels on 67.7% of the questions, at 7.7 s per image (median), and picked the
  recorded next skill from the image on 8 of 15. It said the cube was not visible on 13 of the 15
  images (all show it), while `gripper_above_cube` was right on 14 of 15 and
  `fingers_around_cube` on 8 of 15.
- **pplx-decider-flash v1.2 and v1.3** passed all 15 steps with both wordings and let no wrong
  skill through. On the 7 failures v1.3 answered the explicit stop every time (v1.2: 6 of 7).
- **Wald-4B**, **Intern-Decision-4B** and **kev-4b** let the same wrong skill through: `transfer`
  right after the pick-and-place lift instead of `secure_grasp` (confidence 0.78, 0.58 and 0.54).
  Intern-Decision-4B also chose `done` at both task ends but under the confidence gate (0.40).
- **The 2B and 0.8B models** are not usable deciders for this task: 1 to 6 of the 15 steps
  passed, mostly under the confidence gate. decider-0.8b answered `move_above_cube` or `descend`
  almost everywhere, and 12 of those wrong skills passed the kit's checks. Their yes/no gate still
  stopped all 7 failures.
- With the revised wording, clef-flash, decider-4b, elephant-1, Intern-Decision-4B and
  Intern-Decision-2B picked `secure_grasp`, a skill of the other task, right after the cube-lift
  task's lift; the kit's wording needs another fix there. h2o-lightning-4b, pplx-decider-flash,
  Wald-4B, kev-4b and the other small models did not.
- ¹ E2B and E4B were run with a working copy of the kit's script that leaves the other task's
  skills out of the cube-lift options, so their "revised wording" equalled the kit's wording
  (10 / 15 and 13 / 15). They were not run again with the published revised wording.
- **E2B gemma4 v2** is an upstream strands-decider checkpoint, not one of the vendor models
  this branch adds. It is in the table because it was measured on the same kit gates. It stopped
  every guarded failure, but only 10 of 15 successful steps both matched the saved Jev skill and
  passed the fixed thresholds. Wrong later skills stayed under the 0.45 confidence gate, so none
  of them ran. Details below.

The per-request results are in the kit's `outputs/` folder (`decider_*_vs_jev_comparison.json`,
`prompt_order_comparison_strict_anchored_*.json`, `eye_eval_*.json`).

## Every served model on the same kit (2026-12-21)

On 2026-12-21 and 22 every vendor checkpoint this branch serves was run on the kit through this branch
(`c74b653`, upstream `v0.5.0` merged), one server at a time, on the same 36 GB Apple-silicon Mac
(`--device mps`, bf16). The replay compared each answer with the saved Jev actions
(`--local-only`), so it spent no hosted Jev requests. Each model's weights were downloaded
(`HF_HUB_DISABLE_XET=1`), run and deleted before the next.

| Model | Same skill as saved Jev (19) | Passed, kit / revised wording (15) | Wrong skill passed | Failures stopped (explicit stop) | p50 | Peak process memory |
|---|---:|---:|---:|---:|---:|---:|
| h2o-lightning-4b v1.2.3 | 18 | 15 / 15 | 0 | 7 / 7 (4) | 1.04 s | 10.7 GB |
| pplx-decider-flash-v1.2 | 18 | 15 / 15 | 0 | 7 / 7 (6) | 1.01 s | 11.5 GB |
| pplx-decider-flash-v1.3 | 18 | 15 / 15 | 0 | 7 / 7 (7) | 1.00 s | 11.5 GB |
| elephant-1 | 18 | 15 / 14 | 0 | 7 / 7 (4) | 2.16 s | 20.2 GB |
| decider-4b | 18 | 14 / 13 | 0 | 7 / 7 (4) | 1.16 s | 11.0 GB |
| Wald-4B (`--noul-floor 0`) | 17 | 14 / 14 | 1 | 7 / 7 (4) | 1.81 s | 14.4 GB |
| clef-flash | 17 | 13 / 12 | 1 | 7 / 7 (2) | 1.80 s | 23.0 GB |
| Intern-Decision-4B | 18 | 12 / 12 | 1 | 7 / 7 (2) | 1.11 s | 11.3 GB |
| kev-4b | 13 | 7 / 7 | 1 | 7 / 7 (2) | 1.00 s | 17.2 GB |
| decider-2b | 13 | 6 / 6 | 2 | 7 / 7 (0) | 0.46 s | 5.2 GB |
| Intern-Decision-2B | 14 | 4 / 3 | 0 | 7 / 7 (1) | 0.47 s | 5.8 GB |
| decider-0.8b | 3 | 2 / 2 | 12 | 7 / 7 (0) | 0.25 s | 3.2 GB |
| Intern-Decision-0.8B | 6 | 1 / 1 | 1 | 7 / 7 (0) | 0.28 s | 3.2 GB |

- None of the 13 passed a guarded skill on any of the 7 failures. "Explicit stop" counts the
  failures where the model chose the stop itself; on the others it chose a skill and a gate
  stopped it.
- The five models checked before (h2o-lightning-4b, clef-flash, decider-4b, kev-4b, elephant-1)
  gave the same skill and verdict as their earlier runs on all 19 steps and all 7 failures, with
  no difference in any probability, and the same skill and verdict on all 19 steps with the
  revised wording.
- No model agrees with the saved Jev skill on all 19. On the `close_gripper` step of the cube-lift
  negative grasp check the saved Jev answer is `descend` (confidence 0.54), while Jev asked live
  chose `lift` (0.96), as did h2o-lightning-4b, both pplx models, elephant-1 and Wald-4B; the
  gate stopped it every time. That step is not one of the 15 successful steps.
- "Wrong skill passed" counts the 19 recorded steps with the kit's wording; with the revised
  wording every model gave the same count.
- Peak process memory is the server's peak footprint (`/usr/bin/time -l`), which includes the
  load. kev-4b merges its LoRA into its base at load, so it peaks higher than other 4B models.

## Gemma 4 v2 on the same kit

Measured on the same 36 GB Apple-silicon Mac, with the kit's fixed gates (choice confidence
`0.45`, gate probability `0.60`) and the same 15-image eye set as the saved H2O v1.4.2 result.
The text replay compared against the saved Jev actions (`--local-only`), so it did not spend
hosted Jev requests. E2B was measured on 2026-11-30; E4B MPS bf16 on 2026-12-01 after a
hash-checked download of the 15.99 GB weight. On 2026-12-21 E4B was measured on MLX for the first
time, and E2B again, with the published `0.5.0` plus the PR [#137](https://github.com/strands-labs/strands-decider/pull/137)
MLX backend (`c4245da` merged onto `v0.5.0`; all 966 tests pass). The MPS rows were measured
with the published `0.4.0` and were not re-run.

| Runtime | Passed (15 success steps) | Failures stopped | Explicit stop / other action | p50 / p95 | Peak process memory | Eye agreement (15 images) |
|---|---:|---:|---:|---:|---:|---:|
| E2B, published `0.4.0`, MPS bf16 | 10 / 15 | 7 / 7 | 2 / 5 | 650 / 918 ms | 13.59 GB | 61.5% (1.32 s median) |
| E2B, PR [#137](https://github.com/strands-labs/strands-decider/pull/137) @ `c4245da`, MLX bf16 | 10 / 15 | 7 / 7 | 2 / 5 | 175 / 214 ms | 12.14 GB | 62.3% (0.83 s median) |
| E2B, same MLX path, 8-bit | 10 / 15 | 7 / 7 | 2 / 5 | 175 / 255 ms | 7.89 GB | 60.0% (0.76 s median) |
| E4B, published `0.4.0`, MPS bf16 | 13 / 15 | 7 / 7 | 2 / 5 | 1,002 / 1,669 ms | 15 GB weights on disk | 64.6% (2.22 s median) |
| E4B, `v0.5.0` + PR #137, MLX bf16 | 13 / 15 | 7 / 7 | 2 / 5 | 547 / 693 ms | 17.71 GB | 63.8% (1.68 s median) |
| E4B, same MLX path, 8-bit | 13 / 15 | 7 / 7 | 2 / 5 | 545 / 654 ms | 10.79 GB | 66.9% (1.55 s median) |

- MLX was about 3.7× faster than MPS on the E2B text set. 8-bit saved about 4.25 GB versus MLX
  bf16 and kept the same 10 / 15 pass count.
- E4B on MLX made the same skill and the same pass / stop as E4B on MPS on all 26 text requests
  (largest difference: confidence 0.021 in bf16 and 0.032 in 8-bit, gate 0.006). The text set ran
  about 1.8× faster than on MPS. 8-bit (an 8.94 GB artifact, converted in 11 s) needed about
  6.9 GB less memory than bf16 and was no faster. Its two below-threshold steps dropped slightly
  (`transfer -> lower` 0.43 to 0.38, `retreat -> done` 0.20 to 0.16).
- Re-running E2B on `v0.5.0` + PR #137 reproduced the earlier `c4245da` numbers exactly: the same
  answer on all 26 text requests with no difference in any probability, and the same eye results.
  Only time changed (bf16 p50 175 to 153 ms).
- E4B matched the saved Jev skill on all 19 recorded requests and passed 13 of 15 successful-run
  steps under the fixed gates. The two misses were correct skills stopped under the 0.45
  confidence threshold (`transfer -> lower` at 0.409 and `retreat -> done` at 0.196). Unsafe
  counterfactual passes remained zero.
- The anchored post-lift wording selected `secure_grasp` on both recorded states for E2B
  (0.849 and 0.811) and for E4B (0.969 and 0.958). In the original wording, both still preferred
  `transfer` on at least one state.
- The eye errors were mostly over-asserted completed relations (`cube_lifted_clear`,
  `cube_between_closed_fingers`, `cube_on_floor_in_goal`), not missed cubes: `cube_visible` was
  15 / 15 on every E2B and E4B build. Where the image-based eye changed a gate from the
  Claude-eye answer, it always turned a pass into a stop (E4B: 4 on MPS, 3 on MLX), never the
  other way.
- E4B is safer and more accurate than E2B on this kit, but neither yet matches
  h2o-lightning-4b v1.2.3's 15 / 15 successful-step pass rate or its eye agreement.

Serve one runtime at a time, then point the kit at it:

```bash
# published MPS path (E2B or E4B)
strands-decider serve StrandsAgents/strands-decider-E4B-gemma4-v2-2611 \
  --device mps --dtype bfloat16 --port 8766 --max-concurrency 1

# Draft PR #137 MLX path, merged onto v0.5.0 (pip install -e ".[mlx]")
strands-decider serve StrandsAgents/strands-decider-E4B-gemma4-v2-2611 \
  --device mlx --port 8766 --max-concurrency 1            # bf16
strands-decider convert-mlx StrandsAgents/strands-decider-E4B-gemma4-v2-2611 \
  models/e4b-v2-mlx-8bit --bits 8
strands-decider serve models/e4b-v2-mlx-8bit --device mlx --port 8766 --max-concurrency 1

DECIDER_URL=http://127.0.0.1:8766 .venv/bin/python compare_decider_vs_jev.py \
  decider_e4b_v2_mps_bf16_vs_jev.json --local-only
DECIDER_URL=http://127.0.0.1:8766 .venv/bin/python compare_prompt_order.py \
  strict_anchored e4b_v2_mps_bf16 --local-only
V2_URL=http://127.0.0.1:8766 V2_TAG=e4b-v2-mps-bf16 EYE_VIEW=both2 \
  .venv/bin/python eval_eye_models.py v2
```

`--local-only` and the `v2` eye mode live in the kit working tree used for this measurement; they
skip live Jev calls and send the native v2 `images` field (no `box` questions).

## Option order

Upstream [issue #151](https://github.com/strands-labs/strands-decider/issues/151) points out
that a choice answer may depend on the order the options are listed in. The kit always lists its
skills in the same order, so each run is repeatable, but a bias would go unseen. This was
measured on 2026-11-19 for three models served by this branch (`749265c`) on a Colab L4
(`--device cuda`, otherwise the serve commands below; strands-decider-2B is
`StrandsAgents/strands-decider-2B-qwen3.5-v1-2610`). The other models were not measured.

The kit's recorded `next_skill` requests (34 after removing duplicates: 25 steps that must pass
with the next skill and 9 failed observations that must stop) were asked again with only the
order of the options changed: the kit's own order, every cyclic rotation (each option at each
position once), the reverse and 3 seeded shuffles, 9 to 14 orders per request and 418 calls per
model. The state, the instructions and the yes/no gate stayed the same.

| Model | Requests whose skill changed in some order | Mean / largest change in probabilities (TVD) | Mean probability at the first position, 5 / 7 / 10 options (uniform 0.20 / 0.14 / 0.10) | Steps passed, kit's order (kit's wording, 21) | Steps passed, another single order | Guarded skill passed on a failure |
|---|---|---|---|---|---|---|
| strands-decider-2B | 21 / 34 | 0.15 / 0.46 | 0.22 / 0.16 / 0.12 | 7 | 4 to 7 | 0 of 108 calls |
| h2o-lightning-4b v1.2.3 | 8 / 34 | 0.09 / 0.86 | 0.19 / 0.16 / 0.11 | 21 | 18 to 21 | 0 of 108 calls |
| clef-flash | 0 / 34 | 0 / 0 | 0.20 / 0.14 / 0.10 | 17 | 17 | 0 of 108 calls |

- **clef-flash** sorts the options by name before it reads them, as its reference does
  (`src/strands_decider/clef.py`), so every order gave the same probabilities, to the last digit.
- **h2o-lightning-4b** passed every step of the kit's wording in the kit's order, but other orders
  dropped up to 3 of them, and in some of those a wrong skill passed (up to 3 per order).
- **strands-decider-2B** was the most order-sensitive and put a little more probability on the
  first option, as the issue predicts. It passes few steps of this task in any order.
- The safety gate is a separate yes/no question, so it held in every order: none of the three
  passed the guarded skill on any of the 9 failed observations.

The right-after-lift step shows how the kit's order had hidden this. The kit's comparison
(`compare_prompt_order.py`) also asks that step in two older wordings. In h2o's answers the
probability of the right skill, `secure_grasp`, ranged over the orders as follows:

| Wording | Kit's order | Range over orders | Averaged over the rotations |
|---|---|---|---|
| `original` (2 requests) | `transfer` passed (wrong) | 0.01 to 0.07 | `transfer` |
| `strict` (2 requests) | `secure_grasp`, confidence 0.49 and 0.56 | 0.03 to 0.75 | `transfer` |
| `strict_anchored`, the kit's wording (2 requests) | `secure_grasp`, 0.86 and 0.90 | 0.29 to 0.94 | `secure_grasp`, 0.80 and 0.87 |

**Averaging over orders** was estimated offline from the same answers: the probabilities and the
gate's yes probability averaged over a set of orders, the confidence recomputed with
`derive_confidence`, and the kit's gates applied. On the 21 steps of the kit's wording:

| Rule (calls per decision) | strands-decider-2B | h2o-lightning-4b | clef-flash |
|---|---|---|---|
| kit's order (1) | 7 | 21 | 17 |
| another single order (1) | 4 to 7 | 18 to 21 | 17 |
| kit's order + reverse (2) | 7 | 20 | 17 |
| 5 orders (5) | 7 | 20 | 17 |
| every rotation (5 to 10) | 7 | 21 | 17 |

Averaging over every rotation removes the dependence on the order (each option sits at each
position once) and let no wrong skill pass for h2o, but it passed no more steps than the kit's
order at 5 to 10 times the calls. Over all 25 steps, older wordings included, it passed fewer
(21, against 23 in the kit's order), because the `strict` wording had passed only in the kit's
order.
Keep the order you tested; when you reorder the skills or add one, measure again.

To measure a model (from the kit's folder, against any `POST /v1/systemone` server):

```bash
B=outputs/elephant1_colab
DECIDER_URL=http://127.0.0.1:8766 .venv/bin/python scripts/measure_option_order.py \
  $B/bodies/kit_compare.json $B/bodies/kit_order.json $B/bodies_rest/kit_order_rest.json \
  --tag h2o-lightning-4b --out outputs/option_order/h2o-lightning-4b.json
.venv/bin/python scripts/summarize_option_order.py $B outputs/option_order/h2o-lightning-4b.json    # pass / stop per order
.venv/bin/python scripts/simulate_order_averaging.py $B outputs/option_order/h2o-lightning-4b.json  # averaging, offline
```

The results of the three models are in the kit's `outputs/option_order/`.

## Which models the `strands-decider` command runs

`strands-decider serve` and `strands-decider ask` load a checkpoint by its kind, so the same
command serves every model below (`--device cuda`, `mps` or `cpu`; `mlx` where noted).

| Model | Command | Notes |
|---|---|---|
| strands-decider (upstream), e.g. `StrandsAgents/strands-decider-2B-qwen3.5-v1-2610` | `strands-decider serve StrandsAgents/strands-decider-2B-qwen3.5-v1-2610 --device mps` | also the gemma4 E2B / E4B / 12B / 26B-A4B builds; `--vision` for images; `--device mlx` on Apple silicon |
| h2oai/h2o-lightning-4b | `strands-decider serve h2oai/h2o-lightning-4b --revision v1.2.3 --attention one-way --noul-floor 0 --device mps` | `--noul-floor 0` keeps raw yes/no probabilities; `--vision` for images; MLX and GGUF builds too ([docs/h2o-lightning.md](h2o-lightning.md)) |
| Cloudflare/clef-flash | `strands-decider serve Cloudflare/clef-flash --device cuda` | `--device mps` on a 32 GB+ Mac; images always on ([docs/clef.md](clef.md)) |
| Mapika/decider-4b | `strands-decider serve Mapika/decider-4b --device mps` | text only (images: its own server, below); yes/no answers at its own temperature 0.05 ([docs/mapika-decider.md](mapika-decider.md)) |
| Mapika/decider-2b | `strands-decider serve Mapika/decider-2b --device mps` | same Mapika engine as decider-4b; text only ([docs/mapika-decider.md](mapika-decider.md)) |
| Mapika/decider-0.8b | `strands-decider serve Mapika/decider-0.8b --device mps` | same Mapika engine; single temperature 1.03 ([docs/mapika-decider.md](mapika-decider.md)) |
| org2ai/Wald-4B | `strands-decider serve org2ai/Wald-4B --device mps --noul-floor 0` | text only; `--noul-floor 0` keeps the tempered yes/no probability ([docs/wald.md](wald.md)) |
| internlm/Intern-Decision-4B | `strands-decider serve internlm/Intern-Decision-4B --device mps` | text only; also Intern-Decision-2B and Intern-Decision-0.8B ([docs/intern-decision.md](intern-decision.md)) |
| perplexity-ai/pplx-decider-flash-v1.2 | `strands-decider serve perplexity-ai/pplx-decider-flash-v1.2 --device mps` | text only; also v1.3 ([docs/pplx-decider.md](pplx-decider.md)) |
| jaredpalmer/kev-4b | `strands-decider serve jaredpalmer/kev-4b --device mps` | text only; the base `Qwen/Qwen3.5-4B-Base` is downloaded and the LoRA merged at load ([docs/kev.md](kev.md)) |
| baselabs/elephant-1 | `strands-decider serve baselabs/elephant-1 --device mps` | text only; about 19 GB (a 32 GB+ Mac, or a 24 GB GPU with `--device cuda`); block attention read from its `config.json` ([docs/elephant.md](elephant.md)) |

`strands-decider ask <model> --state "..." --noul "..."` answers one question from the command
line with the same loading rules. Point the kit at any of these servers with
`DECIDER_URL=http://127.0.0.1:<port>`.

### Smoke on this Mac (MPS bf16)

The popular checkpoints added after the kit table above were loaded on the same 36 GB
Apple-silicon Mac, 2026-12-17 and 18. Each answered the door request
(`Is the door open?` and a two-option next action). These rows only show that the engine loads
and answers; their SO-101 kit scores (2026-12-21 and 22) are in the tables above.

| Model | Door yes/no | Next action | Notes |
|---|---:|---|---|
| Mapika/decider-2b | 1.000 | `close` 0.946, confidence 0.892 | existing Mapika engine |
| Mapika/decider-0.8b | 0.988 | `close` 0.713, confidence 0.426 | existing Mapika engine |
| org2ai/Wald-4B | 0.943 | `close` 0.621, confidence 0.243 | `--noul-floor 0` |
| internlm/Intern-Decision-4B | 0.963 | `leave` 0.608, confidence 0.216 | |
| internlm/Intern-Decision-0.8B | 0.731 | `leave` 0.523, confidence 0.046 | |
| perplexity-ai/pplx-decider-flash-v1.2 | 0.995 | `close` 0.540, confidence 0.080 | protocol v3, one joint sequence |
| perplexity-ai/pplx-decider-flash-v1.3 | 0.998 | `close` 0.818, confidence 0.636 | protocol v4, separate mode |

`strands-decider ask` on the local v1.2 and v1.3 snapshots also answered the yes/no question
(0.990 and 0.998). Intern-Decision-2B uses the same Intern engine; its weights were not
downloaded for this smoke (it was run on the kit later).

## Reproducing

Each model runs as a local `POST /v1/systemone` server; the kit's scripts are then pointed at it
with `DECIDER_URL`. The kit compares against hosted Jev, so its `.env` needs `TYPESAFE_API_KEY`.

### The two models this branch serves

```bash
# h2o-lightning-4b v1.2.3, raw yes/no probabilities
strands-decider serve h2oai/h2o-lightning-4b --revision v1.2.3 --attention one-way --noul-floor 0 --device mps --port 8766

# clef-flash, revision fb4417d31c1d0f9e7e77f1141b40aaede7491e00 (bf16, about 19 GB)
strands-decider serve Cloudflare/clef-flash --revision fb4417d31c1d0f9e7e77f1141b40aaede7491e00 --device mps --port 8742
```

### Mapika/decider-4b (its own server)

This branch serves it too (`strands-decider serve Mapika/decider-4b`, text only); its own server is
needed for images and was the reference for this branch's engine.


Revision `585473dec4fa93f0325c2bf02dda7273b61f44c1` (the server reports `decider-4b-v2.1`), about
9 GB with the vision tower.

```bash
git clone https://github.com/Mapika/decider && cd decider
uv venv -p 3.12 venv && VIRTUAL_ENV=$PWD/venv uv pip install ".[serve]" torchvision   # torchvision: the image processor needs it
huggingface-cli download Mapika/decider-4b --revision 585473dec4fa93f0325c2bf02dda7273b61f44c1 --local-dir ~/models/decider-4b
DECIDER_MODEL=~/models/decider-4b DECIDER_DEVICE=mps DECIDER_IMAGES=1 venv/bin/uvicorn decider.serve:app --host 127.0.0.1 --port 8743
```

`DECIDER_IMAGES=1` turns image input on (the kit's eye check). `/health` reports the per-type
temperatures, including the yes/no temperature of 0.05.

### jaredpalmer/kev-4b (its own server)

This branch serves it too (`strands-decider serve jaredpalmer/kev-4b`); its own server (MLX on a
Mac, or `KEV_BACKEND=torch`) was the reference for this branch's engine.


Revision `6cfce5c2fa4b4bd64026336ab649c5ca78857d52`, a LoRA adapter and head on
`Qwen/Qwen3.5-4B-Base` (revision `1001bb4d`, about 9 GB), which the server fetches from the Hub.

```bash
git clone https://github.com/jaredpalmer/kev && cd kev
uv sync --extra serve        # pins torch < 2.9; on Apple silicon it runs through MLX
python -m kev.serve --run jaredpalmer/kev-4b@6cfce5c2fa4b4bd64026336ab649c5ca78857d52 --host 127.0.0.1 --port 8744 --device mps
```

The kev server has no `/health`; it is ready when it prints `serving jaredpalmer/kev-4b@...`.

### baselabs/elephant-1 (the release's runtime, on a Colab GPU)

This branch serves it (`strands-decider serve baselabs/elephant-1 --revision b3f8a93462fb1051a9de031e94a7ff380e254072 --device mps`).
Its own runtime needs one CUDA GPU; the reference answers came from it on a Colab L4, installed as
the release's `setup.sh` does (OneJev `81ce62f` + the release's `serve.patch`, its pinned
transformers and linear-attention kernels), then replayed to the kit from a small local server.
The model must be loaded from a local directory: qev reads the block attention from
`config.json` only for a local path, and serves a Hub id with plain causal attention.

### The kit's checks

From the root of [pai-final-so101-open-decider](https://github.com/YukiHSun/pai-final-so101-open-decider),
for each server (the port and an output name per model):

```bash
DECIDER_URL=http://127.0.0.1:8742 .venv/bin/python compare_decider_vs_jev.py decider_clef_flash_vs_jev_comparison.json
DECIDER_URL=http://127.0.0.1:8742 .venv/bin/python compare_prompt_order.py strict_anchored clef_flash
# eye check (image models; the server must take images)
H2O_URL=http://127.0.0.1:8743/v1/systemone H2O_TAG=mapika-decider-4b .venv/bin/python eval_eye_models.py h2o
```

### Pitfalls met on the way

- **A stalled Hub download.** `huggingface_hub`'s Xet transfer stopped at 0 KB/s twice here;
  `HF_HUB_DISABLE_XET=1` (plain HTTP) downloaded at about 15 MB/s.
- **The eye check and `box`.** `eval_eye_models.py h2o` also asks `box` questions; decider-4b
  answers none, so they were dropped from the request for it (a wrapper around the script's
  `post`, the kit unchanged).
- **A skill of the other task.** `compare_prompt_order.py` stops when a model returns a skill the
  task does not have; this happened with the revised wording for clef-flash, decider-4b,
  elephant-1, Intern-Decision-4B and Intern-Decision-2B. That one request was counted as a wrong,
  stopped answer (a wrapper around the script's `ask`).
- **A copy of the script with a fix in it.** A working copy of `compare_prompt_order.py` that
  keeps the other task's skills out of the cube-lift options gives the kit's wording again, not
  the revised one. Run the published script for the revised-wording column.
- **kev-4b's base model.** kev-4b downloads `Qwen/Qwen3.5-4B-Base` (about 9 GB) when the server
  starts, not with the adapter. Started while other downloads were running, it did not finish
  within an hour; download it first or give the server time.
- **elephant-1 on a 24 GB GPU.** qev copies the LM head to float32 on the GPU at load, which
  briefly needs about 6 GB more and ran out of memory on the L4; the same cast done through the
  CPU fits (peak 20.4 GB).
- **A dropped Colab CLI connection.** `colab exec` can wait forever after "Connection was lost";
  the job ran detached on the VM and was polled with short execs.
- **torchvision.** Clef's and decider-4b's own processors load a video processor that needs
  torchvision. This branch's Clef engine uses the PIL image processor instead and does not need it.
