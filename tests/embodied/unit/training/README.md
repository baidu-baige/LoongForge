# Training regression tests

Run from the repository root in a separate Torch training environment.

```bash
python -m pytest -q tests/embodied/unit/training -rsx
python -m pytest -q tests/embodied/unit -rsx
```

The tests use CPU Torch, Gloo, torchdata, pytest and the normal trainer imports.
Recipe discovery requires the embodied training packages. PEFT is needed for the
adapter round trip. Use a Torch build with CPU FSDP2 support. Review skips and
expected failures before interpreting the totals. No pretrained weights, real
training data, simulator or remote logging service are needed.

## What the tests exercise

| Module | Scope |
| --- | --- |
| `test_catalog.py` | Resolve every registered name to the right family, engine and file. Compose Megatron configs with Hydra. Inspect Torch model and data sections. Parse additional YAML files including overrides, component definitions and converters. |
| `test_recipes.py` | Construct registered Torch SFT trainers via CLI parsing. Check two logical ranks against live readers. Exercise two restarts and epoch rollover on finite inputs. Test the real GR00T-N1.7 sharded iterable with synthetic episodes, plus a second restart separately. Check fixed epochs, VLDA epoch keys, balanced sampling switches and trajectory dispatch. |
| `test_data_contracts.py` | Compare map and iterable transforms with reference features. Check stream cursors, worker-local randomness, prefetching and partial tails. The worker fixture explicitly checkpoints its private generator. |
| `test_preprocessing.py` | Exercise the FastWAM, LingBot-VA and VPP2 loader, transforms and collation with small in-memory samples. Check missing and masked text cache entries, latent padding, normalization, camera order, the explicit RoboDojo pipeline and DreamZero feature attachment. Test both padding sides and bridge metadata in the LLM SFT collator with a local tokenizer. |
| `test_lifecycle.py` | Drive the public train entry point, including setup, hooks, frozen modules, factory optimizers, final save, worker shutdown and resume. Compare real DCP, PT and safetensors checkpoints at three cuts. Exercise asynchronous DCP, step zero and PEFT adapter restore. |
| `test_optimizer.py` | Check first-match parameter assignment, bias/norm and explicit weight decay exemptions. Restore every scheduler advertised by TrainingArgs before warmup ends and follow its LR through decay. |
| `test_training_state.py` | Check SGD against an analytic reference, masked losses, clipping, invalid gradients, log cadence, regression rejection of invalid losses and incomplete checkpoints. Compare a two-step run against a one-step save and a resumed update in two Gloo processes. |

The distributed matrix covers DDP, static-graph DDP, ZeRO-1, mixed-dtype
ZeRO-1 with FP32 masters, and FSDP2 with DCP, PT and safetensors. Static DDP
repeats its bootstrap reduction on a fresh wrapper. Allow two FP32 epsilons
of relative error for its gradient norm and optimizer moments. Parameters
and per-step losses still require exact equality.

## Interpreting scope

- The recipe matrix tests input order. It substitutes small datasets, identity
  transforms and a list collator. `recipes.py` reads literal strategy and sampler
  flags from the first regression launcher for each known name. Other recipes
  use parser defaults. Shell scripts are never executed. A parsed distributed
  option does not initialize that backend.
- Model-specific tests use tiny policies or synthetic inputs. GR00T exercises
  eager training. LingBot-VLA-v2 uses a stand-in teacher and the real look-ahead
  queue and TensorWise optimizer. LingBot-VA checks the eager device guard
  math and metric mapping. VLDA exercises teacher EMA, saved statistics and
  manifest rejection. RoboDojo checks DeepSpeed argument parsing and collation.
- The CPU suite does not establish full-model parity, worker RNG capture for
  arbitrary transforms, CUDA graph behavior, DeepSpeed execution, Megatron
  runtime registration or GPU performance. Use the [embodied regression framework](../../README.md)
  for model-specific losses, precision and throughput.

## Known failure boundaries

The finite sampler tests require [#454](https://github.com/baidu-baige/LoongForge/pull/454)
or equivalent restoration behavior. Do not mark those failures as expected.

Two additional regressions have strict expected-failure checks. One compares
the first batch after a second restart of the sharded stream. The other compares
model updates when a second iterator consumes randomness after the first
iterator restores the checkpoint RNG. Only the specific mismatch is marked.
A setup error or an unexpected pass fails the test. To inspect the raw failures,
run the following command.

```bash
python -m pytest tests/embodied/unit/training --runxfail -k 'second_stream_restart or auxiliary_loader_resume_rng'
```
