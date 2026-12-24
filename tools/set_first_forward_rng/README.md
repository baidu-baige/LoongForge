# Set First-Forward RNG

## Background

When comparing different network construction frameworks, both runs may start
with the same model seed but still reach different RNG states before their first
forward. Model construction, weight loading, and distributed wrapping can consume
different numbers of random values.

This tool moves the RNG alignment point to immediately before the first training
forward. It lets both implementations start with the same RNG state on each
corresponding rank, without changing the trainer or training script.

The tool only aligns the RNG state at the forward boundary. Matching sampled
values still requires matching weights, input batches, sampling shapes, devices,
and random draw order inside the forward.

## Features

- Wraps an existing shell script or `torchrun` command without modifying the
  training code.
- Installs a one-shot global `torch.nn.Module` forward pre-hook through a
  `sitecustomize` bootstrap.
- Sets each rank's Python, NumPy, and PyTorch RNGs to `base_seed + global_rank`.
  For example, `--first_forward_seed 42` uses seeds `42`, `43`, `44`, and `45`
  for ranks 0 through 3.
- Uses the initialized `torch.distributed` rank when available, otherwise the
  `RANK` environment variable, and finally rank 0 for standalone processes.
- Skips calls made in `eval()` mode, with gradients disabled, or inside a
  DataLoader worker. The hook remains installed until the first qualifying
  training forward.
- Logs one line per training rank to stderr and removes the hook after seeding:

  ```text
  [first-forward-rng] rank=2 seed=44 module=torch.nn.parallel.distributed.DistributedDataParallel
  ```

- Keeps PyTorch imports lazy in auxiliary Python processes that never import
  `torch.nn.modules.module`.

## Usage

```text
python3 tools/set_first_forward_rng/first_forward_rng.py \
  --first_forward_seed SEED -- COMMAND [ARG ...]
```

The launcher:

1. Validates `--first_forward_seed` in `[0, 2**32)`.
2. Sets `SHARED_FIRST_FORWARD_SEED` in the child process environment.
3. Prepends `bootstrap/` to `PYTHONPATH` so Python loads `sitecustomize.py`.
4. Executes the training command with its arguments unchanged.

Use the same base seed for both runs being compared. To run a baseline without
first-forward reseeding, launch the training command directly and make sure
`SHARED_FIRST_FORWARD_SEED` is unset.

The training interpreter must:

- have Python, PyTorch, and NumPy available;
- inherit `PYTHONPATH`;
- load `sitecustomize.py` normally, so do not start it with `python -S`;
- run outside CUDA graph capture.

Check for one `[first-forward-rng]` line per training rank and confirm that the
reported module is the expected model entry point.

## Example

### Wrap a shell training script

```bash
python3 tools/set_first_forward_rng/first_forward_rng.py \
  --first_forward_seed 42 -- bash train.sh
```

### Wrap a torchrun command

```bash
python3 tools/set_first_forward_rng/first_forward_rng.py \
  --first_forward_seed 42 -- \
  torchrun --nproc_per_node=8 train.py --config config.yaml
```

### Run a baseline without reseeding

```bash
unset SHARED_FIRST_FORWARD_SEED
bash train.sh
```

### LingBot-VA RoboTwin comparison

Arch and legacy each ran for 100 steps on four GPUs with the same initial
weights and per-rank sample order. With `--first_forward_seed 42`, the mean
absolute difference in total loss across the 100 matched steps fell from
`0.0287255` to `0.0005373` (98.1% lower).

![LingBot-VA RoboTwin total loss curves and per-step absolute differences with and without first-forward RNG reseeding](./total_loss.png)

The top row shows the baseline and the bottom row shows first-forward
reseeding. The left panels show total loss and the right panels show the
per-step absolute difference between arch and legacy.

## Limitations

- **First qualifying module, not necessarily the outermost model.** The hook
  is global and fires on the first `torch.nn.Module` called in training mode
  with gradients enabled. A grad-enabled warmup or auxiliary module can consume
  the hook before the main model is called. Check the module name in the log.
- **Direct `forward()` calls bypass module hooks.** Only normal `module(...)`
  calls trigger the `torch.nn.Module` forward pre-hook.
- **RNG alignment is only the starting point.** Forward-internal random draw
  order, tensor shapes, device placement, and data batches must also match for
  sampled noise and timesteps to agree.
- **`sitecustomize.py` is a singleton name.** Prepending `bootstrap/` to
  `PYTHONPATH` can shadow another `sitecustomize.py` supplied by the runtime or
  the training environment.
- **A malformed environment variable fails during import.**
  `SHARED_FIRST_FORWARD_SEED` must be a valid integer when set. Use the launcher
  CLI for validation, or unset the variable for baseline runs.
- **No automatic validation that seeding occurred.** If the log has no
  `[first-forward-rng]` line, the bootstrap was not loaded or no qualifying
  training forward ran.
