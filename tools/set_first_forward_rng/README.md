# Set first-forward RNG

Wrap a Python training command to align the default RNGs of corresponding ranks
immediately before their first training forward. This lets you compare arch and
legacy implementations from the same RNG starting point even if model setup
consumes different amounts of randomness. The launcher accepts your existing
shell script or `torchrun` command without changes to the trainer.

```bash
python3 tools/set_first_forward_rng/first_forward_rng.py \
  --first_forward_seed 42 -- bash train.sh

python3 tools/set_first_forward_rng/first_forward_rng.py \
  --first_forward_seed 42 -- torchrun --nproc_per_node=8 train.py --config config.yaml
```

Use the same base seed on both sides. The launcher passes it to Python child
processes as `SHARED_FIRST_FORWARD_SEED` and adds `bootstrap/` to `PYTHONPATH`
so Python loads `sitecustomize.py`.

The first call to any `torch.nn.Module` in training mode with gradients enabled
and outside a DataLoader worker sets the Python, NumPy and PyTorch default
CPU/CUDA RNGs to `base_seed + global_rank`. The hook uses rank zero when neither
an initialized process group nor `RANK` is available. It logs the rank, effective
seed and module to stderr, then removes itself so later forwards advance the
RNGs normally.

Check for one `[first-forward-rng]` line per training rank and confirm the module
is the expected training entry point. A grad-enabled training-mode warmup or
auxiliary module can trigger the hook first. Direct `forward()` calls bypass
module hooks. The training interpreter must have PyTorch and NumPy available,
inherit `PYTHONPATH`, and load the tool's `sitecustomize.py`.

Run both jobs with matching weights and input batches, outside CUDA graph
capture. For a baseline without first-forward reseeding, launch the training
command directly with `SHARED_FIRST_FORWARD_SEED` unset.

## LingBot-VA RoboTwin example

Arch and legacy each ran for 100 steps on four GPUs with the same initial
weights and per-rank sample order. With `--first_forward_seed 42`, the mean
absolute difference in total loss across the 100 matched steps fell from
`0.0287255` to `0.0005373` (98.1% lower).

![LingBot-VA RoboTwin total loss curves and per-step absolute differences with and without first-forward RNG reseeding](./total_loss.png)

The top row shows the baseline and the bottom row shows first-forward
reseeding. The left panels show total loss and the right panels show the
per-step absolute difference between arch and legacy.

Reseeding aligns the starting RNG state. Matching the sampled values still
depends on how each implementation draws random numbers inside the forward.
