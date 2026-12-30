# Whole-image parallelism for RiceViT

## When to use it

Try this when a large fraction of a packed sequence consists of **image tokens from many images**. Common examples include multi-page document QA, OCR over page scans, and reasoning across several documents. The relevant quantities are the number of patches **after preprocessing** and how evenly they can be split across images.

With ordinary decoder context parallelism (CP), each rank in the CP group on the encoder stage processes all images before the model partitions the combined embeddings. A 2×2 projector merges four patches into one decoder image token. A pack with 100,000 image tokens therefore sends 400,000 patches plus one CLS token per image through RiceViT on each rank.

With whole-image parallelism, each rank runs RiceViT and the projector on its assigned images. For an illustrative 131,072-token pack with 64 images of 88×88 patches, 123,904 positions (94.53%) are image tokens.

| Work per rank on the encoder stage | Ordinary CP8 | CP8 with image parallelism |
| --- | ---: | ---: |
| Images encoded | 64 | 8 |
| RiceViT tokens including CLS | 495,680 | 61,960 |
| Rows produced locally by the projector | 123,904 | 15,488 |
| Projected rows available for embedding insertion | 123,904 | 123,904 |

These counts describe the work assigned to the vision modules. Each rank still holds the original input and the full merged embeddings. Peak memory and throughput depend on the model, communication and the largest image. A single large image stays on one rank. For text-heavy packs, a few images or heavily skewed image sizes, the communication overhead can outweigh the benefit.

## Configuration

The feature defaults to off. For the [LLaVA-OneVision 1.5 configuration](../../configs/models/llava_onevision/llava_onevision_1_5_4b.yaml), set the following options on the training command. Adjust the global batch size and world size to match the chosen CP and pipeline sizes.

```bash
--tensor-model-parallel-size 1 \
--micro-batch-size 1 \
--context-parallel-size 8 \
--enable-vision-image-parallel
```

The decoder supplies the CP group. The vision modules keep their usual internal CP size of one. With decoder CP=1, the original forward path runs. The feature adds no checkpoint keys.

- Use RiceViT with zero attention and hidden dropout, the 2×2 MLP projector, and still images with even patch-grid height and width. Text-only batches use the existing dummy path.
- All ranks in one CP group must receive the same pack, including image order and preprocessing. Separate DP replicas may process different packs.
- Disable VPP, ChunkPipe, encoder/full heterogeneous DP, ViT/VLM DP balancing, and MoE expert communication overlap. Video, DeepStack and FP8/FP4 vision modules are unsupported.
- For a short diagnostic run, add `--vision-image-parallel-debug`. It checks input IDs and sampled pixels and prints the image counts, ViT token loads and total projected rows. Remove it for timing. Basic modality, count and grid checks stay active.

## How it works

The scheduler assigns whole images in decreasing patch count to the least-loaded rank. It keeps each image's CLS token and attention boundaries intact. An empty rank runs a dummy 2×2 patch grid and discards its output so that gradients and hooks remain connected.

Each owner writes its projected rows into their original positions in a zero-filled tensor. A CP sum reconstructs the ordered result before the usual image-placeholder insertion and decoder CP split. Backward sums gradients from the consumers and returns only the owner's rows. Parameter-gradient reduction stays with DDP. This adds one projected-tensor all-reduce in each direction plus consistency checks.

## Verification

From the repository root, run the distributed test with small PyTorch modules. Use `--backend nccl` instead for a GPU run.

```bash
torchrun --standalone --nproc-per-node=8 tests/vision_image_parallel/test_distributed.py --backend gloo
```

The test compares forward outputs, gradients and optimizer updates against replicated execution. The eight-process run also checks the synthetic pack above. For end-to-end validation, compare the same checkpoint and packed batch with the flag off and on, keeping the seed, attention backend, CP and loss settings fixed. Check first-step loss, gradient norms and vision parameter updates on a batch that fits both paths. Then measure peak per-rank memory and step time on representative image-heavy packs.
