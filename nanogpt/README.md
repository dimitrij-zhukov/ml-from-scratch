# nanoGPT

This `nanogpt` project is a character-level GPT in PyTorch, built from scratch with heavy inspiration from [Andrej Karpathy](https://github.com/karpathy)'s *"Let's build GPT"* YouTube video. On top of the video, I independently extended it with vectorized multi-head attention, a KV cache, a `pytest` suite, a `Dockerfile`, and an ablation & benchmark log.

## Implemented Features

- **`CausalSelfAttention`:** Vectorized causal self-attention module that unifies the separate `Head` and `MultiHeadAttention` modules by adding a fourth dimension (`n_head`) for `q`, `k`, and `v`.
- **`GPTConfig`:** Configuration dataclass (`voc_size`, `block_size`, `n_embd`, `n_head`, `n_layer`, `dropout`, `scale_attention`) with `__post_init__` validation, making configs easy to read and reuse outside `model.py`.
- **KV Cache:** Implemented across all Transformer blocks in `BGLM.forward` and in `BGLM.generate`. Caches `k` and `v` so past tokens do not need to be recomputed at every decoding step. In `generate`, the cache resets and re-prefills on the last `block_size` tokens once the cached length (`T_prev`) reaches `block_size`.
- **`scale_attention`:** Toggle in `GPTConfig` used inside `CausalSelfAttention.score` so $1/\sqrt{d_k}$ attention score scaling can be disabled for ablations.

## Files

- `model.py`: Model implementation (`GPTConfig`, `CausalSelfAttention`, `FeedForward`, `Block`, `BGLM`) including KV-cached `forward` and `generate`.
- `train.py`: Trains the model on the Tiny Shakespeare dataset (`input.txt`), logs train/validation loss at fixed intervals, and generates sample text.
- `test_model.py`: `pytest` suite verifying model behavior, gradients, shapes, and KV-cache equivalence.
- `run_ablations.py`: Runs the training ablations and the KV-cache inference benchmark and writes the results to `ablations.md`.
- `ablations.md`: Markdown log of ablation metrics (`train_loss`, `val_loss`, `ms/step`, `tok/s`) and my conclusions.
- `Dockerfile`: Reproducible CPU-only container setup for running the test suite.

## How to Run

From the `nanogpt/` directory:

```bash
# Local
python -m pytest
python train.py
python run_ablations.py

# Docker
docker build -t nanogpt .
docker run --rm nanogpt
```

## Tests

The `pytest` suite (`8 passed`) checks:

- `test_scale`: Attention score variance with scaling enabled (~1.0) and disabled (~`head_size`).
- `test_dead_layer`: Verifies every parameter receives a gradient after a backward pass.
- `test_parametercount`: Verifies the exact parameter count matches the analytical calculation.
- `test_mask`: Verifies causal masking prevents earlier positions from attending to future tokens.
- `test_shape`: Verifies output `logits.shape` with and without `targets`.
- `test_loss`: Verifies `loss is None` without `targets`, scalar loss with `targets`, and initial loss close to $\ln(\text{voc\_size})$.
- `test_equivalence`: Verifies `BGLM.forward` produces identical logits with and without a KV cache.
- `test_generate_equivalence`: Verifies `BGLM.generate` produces identical token sequences with and without a KV cache (both below and above `block_size`, plus `max_new_tokens=0`).

## Results

- **Training ablations (212k params, 1,000 steps):** Disabling dropout (`dropout=0.0`) achieved the lowest validation loss (`2.0416` vs. `2.0965` baseline) in this small, underfitting regime.
- **KV-cache benchmark (10.8M default config, 200 new tokens on CPU):** `2.91x` generation speedup (`188.2` vs. `64.6 tok/s`).

Full tables and analysis are in [ablations.md](ablations.md).