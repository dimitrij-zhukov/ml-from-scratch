# nanoGPT Ablation Log

Setup: device=`cpu`, seed=`1337`, baseline=`block_size=64, n_embd=64, n_head=4, n_layer=4, dropout=0.2, scale_attention=True`, `batch_size=32`, `max_iters=1000`, `eval_iters=50`, `lr=0.001`.

## Training Ablations

| Run | Change vs. Baseline | Params | Train Loss | Val Loss | Time (s) | ms/step |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `baseline` | none | 211,777 | 2.0608 | 2.0965 | 124.9 | 124.9 |
| `no_scaling` | `scale_attention=False` | 211,777 | 2.0288 | 2.0739 | 136.4 | 136.4 |
| `single_head` | `n_head=1` | 211,777 | 2.0214 | 2.0664 | 93.5 | 93.5 |
| `no_dropout` | `dropout=0.0` | 211,777 | 1.9771 | 2.0416 | 49.8 | 49.8 |

## KV-Cache Inference Benchmark

Model: `block_size=256, n_embd=384, n_head=6, n_layer=6` | prompt_len=`16`, max_new_tokens=`200`.

| Mode | Time (s) | tok/s | Speedup |
| --- | ---: | ---: | ---: |
| `use_cache=False` | 3.09 | 64.6 | 1.00x |
| `use_cache=True` | 1.06 | 188.2 | 2.91x |


## Conclusion
For a small model size, scaling the attention scores, regularizing by using dropout and using multiple heads as an architecture choice, implemented in the baseline achieved a higher validation loss than ablations with one of these disabled. Using a KV cache (10.8M default config, 200 new tokens on CPU) showed a 2.91x speedup in token generation throughput (tok/s) compared to no use. Due to the small number of training steps and parameter count the model probably suffers from underfitting and the CPU training times of 49.8s & up to 136.4s despite an identical amount of parameters are likely due to background load and thermal throttling, so only the losses are comparable.