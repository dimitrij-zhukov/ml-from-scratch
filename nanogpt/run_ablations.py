import argparse
import time
from pathlib import Path
import torch
from model import BGLM, GPTConfig


def load_data(path: str = "input.txt"):
    text = Path(path).read_text(encoding="utf-8")
    chars = sorted(list(set(text)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
    n = int(len(data) * 0.9)
    return data[:n], data[n:], len(chars)


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, block_size, batch_size, eval_iters, device):
    out = {}
    model.eval()
    for split, data in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(data, block_size, batch_size, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def run_training_ablation(
    name: str,
    note: str,
    config: GPTConfig,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    batch_size: int,
    max_iters: int,
    eval_iters: int,
    lr: float,
    seed: int,
    device: str,
):
    torch.manual_seed(seed)
    model = BGLM(config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    t0 = time.perf_counter()
    for _ in range(max_iters):
        xb, yb = get_batch(train_data, config.block_size, batch_size, device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    elapsed = time.perf_counter() - t0

    losses = estimate_loss(
        model, train_data, val_data, config.block_size, batch_size, eval_iters, device
    )
    ms_per_step = (elapsed / max_iters) * 1000.0
    print(
        f"[{name}] params={n_params:,} | train={losses['train']:.4f} | "
        f"val={losses['val']:.4f} | {elapsed:.1f}s ({ms_per_step:.1f} ms/step)"
    )
    return {
        "name": name,
        "change": note,
        "params": n_params,
        "train_loss": losses["train"],
        "val_loss": losses["val"],
        "elapsed_s": elapsed,
        "ms_per_step": ms_per_step,
    }


def run_kv_benchmark(voc_size: int, prompt_len: int, max_new_tokens: int, seed: int, device: str):
    torch.manual_seed(seed)
    config = GPTConfig(voc_size=voc_size, dropout=0.0)
    model = BGLM(config).to(device)
    model.eval()

    prompt = torch.randint(0, voc_size, (1, prompt_len), device=device)

    # Warmup
    _ = model.generate(prompt, max_new_tokens=4, use_cache=False)
    _ = model.generate(prompt, max_new_tokens=4, use_cache=True)

    results = {}
    for use_cache in (False, True):
        torch.manual_seed(seed)
        t0 = time.perf_counter()
        _ = model.generate(prompt, max_new_tokens=max_new_tokens, use_cache=use_cache)
        elapsed = time.perf_counter() - t0
        results[use_cache] = {
            "elapsed_s": elapsed,
            "tok_per_s": max_new_tokens / elapsed,
        }

    speedup = results[False]["elapsed_s"] / results[True]["elapsed_s"]
    print(
        f"[kv_benchmark] no_cache={results[False]['elapsed_s']:.2f}s "
        f"({results[False]['tok_per_s']:.1f} tok/s) | "
        f"cache={results[True]['elapsed_s']:.2f}s "
        f"({results[True]['tok_per_s']:.1f} tok/s) | speedup={speedup:.2f}x"
    )
    return results, speedup, config


def format_markdown(train_results, kv_results, speedup, kv_config, args, device: str) -> str:
    lines = [
        "# nanoGPT Ablation Log",
        "",
        (
            f"Setup: device=`{device}`, seed=`{args.seed}`, "
            f"baseline=`block_size=64, n_embd=64, n_head=4, n_layer=4, dropout=0.2, scale_attention=True`, "
            f"`batch_size={args.batch_size}`, `max_iters={args.max_iters}`, `eval_iters={args.eval_iters}`, `lr={args.lr}`."
        ),
        "",
        "## Training Ablations",
        "",
        "| Run | Change vs. Baseline | Params | Train Loss | Val Loss | Time (s) | ms/step |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in train_results:
        lines.append(
            f"| `{r['name']}` | {r['change']} | {r['params']:,} | "
            f"{r['train_loss']:.4f} | {r['val_loss']:.4f} | {r['elapsed_s']:.1f} | {r['ms_per_step']:.1f} |"
        )

    lines += [
        "",
        "## KV-Cache Inference Benchmark",
        "",
        (
            f"Model: `block_size={kv_config.block_size}, n_embd={kv_config.n_embd}, "
            f"n_head={kv_config.n_head}, n_layer={kv_config.n_layer}` | "
            f"prompt_len=`{args.prompt_len}`, max_new_tokens=`{args.bench_tokens}`."
        ),
        "",
        "| Mode | Time (s) | tok/s | Speedup |",
        "| --- | ---: | ---: | ---: |",
        f"| `use_cache=False` | {kv_results[False]['elapsed_s']:.2f} | {kv_results[False]['tok_per_s']:.1f} | 1.00x |",
        f"| `use_cache=True` | {kv_results[True]['elapsed_s']:.2f} | {kv_results[True]['tok_per_s']:.1f} | {speedup:.2f}x |",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Run nanoGPT ablations and KV-cache benchmark.")
    parser.add_argument("--data", type=str, default="input.txt")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-iters", type=int, default=1000)
    parser.add_argument("--eval-iters", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--prompt-len", type=int, default=16)
    parser.add_argument("--bench-tokens", type=int, default=200)
    parser.add_argument("--output", type=str, default="ablations.md")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_data, val_data, voc_size = load_data(args.data)

    base_kwargs = dict(
        voc_size=voc_size,
        block_size=64,
        n_embd=64,
        n_head=4,
        n_layer=4,
        dropout=0.2,
        scale_attention=True,
    )
    runs = [
        ("baseline", "none", GPTConfig(**base_kwargs)),
        ("no_scaling", "`scale_attention=False`", GPTConfig(**{**base_kwargs, "scale_attention": False})),
        ("single_head", "`n_head=1`", GPTConfig(**{**base_kwargs, "n_head": 1})),
        ("no_dropout", "`dropout=0.0`", GPTConfig(**{**base_kwargs, "dropout": 0.0})),
    ]

    train_results = [
        run_training_ablation(
            name=name,
            note=note,
            config=cfg,
            train_data=train_data,
            val_data=val_data,
            batch_size=args.batch_size,
            max_iters=args.max_iters,
            eval_iters=args.eval_iters,
            lr=args.lr,
            seed=args.seed,
            device=device,
        )
        for name, note, cfg in runs
    ]

    kv_results, speedup, kv_config = run_kv_benchmark(
        voc_size=voc_size,
        prompt_len=args.prompt_len,
        max_new_tokens=args.bench_tokens,
        seed=args.seed,
        device=device,
    )

    md = format_markdown(train_results, kv_results, speedup, kv_config, args, device)
    Path(args.output).write_text(md, encoding="utf-8")
    print(f"\nSaved results to {args.output}")


if __name__ == "__main__":
    main()