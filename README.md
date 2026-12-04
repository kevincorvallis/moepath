# moepath

Async lookahead expert prefetching and graph-ordered compact packs for SSD MoE streaming on Apple Silicon (MLX).

Built on MIT-licensed [Streamlx](https://github.com/srcterm/streamlx) primitives by Ian Hubbard, `moepath` adds two tools for single-stream SSD expert streaming (`--draft-head none`):

- **Confidence-gated lookahead prefetcher (`moepath/prefetch.py`)** using in-pool Shadow Slots (zero copy) and a dedicated parallel cancellable I/O executor. Supports standard `post_attention_layernorm` models (Qwen3 MoE, DeepSeek) and 4-stream Hyper-Connection models (`Qwen4ExpGatedResidual` / Qwen3.8).
- **Graph-ordered compact packs (`moepath/graph_pack.py`, manifest v4)** that reorder experts along a Maximum-Weight Hamiltonian Path (greedy + 2-opt) for exact-adjacent (`gap=0`) `preadv` coalescing. Older v1, v2, and v3 packs still open.

Every layout and prefetch path preserves bit-exact greedy logits and token IDs.

## How it works

### 1. Lookahead prefetching with Shadow Slots

During plain decode, Layer `L`'s router sync identifies missing experts and blocks on `ensure()`. Right before `ensure()` starts, `moepath` launches Layer `L+1`'s lookahead prediction asynchronously on the idle GPU. It uses Layer `L`'s captured post-attention residual or Hyper-Connection state with Layer `L+1`'s own norm and router, needing zero training.

Once Layer `L`'s demand reads finish, `moepath` submits up to `K` high-confidence non-resident experts to a separate 6-thread cancellable I/O pool. It enforces a scale-invariant `z`-margin (`>= z_threshold`) plus a flat-logit guard. Background `os.preadv` calls write straight into disjoint **Shadow Slots** inside `pool.pool` (Layers 1..N-1 only; Layer 0 allocates no shadow slots).

- **On a hit:** An O(1) slot-index swap promotes the shadow slot into the live pool using the normal `routed`-protected eviction policy (zero bytes copied).
- **On a misprediction:** `cancel_ev` aborts remaining spans immediately and leaves the live LRU/rank pool untouched.
- **WiSP protection:** A circuit breaker tracks per-layer precision and raises `z_threshold` if precision drops below 75%. It also backs off exponentially (`32 -> 64 -> 128 -> 256` tokens). Hard kill-switches disable prefetching for `all_held`, tight budgets (`n_slots < 2k`), prefill (`T > 1`), looped stacks, and pipelined draft decoding.

### 2. Why pre-gating beats graph transition tables for prefetching

Before building `moepath`, we tested continuous pre-gating against online directed transition graphs `G(L -> L+1)` on unseen prompts (matching [WiSP](https://arxiv.org/abs/2606.21868)):

| Predictor (unseen prompt) | Qwen3-30B (128 exp) Top-8 | Qwen3-30B Miss P@1 | Qwen3.8 (512 exp) Top-8 | Qwen3.8 Miss P@1 |
| --- | ---: | ---: | ---: | ---: |
| Pre-attention / Hyper-Connection pre-gating | 89.7% | 97.1% | 83.2% | 84.9% (96.9% at m>=0.5) |
| Zero-sync post-attn Hyper-Connection (`L -> L+1`) | — | — | 80.0% | 81.5% (92.2% at z>=0.5) |
| Online directed transition graph `G(L -> L+1)` | 55.7% | 51.3% | 46.5% | 18.2% |

Graph transition tables lose for single-stream prefetching because hub experts already stay in RAM. Co-activation graphs help **within-layer disk ordering** instead. Placing co-activated experts adjacent in `experts.bin` cut exact-adjacent `gap=0` read spans by 20.8% on Qwen3-30B and 7.5% on Qwen3.8. On 300 KiB Qwen compact records over Thunderbolt 5, `gap=0` coalescing is mostly a syscall win (~0.1% wall-time ceiling). It matters most on sub-128 KiB compact records such as MXFP4/NVFP4 without biases. The reader never bridges `gap >= 1` on packed files because reading a skipped expert wastes bandwidth.

## Cold-cache results and honest caveats

All benchmarks ran on a 36 GiB M4 Max Mac Studio with an 80 Gb/s Thunderbolt 5 SSD (OWC Envoy Ultra). Every run evicted all shards and packs via `msync(MS_INVALIDATE)` (`0.00 GB` verified via `mincore`) in counterbalanced A/B/B/A blocks. Both baseline and `moepath` used `--draft-head none` and v3 compact packs:

| Model & workload | Pairs | Baseline decode | `moepath` decode | Synchronous fetch wait (`fetch_s`) | Prefetch precision | Physical disk Δ (`rusage`) | Exact tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3-30B-A3B (16 GiB, 2 GiB pool, 96 tok, `z=0.0`) | 4 | 10.22 tok/s | 11.03 tok/s (+7.9% med; `p=0.052`) | 6.57 → 5.22 s (-20.5%, `p=0.0006`, 4/4) | 95% | +0.71 GB (+2.3%) | 8/8 |
| Qwen3.8-Flash-Next (99 GiB, 8 GiB pool, 64 tok, `z=0.25`) | 4 | 7.37 tok/s | 7.50 tok/s (+1.9% med; `p=0.59`, noise) | 4.77 → 3.99 s (-16.4%, `p=0.015`, 4/4) | 91–92% | +0.21 GB (+1.0%) | 8/8 |
| Qwen3.8 OOD stress (JSON/base64/JP/KR/SQL, `z=0.25`) | 2 | 6.54 tok/s | 6.85 tok/s (`p=0.88`, safety check) | 5.31 → 4.25 s (-19.9%, 2/2) | 88–89% | +0.46 GB (+2.0%) | 4/4 |

Important methodological notes:

- **What is statistically solid:** Bit-exact outputs (20/20 cold runs), high lookahead precision (88–95%), and synchronous fetch-wait reduction (`-20.5%` on Qwen3-30B, `-16.4%` on Qwen3.8, 4/4 wins each).
- **What is not yet statistically significant:** Qwen3.8 end-to-end `tok/s` (`+1.9%`, `p=0.59`, 2/4 wins) and the 2-pair OOD run (`p=0.88`). The pre-audit runs charged `pf.close()` pool compaction (~0.15 s on 30B, ~0.4–0.5 s on 3.8) inside `decode_seconds` under 15–17 GiB of swap. We fixed that timer bug and cancelled-byte accounting on `main`. Re-run `benchmarks/compare_moepath.py` on an idle host to measure the post-fix delta.
- **Memory footprint:** Shadow slots add `K_prefetch` rows per target layer (`+255 MB` on Qwen3-30B, `+269 MB` on Qwen3.8).
- **Manifest v4 graph packs:** Tested end to end in the unit suite (`tests/test_graph_pack_qa.py`); the three cold-cache receipts above used v3 compact packs.

## Quick start

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

Build a compact pack (optionally passing `--graph-trace trace.json` for a v4 co-activation graph-ordered pack):

```sh
moepath pack /path/to/model --layout compact --output /path/to/pack
```

Generate with lookahead prefetching:

```sh
STREAMLX_EXPERT_PACK=/path/to/pack moepath generate /path/to/model \
  --budget-gib 8 --draft-head none --prefetch 2 --prefetch-z 0.25 \
  --prompt "Compare B-trees and LSM-trees."
```

Run the cold-cache A/B/B/A benchmark harness on macOS:

```sh
python benchmarks/compare_moepath.py /path/to/model --pack /path/to/pack \
  --budget-gib 8 --tokens 64 --prefetch 2 --prefetch-z 0.25 --blocks 2 --evict-file-cache \
  --out bench-runs/my-run
```

## QA test suite

```sh
python -m unittest discover -s tests -v
```

The 57-test suite covers bit-exactness under oracle and adversarial 0%-precision predictors, injected `os.preadv` faults/delays, and deterministic executor isolation with mid-span cancellation. It also tests tight-budget/`all_held`/looped kill-switches, flat-logit and OOD circuit breaking, shadow-slot compaction followed by decode, hook restoration on `close()`, and v1–v4 manifests.

## Credits

Built on Ian Hubbard's [Streamlx](https://github.com/srcterm/streamlx) (MIT license). Related research: [Pre-Attention Prediction](https://arxiv.org/html/2511.10676), [SpecPrefetch](https://arxiv.org/abs/2607.24787), [MoE-CORE](https://arxiv.org/abs/2610.01950), and [WiSP](https://arxiv.org/abs/2606.21868).
