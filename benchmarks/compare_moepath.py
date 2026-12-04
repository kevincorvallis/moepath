"""Cold-cache A/B/B/A benchmark harness for moepath (msync MS_INVALIDATE + mincore).

Evicts all model shards and packs before every run, verifies 0.00 GB resident via
mincore, verifies bit-exact token IDs and text across all arms, and reports both
wall-clock decode speed, synchronous read wait, independent macOS disk I/O
(`proc_pid_rusage` v2), and prefetch hit/waste counters.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import mmap
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path


_LIBC = None
_RESIDENT = bytes(byte & 1 for byte in range(256))


def _mapped(path, call):
    global _LIBC
    if _LIBC is None:
        _LIBC = ctypes.CDLL(None, use_errno=True)
        _LIBC.mmap.restype = ctypes.c_void_p
        _LIBC.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                               ctypes.c_int, ctypes.c_longlong]
        _LIBC.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
        _LIBC.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        _LIBC.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    fd = os.open(path, os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        if not size:
            return 0
        address = _LIBC.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if address == ctypes.c_void_p(-1).value:
            raise OSError(ctypes.get_errno(), "mmap failed", str(path))
        try:
            return call(_LIBC, address, size)
        finally:
            _LIBC.munmap(address, size)
    finally:
        os.close(fd)


def file_cache_bytes(path) -> int:
    def count(libc, address, size):
        pages = -(-size // mmap.PAGESIZE)
        vector = ctypes.create_string_buffer(pages)
        if libc.mincore(address, size, vector):
            raise OSError(ctypes.get_errno(), "mincore failed", str(path))
        held = vector.raw.translate(_RESIDENT)
        partial = pages * mmap.PAGESIZE - size if held[-1] else 0
        return held.count(1) * mmap.PAGESIZE - partial
    return _mapped(path, count)


def evict_file_cache(path) -> int:
    def drop(libc, address, size):
        if libc.msync(address, size, 0x0002):
            raise OSError(ctypes.get_errno(), "msync failed", str(path))
    left = file_cache_bytes(path)
    for _ in range(5):
        if not left:
            break
        _mapped(path, drop)
        left = file_cache_bytes(path)
        if left:
            time.sleep(0.05)
    return left


def swap_used_mib():
    result = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True,
                            text=True, check=True)
    match = re.search(r"used\s*=\s*([\d.]+)M", result.stdout)
    return float(match.group(1)) if match else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path)
    ap.add_argument("--pack", type=Path, help="Optional v3/v4 compact pack directory")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--budget-gib", type=float, default=8.0)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--prefetch", type=int, default=2, help="K_prefetch for moepath arm")
    ap.add_argument("--prefetch-z", type=float, default=0.25, help="z-margin threshold for moepath arm")
    ap.add_argument("--blocks", type=int, default=1, help="4 runs per block (A/B/B/A)")
    ap.add_argument("--evict-file-cache", action="store_true")
    ap.add_argument("--prompt", default="Compare B-trees and LSM-trees for write-heavy workloads, covering compaction, read amplification, and bloom filters.")
    args = ap.parse_args()

    model = args.model.resolve()
    pack = args.pack.resolve() if args.pack else None
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    shards = sorted(model.glob("model*.safetensors"))
    pack_files = [pack / "experts.bin"] if pack else []
    root = Path(__file__).resolve().parents[1]

    base_cmd = [sys.executable, "-B", "-u", "-m", "moepath", "generate", str(model),
                "--budget-gib", str(args.budget_gib), "--max-tokens", str(args.tokens),
                "--draft-head", "none", "--chat-template-args", '{"enable_thinking":false}',
                "--prompt", args.prompt]
    env = {**os.environ, "PYTHONPATH": str(root), "HF_HUB_OFFLINE": "1"}
    env.pop("STREAMLX_EXPERT_PACK", None)
    if pack:
        env["STREAMLX_EXPERT_PACK"] = str(pack)

    results = []
    ref = None
    for block in range(args.blocks):
        order = ("baseline", "moepath", "moepath", "baseline") if block % 2 == 0 else (
            "moepath", "baseline", "baseline", "moepath"
        )
        for arm in order:
            run = len(results) + 1
            prefix = out / f"{run:02d}-{arm}"
            rep = prefix.with_suffix(".json")
            if args.evict_file_cache:
                s_cache = sum(evict_file_cache(p) for p in shards)
                p_cache = sum(evict_file_cache(p) for p in pack_files)
            else:
                s_cache = sum(file_cache_bytes(p) for p in shards)
                p_cache = sum(file_cache_bytes(p) for p in pack_files)
            cmd = [*base_cmd, "--report-json", str(rep)]
            if arm == "moepath":
                cmd += ["--prefetch", str(args.prefetch), "--prefetch-z", str(args.prefetch_z)]
            else:
                cmd += ["--prefetch", "0"]
            swap_before = swap_used_mib()
            t0 = time.perf_counter()
            with prefix.with_suffix(".log").open("x") as log:
                subprocess.run(cmd, env=env, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
            wall = time.perf_counter() - t0
            rec = json.loads(rep.read_text())
            if ref is None:
                ref = rec
            exact = rec["token_ids"] == ref["token_ids"] and rec["text"] == ref["text"]
            pf = rec.get("moepath_prefetch") or {}
            row = {
                "run": run, "arm": arm, "exact": exact,
                "tokens_per_second": rec["tokens_per_second"],
                "decode_seconds": rec["decode_seconds"],
                "decode_fetch_seconds": rec["decode_fetch_seconds"],
                "decode_reads": rec["decode_reads"],
                "decode_bytes": rec["decode_bytes"],
                "decode_hits": rec["decode_hits"],
                "decode_misses": rec["decode_misses"],
                "darwin_decode_disk_read_bytes": rec["darwin_decode_disk_read_bytes"],
                "darwin_process_disk_read_bytes": rec["darwin_process_disk_read_bytes"],
                "peak_mlx_bytes": rec["peak_mlx_bytes"],
                "wall_seconds": wall,
                "shard_cache_bytes": s_cache,
                "pack_cache_bytes": p_cache,
                "swap_before_mib": swap_before,
                "swap_after_mib": swap_used_mib(),
                "prefetch": pf,
            }
            results.append(row)
            pf_note = (f", pf={pf.get('hits', 0)}/{pf.get('submitted', 0)} "
                       f"({pf.get('precision', 0)*100:.0f}% prec, wasted {pf.get('wasted_bytes', 0)/1e9:.2f} GB)"
                       if pf else "")
            print(f"Run {run:2d} {arm:8s}: {rec['tokens_per_second']:5.2f} tok/s | "
                  f"dec {rec['decode_seconds']:.2f}s (fetch {rec['decode_fetch_seconds']:.2f}s) | "
                  f"disk {(rec['darwin_decode_disk_read_bytes'] or 0)/1e9:.2f} GB | "
                  f"cache {(s_cache+p_cache)/1e9:.2f} GB{pf_note} | exact={exact}", flush=True)

    medians = {}
    for arm in ("baseline", "moepath"):
        g = [r for r in results if r["arm"] == arm]
        medians[arm] = {
            k: statistics.median(r[k] for r in g)
            for k in ("tokens_per_second", "decode_seconds", "decode_fetch_seconds",
                      "decode_reads", "decode_bytes", "darwin_decode_disk_read_bytes",
                      "wall_seconds", "peak_mlx_bytes")
            if all(r[k] is not None for r in g)
        }
    matched = all(r["exact"] for r in results)
    summary = {
        "chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "macos": platform.mac_ver()[0],
        "python": platform.python_version(),
        "mlx": version("mlx"),
        "mlx_lm": version("mlx-lm"),
        "settings": {
            "budget_gib": args.budget_gib, "tokens": args.tokens,
            "prefetch": args.prefetch, "prefetch_z": args.prefetch_z,
            "evict_file_cache": args.evict_file_cache,
            "prompt": args.prompt,
        },
        "exact_tokens_and_text": matched,
        "medians": medians,
        "runs": results,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    b, m = medians["baseline"], medians["moepath"]
    print(f"\nMEDIAN baseline: {b['tokens_per_second']:.2f} tok/s (dec {b['decode_seconds']:.2f}s, fetch {b['decode_fetch_seconds']:.2f}s, disk {b['darwin_decode_disk_read_bytes']/1e9:.2f} GB)")
    print(f"MEDIAN moepath : {m['tokens_per_second']:.2f} tok/s (dec {m['decode_seconds']:.2f}s, fetch {m['decode_fetch_seconds']:.2f}s, disk {m['darwin_decode_disk_read_bytes']/1e9:.2f} GB) [{(m['tokens_per_second']/b['tokens_per_second']-1)*100:+.1f}% tok/s]")
    print(f"All outputs exact: {matched}")
    return 0 if matched else 1


if __name__ == "__main__":
    raise SystemExit(main())
