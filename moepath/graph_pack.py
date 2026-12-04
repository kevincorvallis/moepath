"""Portable expert packs (v1-v4) with optional co-activation graph disk ordering.

A compact pack groups only each expert's quantization scales and biases into
one contiguous sidecar (`experts.bin`) while leaving the large weight rows in
the original safetensors shards for zero-copy single-piece `preadv` reads.

Manifest versions:
- v1 / v2: legacy device/inode/stat full and compact packs (read-only compat).
- v3: copy-safe fingerprint (size, mtime_ns, 16x64 KiB sampled SHA-256).
- v4: v3 plus optional per-layer expert `order` built from a within-layer
  co-activation graph (greedy Max-Weight Hamiltonian Path + 2-opt refinement)
  so frequently co-activated experts sit physically adjacent on disk (`gap=0`).
"""

from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import json
import operator
import os
import re
import shutil
import stat
import sys
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from streamlx.stindex import PARTS, SafetensorsIndex, TensorLoc


_PAYLOAD = "experts.bin"
_MANIFEST = "manifest.json"
_BLOCK = 4 * 1024 * 1024
_TILE = 32 * 1024 * 1024
_PARTS_BY_LAYOUT = {"full": PARTS, "compact": ("scales", "biases")}
_SAMPLE = 64 * 1024
_SAMPLES = 16
_STAT = ("device", "inode", "size", "modification time", "change time")
_FINGERPRINT = {"size": "size", "mtime_ns": "modification time", "sample_sha256": "content"}
_TRUNK = re.compile(
    r"^(?:language_model\.)?(?:model\.)?(?:language_model\.|llm\.)?layers\.(\d+)\."
    r"(?:mlp|ffn)\.(?:switch_mlp\.|experts\.(?:w13|w[123]|gate_up_proj|down_proj)[._])"
)


# -- co-activation graph ordering -------------------------------------------

def build_coactivation_matrix(routed_sequences, n_experts: int) -> np.ndarray:
    """Build a symmetric within-layer co-activation weight matrix from routed sets."""
    mat = np.zeros((n_experts, n_experts), dtype=np.float32)
    for routed in routed_sequences:
        ids = [int(e) for e in dict.fromkeys(routed) if 0 <= int(e) < n_experts]
        for i in range(len(ids)):
            u = ids[i]
            for j in range(i + 1, len(ids)):
                v = ids[j]
                mat[u, v] += 1.0
                mat[v, u] += 1.0
    return mat


def adjacent_weight(co_matrix: np.ndarray, order: list[int]) -> float:
    """Sum of co-activation edge weights between adjacent disk positions."""
    if len(order) < 2:
        return 0.0
    idx = np.asarray(order, dtype=np.intp)
    return float(co_matrix[idx[:-1], idx[1:]].sum())


def optimize_expert_order(co_matrix: np.ndarray, *, max_2opt_passes: int = 8) -> list[int]:
    """Order experts to maximize adjacent co-activation weight (Max-Weight Path + 2-opt).

    Deterministic given `co_matrix`. Always returns a permutation of `0..E-1`.
    """
    n = int(co_matrix.shape[0])
    if n <= 2:
        return list(range(n))
    w = np.asarray(co_matrix, dtype=np.float32)
    if w.shape != (n, n):
        raise ValueError(f"Expected square co-activation matrix, got {w.shape}")
    if not np.all(np.isfinite(w)) or float(w.min()) < 0.0:
        raise ValueError("Co-activation matrix must contain finite nonnegative weights")
    w = 0.5 * (w + w.T)
    np.fill_diagonal(w, 0.0)
    deg = w.sum(axis=1)
    if float(deg.max()) <= 0.0:
        return list(range(n))

    # 1. Greedy nearest-neighbor Hamiltonian path from highest-degree node.
    start = int(np.argmax(deg))
    order = [start]
    used = np.zeros(n, dtype=bool)
    used[start] = True
    for _ in range(n - 1):
        cur = order[-1]
        row = np.where(used, -np.inf, w[cur])
        nxt = int(np.argmax(row))
        if row[nxt] <= 0.0:
            nxt = int(np.argmax(np.where(used, -np.inf, deg)))
        order.append(nxt)
        used[nxt] = True

    # 2. Bounded 2-opt path reversal refinement: reverse order[i:j+1] whenever
    #    the new boundary edges strictly improve total adjacent weight.
    for _ in range(max_2opt_passes):
        improved = False
        for i in range(n - 1):
            a = order[i - 1] if i > 0 else -1
            b = order[i]
            for j in range(i + 1, n):
                c = order[j]
                d = order[j + 1] if j + 1 < n else -1
                old_w = (w[a, b] if a >= 0 else 0.0) + (w[c, d] if d >= 0 else 0.0)
                new_w = (w[a, c] if a >= 0 else 0.0) + (w[b, d] if d >= 0 else 0.0)
                if new_w > old_w + 1e-6:
                    order[i:j + 1] = reversed(order[i:j + 1])
                    b = order[i]
                    improved = True
        if not improved:
            break
    return order


def load_graph_orders(trace_path: Path | str, index: SafetensorsIndex) -> dict[int, list[int]]:
    """Build per-layer expert disk orderings from a saved JSON routing trace.

    Accepted JSON formats:
    - `{"orders": {"0": [...], ...}}`: explicit precomputed permutations.
    - `{"layers": {"0": [[e1, e2, ...], ...], ...}}`: routed expert sets per token.
    """
    raw = json.loads(Path(trace_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Graph trace must be a JSON object")
    if "orders" in raw:
        return {int(k): [int(e) for e in v] for k, v in raw["orders"].items()}
    if "layers" not in raw or not isinstance(raw["layers"], dict):
        raise ValueError("Graph trace must contain 'layers' or 'orders'")
    orders: dict[int, list[int]] = {}
    for layer_key, sequences in raw["layers"].items():
        layer_num = int(layer_key)
        triples = index.switch_triples(layer_num)
        n_experts = next(iter(triples.values()))["weight"].shape[0]
        co = build_coactivation_matrix(sequences, n_experts)
        orders[layer_num] = optimize_expert_order(co)
    return orders


# -- pack planning & manifest verification ----------------------------------

@dataclass(frozen=True)
class _Layer:
    number: int
    count: int
    start: int
    stride: int
    tensors: tuple[TensorLoc, ...]
    order: tuple[int, ...] | None = None


def _validate_order(order, count: int, layer_num: int) -> tuple[int, ...]:
    if not isinstance(order, (list, tuple)) or len(order) != count:
        raise ValueError(f"Layer {layer_num} order must have {count} distinct experts")
    if any(type(x) is not int for x in order) or set(order) != set(range(count)):
        raise ValueError(f"Layer {layer_num} order is not a valid permutation of 0..{count - 1}")
    return tuple(order)


def _plan(index, layers, layout, orders: dict[int, list[int]] | None = None):
    if not isinstance(layout, str) or layout not in _PARTS_BY_LAYOUT:
        raise ValueError(f"Unknown expert pack layout: {layout!r}")
    keys = _PARTS_BY_LAYOUT[layout]
    available = {int(m[1]) for name in index.tensors if (m := _TRUNK.match(name))}
    selected = available if layers is None else set(layers)
    if not selected or any(type(n) is not int or n not in available for n in selected):
        raise ValueError("Select at least one existing trunk expert layer. "
                         f"Available layers: {sorted(available)}")
    if orders is not None:
        extra = set(orders) - selected
        if extra:
            raise ValueError(f"Order specified for unselected layers: {sorted(extra)}")
    result = []
    offset = 0
    for number in sorted(selected):
        triples = index.switch_triples(number)
        locs = tuple(parts[key] for parts in triples.values() for key in keys
                     if key in parts and len(parts[key].shape) > 1 and not parts[key].derived)
        if not locs:
            if layout == "compact":
                continue
            raise ValueError(f"Layer {number} has no rows to pack")
        count = next(iter(triples.values()))["weight"].shape[0]
        if any(loc.shape[0] != count or any(type(d) is not int or d <= 0 for d in loc.shape)
               for loc in locs):
            raise ValueError(f"Inconsistent expert dimensions in layer {number}")
        layer_order = None
        if orders is not None and number in orders:
            layer_order = _validate_order(orders[number], count, number)
        stride = sum(loc.row_stride for loc in locs)
        result.append(_Layer(number, count, offset, stride, locs, layer_order))
        offset += count * stride
    if not result:
        raise ValueError("The selected layers have no scale or bias matrices for a compact pack")
    return result, offset


def pack_size(index, layers=None, *, layout="full"):
    """Exact payload size in bytes, excluding the manifest and filesystem overhead."""
    return _plan(index, layers, layout)[1]


def _identity(info):
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Expert data must reside in regular files")
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def _pread_exact(fd: int, size: int, offset: int, path) -> bytes:
    """Read exactly `size` bytes via os.pread, looping across partial reads."""
    chunks = []
    left = size
    pos = offset
    while left > 0:
        block = os.pread(fd, left, pos)
        if not block:
            raise OSError(f"Short read from {path} at {pos}")
        chunks.append(block)
        left -= len(block)
        pos += len(block)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _fingerprint(path):
    """Size, modification time, and a hash of sampled blocks."""
    with open(path, "rb", buffering=0) as source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Expert data must reside in regular files")
        size, digest = info.st_size, hashlib.sha256()
        offsets = (range(0, size, _SAMPLE) if size <= _SAMPLE * _SAMPLES else
                   [(size - _SAMPLE) * i // (_SAMPLES - 1) for i in range(_SAMPLES)])
        for offset in offsets:
            need = min(_SAMPLE, size - offset)
            digest.update(_pread_exact(source.fileno(), need, offset, path))
    return {"size": size, "mtime_ns": info.st_mtime_ns, "sample_sha256": digest.hexdigest()}


def _source_paths(index):
    return sorted({Path(loc.path) for loc in index.tensors.values()})


def _source_stats(index):
    return {p.name: _identity(p.stat()) for p in _source_paths(index)}


def _source_fingerprints(index):
    return {p.name: _fingerprint(p) for p in _source_paths(index)}


def _layout_digest(plan, sizes):
    records = []
    for layer in plan:
        for loc in layer.tensors:
            name = Path(loc.path).name
            end = loc.abs_start + layer.count * loc.row_stride
            if loc.abs_start < 0 or end > sizes[name]:
                raise ValueError(f"Expert rows extend outside the shard: {loc.name}")
            records.append((layer.number, loc.name, name, loc.abs_start, loc.dtype, loc.shape))
        if layer.order is not None:
            records.append(("order", layer.number, list(layer.order)))
    encoded = json.dumps(records, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _manifest(plan, size, layout, layout_digest, sources, version):
    if version == 4:
        fields = {
            "version": 4,
            "layout": layout,
            "order": {str(layer.number): list(layer.order)
                      for layer in plan if layer.order is not None},
        }
    elif version == 3:
        fields = {"version": 3, "layout": layout}
    elif layout == "full":
        fields = {"version": 1}
    else:
        fields = {"version": 2, "layout": layout}
    return {
        **fields,
        "layers": [layer.number for layer in plan],
        "payload_bytes": size,
        "layout_sha256": layout_digest,
        "sources": sources,
    }


def _changed_fields(stored, current):
    if isinstance(current, dict):
        if not isinstance(stored, dict) or set(stored) != set(current):
            return ["manifest entry"]
        return [label for key, label in _FINGERPRINT.items() if stored[key] != current[key]]
    if not isinstance(stored, list) or len(stored) != len(current):
        return ["manifest entry"]
    return [label for label, a, b in zip(_STAT, stored, current) if a != b]


def _difference(manifest, expected):
    prefix = "Expert pack does not match the checkpoint"
    for key in ("version", "layout", "layers", "order", "payload_bytes", "layout_sha256"):
        if manifest.get(key) != expected.get(key):
            return f"{prefix}: its {key.replace('_', ' ')} differs"
    stored, current = manifest.get("sources"), expected["sources"]
    if not isinstance(stored, dict) or set(stored) != set(current):
        return f"{prefix}: its list of shard files differs"
    key = "payload" if "payload" in expected else "payload_stat"
    files = [(name, stored[name], current[name]) for name in current]
    for name, old, new in [*files, (_PAYLOAD, manifest.get(key), expected[key])]:
        fields = _changed_fields(old, new)
        if fields:
            advice = "Rebuild the pack."
            if key == "payload_stat" and set(fields) <= {"device", "inode", "change time"}:
                advice += (" A new pack accepts metadata changes and copies that keep"
                           " modification times.")
            return (f"{prefix}: {name} changed since the pack was built "
                    f"({', '.join(fields)}). {advice}")
    return f"{prefix}, layout, or payload"


class ExpertPack:
    """Maps original indexed tensor rows to verified offsets in the packed payload."""

    def __init__(self, path, layout, payload_stat):
        self.path = str(path)
        self._payload_stat = payload_stat
        self._rows = {}
        self.orders: dict[int, tuple[int, ...]] = {}
        for layer in layout:
            inv = None
            if layer.order is not None:
                self.orders[layer.number] = layer.order
                inv = [0] * layer.count
                for pos, expert in enumerate(layer.order):
                    inv[expert] = pos
                inv = tuple(inv)
            start = layer.start
            for loc in layer.tensors:
                self._rows[loc] = (start, layer.stride, loc.row_stride, inv)
                start += loc.row_stride

    def check_fd(self, fd):
        if _identity(os.fstat(fd)) != self._payload_stat:
            raise ValueError("Expert pack payload changed before its first read")

    def covers(self, loc: TensorLoc) -> bool:
        return loc in self._rows

    def row(self, loc, expert):
        entry = self._rows.get(loc)
        if entry is None:
            return None
        expert = operator.index(expert)
        if not 0 <= expert < loc.shape[0]:
            raise IndexError(f"expert {expert} out of range {loc.shape[0]}")
        start, stride, length, inv = entry
        disk_pos = expert if inv is None else inv[expert]
        return self.path, start + disk_pos * stride, length

    @classmethod
    def open(cls, index, directory, *, verify=False, expected_layout=None):
        directory = Path(directory).resolve()
        with (directory / _MANIFEST).open("rb") as source:
            data = source.read(4 * 1024 * 1024 + 1)
        if len(data) > 4 * 1024 * 1024:
            raise ValueError("Expert pack manifest is too large")
        manifest = json.loads(data)
        if not isinstance(manifest, dict) or not isinstance(manifest.get("layers"), list):
            raise ValueError("Invalid expert pack manifest")
        version = manifest.get("version")
        if type(version) is not int or version not in (1, 2, 3, 4):
            raise ValueError("Unsupported expert pack version")
        layers = manifest["layers"]
        if not all(type(n) is int for n in layers):
            raise ValueError("Invalid layer number in expert pack")
        layout = manifest.get("layout", "full")
        if expected_layout is not None and layout != expected_layout:
            raise ValueError(f"Expected a {expected_layout} pack, found {layout!r}")
        orders = None
        if version == 4:
            raw_order = manifest.get("order")
            if not isinstance(raw_order, dict):
                raise ValueError("Version 4 expert pack requires an 'order' map")
            try:
                orders = {int(k): v for k, v in raw_order.items()}
            except ValueError:
                raise ValueError("Invalid layer key in expert pack order") from None
        plan, size = _plan(index, layers, layout, orders=orders)
        path = directory / _PAYLOAD
        payload_stat = _identity(path.lstat())
        digest = manifest.get("payload_sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid expert pack checksum")
        if version in (3, 4):
            sources, payload = _source_fingerprints(index), {"payload": _fingerprint(path)}
            sizes = {name: source["size"] for name, source in sources.items()}
        else:
            sources, payload = _source_stats(index), {"payload_stat": payload_stat}
            sizes = {name: source[2] for name, source in sources.items()}
        expected = {**_manifest(plan, size, layout, _layout_digest(plan, sizes), sources, version),
                    **payload, "payload_sha256": digest}
        if manifest != expected:
            raise ValueError(_difference(manifest, expected))
        if payload_stat[2] != size:
            raise ValueError(f"Expert pack payload holds {payload_stat[2]} bytes. "
                             f"This checkpoint and layout need {size}.")
        if verify:
            actual = hashlib.sha256()
            with path.open("rb") as payload_file:
                while block := payload_file.read(_BLOCK):
                    actual.update(block)
            if actual.hexdigest() != digest or _identity(path.lstat()) != payload_stat:
                raise ValueError("Expert pack checksum verification failed")
        return cls(path, plan, payload_stat)


def _write_layer(layer, output, digest, sources):
    with ExitStack() as stack:
        descriptors = {}
        for loc in layer.tensors:
            if loc.path not in descriptors:
                source = stack.enter_context(open(loc.path, "rb", buffering=0))
                if _identity(os.fstat(source.fileno())) != sources[Path(loc.path).name]:
                    raise ValueError(f"Shard changed while building: {loc.path}")
                descriptors[loc.path] = source.fileno()
        if layer.order is not None:
            # Ordered write: read each expert in graph order (fast for compact
            # packs; for large layers, tile-load whole layer tensors when <= 256 MiB).
            layer_bytes = layer.count * layer.stride
            if layer_bytes <= 256 * 1024 * 1024:
                loaded = []
                for loc in layer.tensors:
                    path, off, width = loc.expert_range(0)
                    total = layer.count * width
                    raw = _pread_exact(descriptors[path], total, off, path)
                    loaded.append((memoryview(raw), width))
                for expert in layer.order:
                    for mv, width in loaded:
                        row = mv[expert * width:(expert + 1) * width]
                        output.write(row)
                        digest.update(row)
            else:
                for expert in layer.order:
                    for loc in layer.tensors:
                        path, off, left = loc.expert_range(expert)
                        while left:
                            block = os.pread(descriptors[path], min(left, _BLOCK), off)
                            if not block:
                                raise OSError(f"Short read from {path} at {off}")
                            output.write(block)
                            digest.update(block)
                            left -= len(block)
                            off += len(block)
            return

        group = max(1, _TILE // layer.stride)
        for first in range(0, layer.count, group):
            count = min(group, layer.count - first)
            if layer.stride > _TILE:
                for loc in layer.tensors:
                    path, off, left = loc.expert_range(first)
                    while left:
                        block = os.pread(descriptors[path], min(left, _BLOCK), off)
                        if not block:
                            raise OSError(f"Short read from {path} at {off}")
                        output.write(block)
                        digest.update(block)
                        left -= len(block)
                        off += len(block)
                continue
            chunks = []
            for loc in layer.tensors:
                path, off, n = loc.expert_range(first)
                data = os.pread(descriptors[path], count * n, off)
                if len(data) != count * n:
                    raise OSError(f"Short read from {path} at {off}")
                chunks.append((memoryview(data), n))
            for expert in range(count):
                for chunk, width in chunks:
                    row = chunk[expert * width:(expert + 1) * width]
                    output.write(row)
                    digest.update(row)


def _publish(stage, destination):
    libc = ctypes.CDLL(None, use_errno=True)
    args = [os.fsencode(stage), os.fsencode(destination)]
    if sys.platform == "darwin":
        libc.renamex_np.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        libc.renamex_np.restype = ctypes.c_int
        result = libc.renamex_np(*args, 0x4)  # RENAME_EXCL
    elif sys.platform.startswith("linux"):
        libc.renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        libc.renameat2.restype = ctypes.c_int
        result = libc.renameat2(-100, args[0], -100, args[1], 1)  # RENAME_NOREPLACE
    else:
        raise OSError("Atomic pack publication requires macOS or Linux")
    if result:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), str(destination))


def build_pack(index, directory, layers=None, *, layout="full", orders=None, progress=None):
    """Build and publish a complete v3 (or v4 graph-ordered) pack in a new directory."""
    destination = Path(directory).absolute()
    if os.path.lexists(destination):
        raise FileExistsError(errno.EEXIST, "Choose a new pack directory", str(destination))
    plan, size = _plan(index, layers, layout, orders=orders)
    version = 4 if orders is not None else 3
    stats = _source_stats(index)
    layout_digest = _layout_digest(plan, {name: source[2] for name, source in stats.items()})
    destination.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(destination.parent).free < size:
        raise OSError(errno.ENOSPC, f"The payload needs {size} bytes", str(destination))
    stage = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
    try:
        payload = stage / _PAYLOAD
        digest = hashlib.sha256()
        with payload.open("xb") as output:
            for layer in plan:
                _write_layer(layer, output, digest, stats)
                if progress:
                    progress(layer.number, output.tell(), size)
            output.flush()
            os.fsync(output.fileno())
        sources = _source_fingerprints(index)
        if _source_stats(index) != stats:
            raise ValueError("A checkpoint shard changed while building the pack")
        manifest = {**_manifest(plan, size, layout, layout_digest, sources, version),
                    "payload": _fingerprint(payload), "payload_sha256": digest.hexdigest()}
        if manifest["payload"]["size"] != size:
            raise OSError("Incomplete expert pack payload")
        with (stage / _MANIFEST).open("x") as output:
            json.dump(manifest, output, indent=2, sort_keys=True)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        _publish(stage, destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return ExpertPack.open(index, destination)


def _parse_layers(value):
    try:
        nums = [int(x) for x in value.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError("Use comma-separated layer numbers") from None
    if any(x < 0 for x in nums) or len(set(nums)) != len(nums):
        raise argparse.ArgumentTypeError("Use distinct, nonnegative layer numbers")
    return nums


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local checkpoint directory")
    parser.add_argument("--output", required=True, help="Expert pack directory")
    parser.add_argument("--layers", type=_parse_layers, help="Select trunk layers, e.g. 0,2")
    parser.add_argument("--layout", choices=tuple(_PARTS_BY_LAYOUT),
                        help="full packs include weights (default); compact packs only scales and biases")
    parser.add_argument("--graph-trace", type=Path,
                        help="JSON routing trace or precomputed orders for v4 co-activation graph ordering")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true", help="Print payload bytes without writing")
    action.add_argument("--verify", action="store_true", help="Check the checkpoint and hash the entire payload")
    args = parser.parse_args()
    if args.verify and (args.layers is not None or args.graph_trace is not None):
        parser.error("--verify checks all layers and any order recorded in the pack")
    try:
        index = SafetensorsIndex(args.model)
        if args.verify:
            ExpertPack.open(index, args.output, verify=True, expected_layout=args.layout)
            print("Verified the checkpoint, layout, and payload SHA-256.")
        elif args.dry_run:
            size = pack_size(index, args.layers, layout=args.layout or "full")
            print(f"Expert payload: {size} bytes (plus a small manifest).")
        else:
            orders = load_graph_orders(args.graph_trace, index) if args.graph_trace else None
            if orders is not None and args.layers is not None:
                orders = {k: v for k, v in orders.items() if k in set(args.layers)}
            def progress(layer, done, total):
                print(f"Packed layer {layer}: {done}/{total} bytes", file=sys.stderr, flush=True)
            pack = build_pack(index, args.output, args.layers,
                              layout=args.layout or "full", orders=orders, progress=progress)
            print(f"Created {pack.path}")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"moepath pack: {error}\n")
