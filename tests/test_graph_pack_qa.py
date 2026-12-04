"""Aggressive QA suite for moepath.graph_pack (v1-v4 manifests, 2-opt graph order, gap=0 coalescing)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import struct
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

import mlx.core as mx
import numpy as np

import toy
from moepath import cli, graph_pack
from moepath.graph_pack import (
    ExpertPack,
    adjacent_weight,
    build_coactivation_matrix,
    build_pack,
    load_graph_orders,
    optimize_expert_order,
    pack_size,
)
from streamlx.reader import ExpertReader
from streamlx.stindex import DTYPE_SIZE, SafetensorsIndex


def write_shard(path, shapes, dtypes=None):
    header = {}
    payload = bytearray()
    for name, shape in shapes.items():
        dtype = (dtypes or {}).get(name, "U8")
        size = DTYPE_SIZE[dtype]
        for d in shape:
            size *= d
        header[name] = {"dtype": dtype, "shape": shape,
                        "data_offsets": [len(payload), len(payload) + size]}
        payload.extend(hashlib.shake_128(name.encode()).digest(size))
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)


def read_row(location):
    path, offset, size = location
    with open(path, "rb") as source:
        source.seek(offset)
        return source.read(size)


def flip_byte(path, offset):
    before = os.stat(path)
    with open(path, "r+b") as target:
        target.seek(offset, os.SEEK_END if offset < 0 else os.SEEK_SET)
        byte = target.read(1)
        target.seek(-1, os.SEEK_CUR)
        target.write(bytes([byte[0] ^ 1]))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


class GraphOrderAlgorithmQA(unittest.TestCase):
    def test_2opt_improves_adjacent_coactivation_and_returns_valid_permutation(self):
        # Construct 4 disjoint cliques of 4 experts with far-apart IDs.
        cliques = [[0, 7, 11, 15], [1, 5, 9, 13], [2, 6, 10, 14], [3, 4, 8, 12]]
        seqs = cliques * 25
        co = build_coactivation_matrix(seqs, 16)
        order = optimize_expert_order(co)
        self.assertEqual(sorted(order), list(range(16)))
        base_w = adjacent_weight(co, list(range(16)))
        opt_w = adjacent_weight(co, order)
        self.assertGreater(opt_w, base_w * 3.0)
        # Determinism check
        self.assertEqual(order, optimize_expert_order(co))

    def test_edge_case_graphs_zero_single_and_disconnected(self):
        for n in (1, 2, 8):
            order = optimize_expert_order(np.zeros((n, n), dtype=np.float32))
            self.assertEqual(sorted(order), list(range(n)))
        co = np.zeros((10, 10), dtype=np.float32)
        co[2, 9] = co[9, 2] = 50.0
        order = optimize_expert_order(co)
        self.assertEqual(sorted(order), list(range(10)))
        self.assertEqual(abs(order.index(2) - order.index(9)), 1)

        # Negative and NaN co-activation weights must be rejected cleanly
        bad_neg = np.zeros((4, 4), dtype=np.float32)
        bad_neg[0, 1] = -2.0
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            optimize_expert_order(bad_neg)
        bad_nan = np.zeros((4, 4), dtype=np.float32)
        bad_nan[1, 2] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            optimize_expert_order(bad_nan)


class GraphPackV4FormatQA(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.model = self.root / "model"
        self.model.mkdir()
        for shard, proj in enumerate(("gate_proj", "up_proj", "down_proj")):
            shapes = {}
            for layer in (0, 2):
                for part in ("weight", "scales", "biases"):
                    name = f"model.layers.{layer}.mlp.switch_mlp.{proj}.{part}"
                    shapes[name] = [10, 3, 8 + shard]
            write_shard(self.model / f"model-{shard}.safetensors", shapes)
        self.index = SafetensorsIndex(self.model)
        self.dest = self.root / "packed"

    def test_v4_graph_ordered_compact_pack_roundtrip_copy_and_tamper_rejection(self):
        orders = {0: [9, 2, 7, 0, 5, 1, 8, 3, 6, 4], 2: [4, 6, 3, 8, 1, 5, 0, 7, 2, 9]}
        pack = build_pack(self.index, self.dest, layout="compact", orders=orders)
        meta = json.loads((self.dest / "manifest.json").read_text())
        self.assertEqual((meta["version"], meta["layout"]), (4, "compact"))
        self.assertEqual(meta["order"]["0"], orders[0])

        # Verify every expert's bytes match the source shards despite non-identity disk order!
        for layer in (0, 2):
            for parts in self.index.switch_triples(layer).values():
                self.assertIsNone(pack.row(parts["weight"], 0))
                for part in ("scales", "biases"):
                    loc = parts[part]
                    for e in range(10):
                        self.assertEqual(read_row(pack.row(loc, e)), read_row(loc.expert_range(e)))

        # Verify v4 survives chmod and copytree across directories (new inode)!
        Path(pack.path).chmod(0o600)
        Path(pack.path).chmod(0o640)
        model_copy, pack_copy = self.root / "mcopy", self.root / "pcopy"
        shutil.copytree(self.model, model_copy)
        shutil.copytree(self.dest, pack_copy)
        opened = ExpertPack.open(SafetensorsIndex(model_copy), pack_copy, verify=True)
        self.assertEqual(opened.orders[0], tuple(orders[0]))

        # Tampering with order in manifest MUST be rejected!
        bad_meta = dict(meta, order={**meta["order"], "0": list(reversed(orders[0]))})
        (pack_copy / "manifest.json").write_text(json.dumps(bad_meta))
        with self.assertRaises(ValueError):
            ExpertPack.open(SafetensorsIndex(model_copy), pack_copy)

        # Invalid permutation MUST fail before writing anything
        with self.assertRaisesRegex(ValueError, "permutation"):
            build_pack(self.index, self.root / "bad", layout="compact",
                       orders={0: [0, 0, 2, 3, 4, 5, 6, 7, 8, 9]})
        self.assertFalse((self.root / "bad").exists())

        # Flipping a byte with restored mtime MUST be rejected as content
        flip_byte(pack.path, 0)
        with self.assertRaisesRegex(ValueError, r"experts\.bin.*\(content\)"):
            ExpertPack.open(self.index, self.dest)

    def test_fingerprint_rejects_short_reads(self):
        shard = self.model / "model-0.safetensors"
        with patch("os.pread", return_value=b""):
            with self.assertRaisesRegex(OSError, "Short read"):
                graph_pack._fingerprint(shard)

    def test_cli_pack_with_graph_trace_json(self):
        trace_file = self.root / "trace.json"
        trace_file.write_text(json.dumps({
            "layers": {"0": [[0, 9, 2], [0, 9, 2], [5, 1]], "2": [[4, 7], [4, 7]]}
        }))
        orders = load_graph_orders(trace_file, self.index)
        tri = [orders[0].index(e) for e in (0, 9, 2)]
        self.assertEqual(max(tri) - min(tri), 2)
        args = ["moepath", "pack", str(self.model), "--layout", "compact",
                "--graph-trace", str(trace_file), "--output", str(self.dest)]
        with patch("sys.argv", args), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as res:
                cli.main()
        self.assertIsNone(res.exception.code)
        ExpertPack.open(self.index, self.dest, verify=True, expected_layout="compact")


class GraphPackRuntimeCoalescingQA(unittest.TestCase):
    def test_adjacent_graph_ordered_experts_coalesce_at_gap0_and_never_bridge_gap1(self):
        ck = toy.Checkpoint(seed=31)
        self.addCleanup(ck.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        pack_dir = Path(tmp.name) / "v4-compact"
        # Place far-apart experts 2 and 29 adjacent (pos 0, 1), and 14 at pos 3 (gap=1 from 29!).
        rest = [e for e in range(32) if e not in (2, 29, 17, 14)]
        order0 = [2, 29, 17, 14, *rest]
        build_pack(SafetensorsIndex(ck.dir), pack_dir, layers=[0], layout="compact", orders={0: order0})

        with patch.dict(os.environ, {"STREAMLX_EXPERT_PACK": str(pack_dir)}):
            _, pools = ck.streaming(16)
        self.addCleanup(pools[0].reader.close)

        # 1. Requesting exact-adjacent experts (2, 29) -> 6 weights (3 projs x 2) + 1 coalesced packed read = 7 reads!
        pools[0].ensure([2, 29])
        self.assertEqual(pools[0].reader.reads, 7)
        self.assertEqual(toy.wrong_slots(ck.ref, pools), [])

        # 2. Requesting gap=1 separated experts (17 is pos 2, wait: request pos 1 vs pos 3 -> 29 & 14) on fresh pool:
        pools[0].reader.close()
        with patch.dict(os.environ, {"STREAMLX_EXPERT_PACK": str(pack_dir)}):
            _, pools2 = ck.streaming(16)
        self.addCleanup(pools2[0].reader.close)
        pools2[0].ensure([29, 14])  # disk pos 1 and disk pos 3 -> gap=1 -> MUST NOT bridge!
        # 6 weights + 2 separate packed reads = 8 reads (proves gap>=1 never bridges!)
        self.assertEqual(pools2[0].reader.reads, 8)
        self.assertEqual(toy.wrong_slots(ck.ref, pools2), [])

        # 3. Consecutive logical IDs (4, 5) MUST still use compact pack (verifies pool.py:552 fix!)
        pools2[0].reader.reset_stats()
        pools2[0].ensure([4, 5])
        # Even though 4 and 5 are consecutive logical IDs, scales/biases come from pack!
        pack_reqs = [r for r in pools2[0].slot_requests([4, 5]) if r[0].endswith("experts.bin")]
        self.assertEqual(len(pack_reqs), 12)  # 6 scale/bias tensors x 2 experts


if __name__ == "__main__":
    unittest.main()
