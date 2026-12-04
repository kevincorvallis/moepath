"""Run a partially packed Qwen3 MoE checkpoint through the real MLX reader."""
import errno
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache

import toy
from streamlx.expert_pack import build_pack
from streamlx.reader import ExpertReader
from streamlx.stindex import SafetensorsIndex


class PackedModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ck = toy.Checkpoint(seed=17)
        cls.addClassCleanup(cls.ck.close)
        scratch = tempfile.TemporaryDirectory()
        cls.addClassCleanup(scratch.cleanup)
        cls.directory = Path(scratch.name).resolve() / "expert-pack"
        build_pack(SafetensorsIndex(cls.ck.dir), cls.directory, layers=[0, 2])

    def load(self, packed):
        setting = str(self.directory) if packed else ""
        with mock.patch.dict(os.environ, {"STREAMLX_EXPERT_PACK": setting}):
            model, pools = self.ck.streaming(8)
        self.addCleanup(pools[0].reader.close)
        return model, pools

    def test_sparse_misses_read_one_span_per_expert(self):
        _, original = self.load(False)
        _, packed = self.load(True)
        ids = [2, 13, 26]
        for pools in (original, packed):
            pools[0].ensure(ids)
            self.assertEqual(toy.wrong_slots(self.ck.ref, pools), [])
        self.assertEqual(packed[0].reader.reads, len(ids))
        self.assertLess(packed[0].reader.reads, original[0].reader.reads)
        self.assertEqual(packed[0].reader.bytes_read, original[0].reader.bytes_read)

        # The checkpoint has four layers. Only layers 0 and 2 have a pack.
        packed[1].ensure(ids)
        self.assertEqual(toy.wrong_slots(self.ck.ref, packed), [])
        self.assertEqual({r[0] for r in packed[1].slot_requests(ids)}, {self.ck.file})

    def test_first_open_rejects_changed_payload_and_closes_fd(self):
        with tempfile.TemporaryDirectory() as tmp:
            index = SafetensorsIndex(self.ck.dir)
            directory = Path(tmp) / "pack"
            pack = build_pack(index, directory, layers=[0])
            with mock.patch.dict(os.environ, {"STREAMLX_EXPERT_PACK": str(directory)}):
                reader = ExpertReader(index)
            self.addCleanup(reader.close)
            opened = []

            def track_open(path):
                fd = os.open(path, os.O_RDONLY)
                opened.append(fd)
                return fd

            with mock.patch("streamlx.reader.open_nocache", side_effect=track_open):
                with mock.patch("os.fstat", side_effect=OSError("unavailable stat")):
                    with self.assertRaisesRegex(OSError, "unavailable stat"):
                        reader._fd(pack.path)
                self.assertNotIn(pack.path, reader._fds)
                with self.assertRaises(OSError) as closed:
                    os.fstat(opened[-1])
                self.assertEqual(closed.exception.errno, errno.EBADF)

                replacement = directory / "replacement"
                replacement.write_bytes(Path(pack.path).read_bytes())
                replacement.replace(pack.path)
                with self.assertRaisesRegex(ValueError, "payload changed"):
                    reader._fd(pack.path)
                self.assertNotIn(pack.path, reader._fds)
                with self.assertRaises(OSError) as closed:
                    os.fstat(opened[-1])
                self.assertEqual(closed.exception.errno, errno.EBADF)

    def test_pipeline_overflow_rows_match_the_shards(self):
        _, original = self.load(False)
        _, packed = self.load(True)
        ids = [3, 18]
        a = original[0].reader.read_experts_arrays(original[0].triples_loc, ids)
        b = packed[0].reader.read_experts_arrays(packed[0].triples_loc, ids)
        self.assertEqual(a.keys(), b.keys())
        for key in a:
            self.assertTrue(mx.array_equal(a[key], b[key]), key)
        self.assertTrue(packed[0].reader._fds)
        self.assertTrue(all(Path(p).is_relative_to(self.directory)
                            for p in packed[0].reader._fds))

    def test_qwen_size_expert_uses_one_packed_read(self):
        # One real Qwen-sized expert: 819,200 weight bytes and two 51,200-byte
        # scale/bias rows in each of its three projections.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = {}
            for i, proj in enumerate(("gate_proj", "up_proj", "down_proj")):
                prefix = f"model.layers.0.mlp.switch_mlp.{proj}."
                weights[prefix + "weight"] = mx.full((1, 2560, 80), i, mx.uint32)
                weights[prefix + "scales"] = mx.full((1, 2560, 10), i + 3, mx.float16)
                weights[prefix + "biases"] = mx.full((1, 2560, 10), i + 6, mx.float16)
            mx.save_safetensors(str(root / "model.safetensors"), weights)
            index = SafetensorsIndex(root)
            build_pack(index, root / "pack")
            buffers = []
            reads = []
            for setting in ("", str(root / "pack")):
                with mock.patch.dict(os.environ, {"STREAMLX_EXPERT_PACK": setting}):
                    reader = ExpertReader(index)
                try:
                    result, requests = [], []
                    for parts in index.switch_triples(0).values():
                        for loc in parts.values():
                            path, start, size = reader.expert_row(loc, 0)
                            dest = bytearray(size)
                            requests.append((path, start, size, dest))
                            result.append(dest)
                    reader.read_into(requests)
                    self.assertEqual(reader.bytes_read, 2_764_800)
                    reads.append(reader.reads)
                    buffers.append(result)
                finally:
                    reader.close()
            self.assertGreaterEqual(reads[0], 2)
            self.assertEqual(reads[1], 1)
            self.assertEqual(buffers[0], buffers[1])

    def test_stock_logits_match_through_prefill_and_decode(self):
        model, pools = self.load(True)
        a, b = make_prompt_cache(self.ck.ref), make_prompt_cache(model)
        tokens = mx.array([toy.prompt(12)])
        # Prefill reads slabs from the original shards, even for packed layers.
        with mock.patch.object(pools[0].reader, "expert_row",
                               side_effect=AssertionError("packed prefill")):
            stock = self.ck.ref(tokens, cache=a)
            streamed = model(tokens, cache=b)
            mx.eval(stock, streamed)
        self.assertTrue(mx.array_equal(stock[0, -1], streamed[0, -1]))
        for _ in range(16):
            token = mx.argmax(stock[0, -1]).reshape(1, 1)
            stock = self.ck.ref(token, cache=a)
            streamed = model(token, cache=b)
            mx.eval(stock, streamed)
            self.assertTrue(mx.array_equal(stock[0, -1], streamed[0, -1]))
        self.assertEqual(toy.wrong_slots(self.ck.ref, pools), [])
        self.assertTrue(any(Path(p).is_relative_to(self.directory)
                            for p in pools[0].reader._fds))


if __name__ == "__main__":
    unittest.main()
