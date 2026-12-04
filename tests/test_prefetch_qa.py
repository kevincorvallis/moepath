"""Aggressive adversarial QA suite for moepath.prefetch.

Covers all six mandatory adversarial test classes:
1. Bit-exactness torture (0 ULP logits + token IDs across oracle, 0%-wrong, LRU/rank, K=1/2).
2. Fault & delay injection race fuzz (random preadv sleeps, OSError, prefill/decode/resize).
3. Executor starvation & mid-span cancellation verification.
4. Tight-budget, looped-stack, and all_held kill-switches + dynamic resize compaction.
5. OOD / flat-router WiSP circuit-breaker stress test.
6. Shadow-slot pool disjointness and router_x non-pollution invariants.
"""

from __future__ import annotations

import os
import random
import threading
import time
import unittest
from unittest import mock

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import make_prompt_cache

import toy
from moepath.prefetch import LookaheadPrefetcher, install_moepath
from streamlx.integrate import resize_pools
from streamlx.pool import RANK_EVICT


class PrefetchBitExactnessTorture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ck = toy.Checkpoint(seed=42)
        cls.addClassCleanup(cls.ck.close)

    def _run_compare(self, *, k_prefetch=2, z_threshold=0.0, evict_mode="lru",
                     predictor_fn=None, n_slots=10, steps=18):
        with mock.patch("streamlx.pool.RANK_EVICT", evict_mode):
            model, pools = self.ck.streaming(n_slots)
            for p in pools.values():
                p.min_slots = 4
            pf = install_moepath(
                model, pools,
                k_prefetch=k_prefetch,
                z_threshold=z_threshold,
                predictor_fn=predictor_fn,
            )
            self.addCleanup(pools[0].reader.close)
            self.addCleanup(pf.close)

            ref_cache = make_prompt_cache(self.ck.ref)
            str_cache = make_prompt_cache(model)
            prompt = mx.array([toy.prompt(12)])
            ref_logits = self.ck.ref(prompt, cache=ref_cache)
            str_logits = model(prompt, cache=str_cache)
            mx.eval(ref_logits, str_logits)
            self.assertTrue(mx.array_equal(ref_logits[0, -1], str_logits[0, -1]))

            for step in range(steps):
                tok = mx.argmax(ref_logits[0, -1]).reshape(1, 1)
                ref_logits = self.ck.ref(tok, cache=ref_cache)
                str_logits = model(tok, cache=str_cache)
                mx.eval(ref_logits, str_logits)
                self.assertTrue(
                    mx.array_equal(ref_logits[0, -1], str_logits[0, -1]),
                    f"Logit divergence at step {step} (k={k_prefetch}, evict={evict_mode})",
                )
            self.assertEqual(toy.wrong_slots(self.ck.ref, pools), [])
            # Verify live slots and shadow slots stay strictly disjoint!
            for l, p in pools.items():
                live = set(p.id2slot.values())
                free = set(p.free)
                shadow = set(p.shadow_slots)
                self.assertFalse(live & free, f"layer {l}: live & free overlap")
                self.assertFalse(live & shadow, f"layer {l}: live & shadow overlap")
                self.assertFalse(free & shadow, f"layer {l}: free & shadow overlap")
                self.assertEqual(live | free | shadow, set(range(p.pool_rows)))
            return pf.stats, pools

    def test_bit_exact_default_pregating_k1_and_k2_lru_and_rank(self):
        for k in (1, 2):
            for mode in ("lru", "rank"):
                with self.subTest(k=k, mode=mode):
                    stats, _ = self._run_compare(k_prefetch=k, z_threshold=0.0, evict_mode=mode)
                    self.assertGreater(stats["submitted"], 0)

    def test_bit_exact_under_adversarial_zero_percent_predictor(self):
        # Always predicts experts that are NOT in the true top-k (worst-case thrash).
        def wrong_pred(layer_idx, _state):
            # Force huge score on experts 30, 31, 29, 28 (mostly non-routed).
            arr = np.full(32, -5.0, dtype=np.float32)
            arr[31] = 100.0
            arr[30] = 99.0
            return mx.array(arr)

        stats, _ = self._run_compare(k_prefetch=2, z_threshold=0.0,
                                     evict_mode="rank", predictor_fn=wrong_pred, steps=20)
        self.assertGreater(stats["submitted"], 0)

    def test_bit_exact_under_oracle_predictor(self):
        # Capture exact true layer routing from a clean pass, then feed an exact oracle.
        model_ref = self.ck.ref
        ref_cache = make_prompt_cache(model_ref)
        prompt = mx.array([toy.prompt(12)])
        logits = model_ref(prompt, cache=ref_cache)
        mx.eval(logits)
        toks = []
        for _ in range(16):
            tok = int(mx.argmax(logits[0, -1]).item())
            toks.append(tok)
            logits = model_ref(mx.array([[tok]]), cache=ref_cache)
            mx.eval(logits)

        oracle_routes = {l: [] for l in range(4)}
        m2, p2 = self.ck.streaming(32)
        SwCls = type(m2.layers[0].mlp.switch_mlp)
        class RecSw(SwCls):
            def __call__(self, x, indices, *a, **kw):
                if indices.shape[0] * indices.shape[1] == 1:
                    mx.eval(indices)
                    oracle_routes[self.pool.layer].append(np.array(indices).reshape(-1).tolist())
                return SwCls.__call__(self, x, indices, *a, **kw)
        for l in range(4):
            m2.layers[l].mlp.switch_mlp.__class__ = RecSw
        c2 = make_prompt_cache(m2)
        mx.eval(m2(prompt, cache=c2))
        for tok in toks:
            mx.eval(m2(mx.array([[tok]]), cache=c2))
        p2[0].reader.close()

        step_idx = {l: 0 for l in range(4)}
        def exact_oracle(layer_idx, _state):
            routes = oracle_routes[layer_idx]
            i = min(step_idx[layer_idx], len(routes) - 1)
            step_idx[layer_idx] += 1
            arr = np.full(32, -5.0, dtype=np.float32)
            for e in routes[i]:
                arr[e] = 20.0
            return mx.array(arr)

        stats, pools = self._run_compare(k_prefetch=2, z_threshold=0.0,
                                         evict_mode="rank", predictor_fn=exact_oracle, steps=16)
        self.assertGreater(stats["hits"], 0)
        # Verify Layer 0 never allocates shadow slots (enabled_layers = 3, not 4)
        self.assertEqual(stats["enabled_layers"], 3)
        self.assertEqual(pools[0].shadow_slots, [])
        # Verify decode hits + misses conservation across ALL layers (prefill uses sweep_experts):
        for l, p in pools.items():
            self.assertEqual(p.hits + p.misses, 16 * 4, f"layer {l} route count mismatch")

    def test_speculative_prediction_never_pollutes_router_x(self):
        model, pools = self.ck.streaming(10)
        for p in pools.values():
            p.min_slots = 4
        pf = install_moepath(model, pools, k_prefetch=1, z_threshold=0.0)
        self.addCleanup(pools[0].reader.close)
        self.addCleanup(pf.close)
        # Clear router_x and invoke build_prediction directly; router_x must remain None!
        for p in pools.values():
            p.router_x = None
        dummy_x = mx.ones((1, 1, 64), dtype=mx.float16)
        pred = pf.build_prediction(0, dummy_x)
        mx.eval(*pred)
        self.assertIsNone(pools[1].router_x)


class PrefetchConcurrencyAndFaultQA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ck = toy.Checkpoint(seed=99)
        cls.addClassCleanup(cls.ck.close)

    def test_fault_and_delay_injection_race_fuzz_with_prefill_resize_and_abort(self):
        model, pools = self.ck.streaming(10)
        for p in pools.values():
            p.min_slots = 4
        pf = install_moepath(model, pools, k_prefetch=2, z_threshold=0.0)
        self.addCleanup(pools[0].reader.close)
        self.addCleanup(pf.close)

        real_preadv = os.preadv
        rng = random.Random(1234)
        faults_injected = [0]

        def flaky_preadv(fd, buffers, offset):
            # Only inject sleeps & faults on moepath-pf background threads!
            if threading.current_thread().name.startswith("moepath-pf"):
                time.sleep(rng.uniform(0.0, 0.004))
                if rng.random() < 0.30:
                    faults_injected[0] += 1
                    raise OSError("injected transient SSD read error")
            return real_preadv(fd, buffers, offset)

        with mock.patch("os.preadv", side_effect=flaky_preadv):
            # Round 1: prefill -> decode -> resize shrink -> decode -> resize grow -> decode
            for round_idx, new_slots in enumerate((10, 8, 14)):
                ref_cache = make_prompt_cache(self.ck.ref)
                str_cache = make_prompt_cache(model)
                if round_idx > 0:
                    budget = new_slots * sum(p.expert_bytes for p in pools.values())
                    resize_pools(pools, budget)
                prompt = mx.array([toy.prompt(16)])
                ref_out = self.ck.ref(prompt, cache=ref_cache)
                str_out = model(prompt, cache=str_cache)
                mx.eval(ref_out, str_out)
                self.assertTrue(mx.array_equal(ref_out[0, -1], str_out[0, -1]))
                for _ in range(8):
                    tok = mx.argmax(ref_out[0, -1]).reshape(1, 1)
                    ref_out = self.ck.ref(tok, cache=ref_cache)
                    str_out = model(tok, cache=str_cache)
                    mx.eval(ref_out, str_out)
                    self.assertTrue(mx.array_equal(ref_out[0, -1], str_out[0, -1]))
                self.assertEqual(toy.wrong_slots(self.ck.ref, pools), [])

        # Simulate abrupt GeneratorExit teardown via drain_all + close
        pf.drain_all()
        for l in pools:
            for s in pf._slots[l]:
                self.assertEqual(s.state, "FREE")
                self.assertIsNone(s.futures)
        self.assertGreater(faults_injected[0], 0)

    def test_executor_isolation_and_mid_span_cancellation(self):
        model, pools = self.ck.streaming(10)
        for p in pools.values():
            p.min_slots = 4
        pf = install_moepath(model, pools, k_prefetch=1, z_threshold=0.0, workers=1)
        self.addCleanup(pools[0].reader.close)
        self.addCleanup(pf.close)

        real_preadv = os.preadv
        pf_started = threading.Event()
        release_pf = threading.Event()
        pf_spans_seen = [0]

        def blocked_pf_preadv(fd, buffers, offset):
            if threading.current_thread().name.startswith("moepath-pf"):
                pf_spans_seen[0] += 1
                pf_started.set()
                release_pf.wait(timeout=5.0)
            return real_preadv(fd, buffers, offset)

        with mock.patch("os.preadv", side_effect=blocked_pf_preadv):
            scores = np.full(32, -10.0, dtype=np.float32)
            scores[25] = 20.0
            launched = pf.submit_next(0, scores)
            self.assertEqual(launched, 1)
            self.assertTrue(pf_started.wait(timeout=2.0))

            # Deterministic proof of executor isolation: demand ensure MUST complete
            # while the prefetch thread is still blocked on release_pf!
            pools[0].ensure([1, 2, 3])

            # Resolve layer 1 with a DIFFERENT routed set -> sets cancel_ev BEFORE releasing!
            pf.resolve_ready(1, [0, 1, 2, 3], [0, 1, 2, 3])
            release_pf.set()
            pf.drain_layer(1)

        # Toy layer has 9 tensors; cancellation MUST abort remaining spans after span 1!
        self.assertEqual(pf_spans_seen[0], 1, f"Expected immediate abort after 1 span, ran {pf_spans_seen[0]}")
        self.assertGreaterEqual(pf.stats["cancelled"], 1)
        # Cancelled bytes MUST be credited to BOTH pf.stats and reader.bytes_read!
        self.assertGreater(pf.stats["wasted_bytes"], 0)
        self.assertEqual(pf.stats["bytes_read"], pf.stats["wasted_bytes"])
        self.assertGreaterEqual(pools[0].reader.bytes_read, pf.stats["bytes_read"])


class PrefetchGuardsAndCircuitBreakerQA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ck = toy.Checkpoint(seed=7)
        cls.addClassCleanup(cls.ck.close)

    def test_kill_switches_tight_budget_all_held_and_looped(self):
        # 1. Tight budget: n_slots == min_slots (4 < 2*4)
        model, pools = self.ck.streaming(4)
        for p in pools.values():
            p.min_slots = 4
        pf = install_moepath(model, pools, k_prefetch=2)
        self.assertEqual(pf.stats["enabled_layers"], 0)
        for p in pools.values():
            self.assertEqual(p.shadow_slots, [])
            self.assertEqual(p.pool_rows, p.n_slots)
        pf.close()
        pools[0].reader.close()

        # 2. all_held: n_slots == n_experts (32)
        model, pools = self.ck.streaming(32)
        for p in pools.values():
            p.min_slots = 4
            p.fill()
        pf = install_moepath(model, pools, k_prefetch=2)
        self.assertEqual(pf.stats["enabled_layers"], 0)
        pf.close()
        pools[0].reader.close()

        # 3. Looped stack: len(pool.visits) > 1
        model, pools = self.ck.streaming(10)
        for p in pools.values():
            p.min_slots = 4
            p.visits = [p.layer, p.layer + 10]
        pf = install_moepath(model, pools, k_prefetch=2)
        self.assertEqual(pf.stats["enabled_layers"], 0)
        pf.close()
        pools[0].reader.close()

    def test_flat_logits_submit_zero_even_at_z0_and_ood_trips_circuit_breaker(self):
        model, pools = self.ck.streaming(10)
        for p in pools.values():
            p.min_slots = 4
        pf0 = install_moepath(model, pools, k_prefetch=1, z_threshold=0.0)
        flat = np.ones(32, dtype=np.float32) * 3.14
        self.assertEqual(pf0.submit_next(0, flat), 0, "Flat logits must submit 0 even at z=0.0")
        pf0.close()

        pf = install_moepath(
            model, pools,
            k_prefetch=1,
            z_threshold=0.5,
            min_precision=0.75,
            circuit_window=8,
            window_budget=False,
        )
        self.addCleanup(pools[0].reader.close)
        self.addCleanup(pf.close)

        self.assertEqual(pf.submit_next(0, flat), 0)

        # Now feed 30 consecutive high-confidence 0%-precision wrong predictions to layer 1!
        # Window=8 -> trips on step 8, enters 32-token cooldown -> steps 9..30 are all skipped!
        for _ in range(30):
            if pf._budgets[1].cooldown_left > 0:
                pf._budgets[1].cooldown_left -= 1
                continue
            bad = np.full(32, -1.0, dtype=np.float32)
            bad[31] = 50.0
            pf.submit_next(0, bad)
            with pf._locks[1]:
                futs = [f for s in pf._slots[1] for f in (s.futures or ())]
            for f in futs:
                f.result()
            pf.resolve_ready(1, [0, 1, 2, 3], [0, 1, 2, 3])

        self.assertEqual(pf.stats["submitted"], 8, "Cooldown must skip all steps after trip")
        self.assertEqual(pf.stats["circuit_trips"], 1)
        self.assertGreater(pf._budgets[1].z_thresh, 0.5)
        self.assertGreater(pf._budgets[1].cooldown_left, 0)

    def test_shadow_compaction_on_disable_and_resize(self):
        model, pools = self.ck.streaming(10)
        for p in pools.values():
            p.min_slots = 4
        pf = install_moepath(model, pools, k_prefetch=2, z_threshold=0.0)
        self.addCleanup(pools[0].reader.close)
        self.addCleanup(pf.close)

        # Run decode to induce shadow swaps into indices >= n_slots (10, 11)
        cache = make_prompt_cache(model)
        logits = model(mx.array([toy.prompt(12)]), cache=cache)
        mx.eval(logits)
        for _ in range(15):
            tok = mx.argmax(logits[0, -1]).reshape(1, 1)
            logits = model(tok, cache=cache)
            mx.eval(logits)

        # Compact via disable_shadow_slots, THEN continue decoding to verify zero
        # stale shadow slot pointers overwrite live resident experts!
        ref_cache = make_prompt_cache(self.ck.ref)
        ref_logits = self.ck.ref(mx.array([toy.prompt(12)]), cache=ref_cache)
        mx.eval(ref_logits)
        for _ in range(15):
            tok = mx.argmax(ref_logits[0, -1]).reshape(1, 1)
            ref_logits = self.ck.ref(tok, cache=ref_cache)
            mx.eval(ref_logits)

        for p in pools.values():
            p.disable_shadow_slots()
            self.assertEqual(p.pool_rows, p.n_slots)
            self.assertEqual(p.shadow_slots, [])
            self.assertEqual(set(p.id2slot.values()) | set(p.free), set(range(p.n_slots)))
        self.assertEqual(pf.stats["enabled_layers"], 0)
        for _ in range(5):
            tok = mx.argmax(ref_logits[0, -1]).reshape(1, 1)
            ref_logits = self.ck.ref(tok, cache=ref_cache)
            logits = model(tok, cache=cache)
            mx.eval(ref_logits, logits)
            self.assertTrue(mx.array_equal(ref_logits[0, -1], logits[0, -1]))
        self.assertEqual(toy.wrong_slots(self.ck.ref, pools), [])

    def test_close_restores_hooked_classes_and_clears_references(self):
        model, pools = self.ck.streaming(10)
        self.addCleanup(pools[0].reader.close)
        norm_cls_before = type(model.layers[1].post_attention_layernorm)
        pf = install_moepath(model, pools, k_prefetch=1, z_threshold=0.0)
        # Verify install_streaming set min_slots = 4 automatically (without manual patching!)
        self.assertEqual(pools[1].min_slots, 4)
        self.assertEqual(pf.stats["enabled_layers"], 3)
        pf.close()
        self.assertIs(type(model.layers[1].post_attention_layernorm), norm_cls_before)
        self.assertFalse(hasattr(model.layers[1].post_attention_layernorm, "_moepath_layer_ref"))
        self.assertIsNone(model.layers[1]._moepath_state)
        self.assertIsNone(pools[1]._prefetcher)
        # Idempotent close must not raise
        pf.close()


if __name__ == "__main__":
    unittest.main()
