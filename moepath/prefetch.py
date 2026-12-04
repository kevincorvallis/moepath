"""Lookahead expert prefetcher with in-pool Shadow Slots.

Design invariants:
1. Async lookahead overlapped with Layer L's SSD reads: Layer L+1's lookahead
   prediction runs asynchronously on the GPU while Layer L's demand `ensure()`
   waits on SSD, avoiding blocking Layer L's router sync.
2. Post-`ensure()` launch: Layer L+1's prefetch submits only AFTER Layer L's demand
   `ensure()` completes, so speculative I/O never competes with Layer L's critical
   misses and overlaps Layer L's FFN tail + Layer L+1's attention/GatedDeltaNet.
3. Zero-copy in-pool Shadow Slots: Background reads land straight into dedicated
   shadow rows inside `pool.pool` (Layers 1..N-1 only; strictly disjoint from
   `id2slot` and `free`). On hit, an O(1) slot-index swap promotes the shadow row
   using the pool's normal `routed`-protected eviction policy (0 bytes copied).
4. Dedicated parallel cancellable I/O pool: Never submits into `reader._ex`. Spans
   of a prefetched expert issue concurrently across worker threads while checking
   `cancel_ev` before each span and crediting all physical bytes read (including
   cancelled and failed reads) to `reader` and `stats`.
5. WiSP / OOD protection: Scale-invariant z-margins with explicit flat-logit guard,
   overlap-window budgeting, per-layer precision EMA circuit breaking, and hard
   mode/budget kill-switches.
"""

from __future__ import annotations

import os
import threading
import time
import weakref
from concurrent.futures import Future, ThreadPoolExecutor, wait as _wait_all
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from streamlx.pool import StreamingSwitchMLP, _storage


_PREFETCH_SCRATCH = threading.local()


def _scratch(n: int) -> memoryview:
    buf = getattr(_PREFETCH_SCRATCH, "buf", None)
    if buf is None or len(buf) < n:
        buf = _PREFETCH_SCRATCH.buf = bytearray(n)
    return memoryview(buf)[:n]


@dataclass
class _ShadowSlot:
    slot_idx: int
    state: str = "FREE"          # FREE | WRITING | CANCELLING | READY
    expert: int | None = None
    futures: list[Future] | None = None
    cancel_ev: threading.Event | None = None
    remaining: int = 0
    failed: bool = False
    bytes_read: int = 0
    reads_issued: int = 0
    started_at: float = 0.0
    finished_at: float = 0.0


@dataclass
class _LayerBudget:
    z_thresh: float
    initial_z: float
    max_z: float
    min_precision: float
    window_size: int
    window_hits: int = 0
    window_total: int = 0
    cooldown_left: int = 0
    backoff_tokens: int = 32
    idle_ema_s: float = 0.0012
    expert_io_ema_s: float = 0.00025
    last_submit_at: float = 0.0
    circuit_trips: int = 0
    submitted: int = 0
    hits: int = 0
    inflight_hits: int = 0
    wasted: int = 0
    cancelled: int = 0
    bytes_read: int = 0
    wasted_bytes: int = 0


_MHC_HOOKS: dict = {}
_NORM_HOOKS: dict = {}


def _is_single_token(x: mx.array) -> bool:
    if x.ndim == 3:
        return x.shape[0] == 1 and x.shape[1] == 1
    if x.ndim == 2:
        return x.shape[0] == 1
    return False


def _capture_hook_for(layer):
    """Install a cycle-free single-token state capture hook on `layer`."""
    mhc = getattr(layer, "mlp_hyper_connection", None)
    if mhc is not None:
        base_cls = getattr(type(mhc), "_moepath_base", type(mhc))
        if type(mhc) is base_cls:
            sub = _MHC_HOOKS.get(base_cls)
            if sub is None:
                def __call__(self, hyper_input, *args, **kwargs):
                    out = base_cls.__call__(self, hyper_input, *args, **kwargs)
                    ref = getattr(self, "_moepath_layer_ref", None)
                    owner = ref() if ref is not None else None
                    if owner is not None and _is_single_token(hyper_input):
                        owner._moepath_state = out[1] if isinstance(out, tuple) else hyper_input
                    return out

                sub = _MHC_HOOKS[base_cls] = type(
                    base_cls.__name__, (base_cls,), {
                        "__call__": __call__,
                        "_moepath_base": base_cls,
                        "__module__": base_cls.__module__,
                        "__qualname__": base_cls.__qualname__,
                    }
                )
            mhc.__class__ = sub
        mhc._moepath_layer_ref = weakref.ref(layer)
        return "mhc", mhc, base_cls

    norm = getattr(layer, "post_attention_layernorm", None)
    if norm is not None:
        base_cls = getattr(type(norm), "_moepath_base", type(norm))
        if type(norm) is base_cls:
            sub = _NORM_HOOKS.get(base_cls)
            if sub is None:
                def __call__(self, x, *args, **kwargs):
                    ref = getattr(self, "_moepath_layer_ref", None)
                    owner = ref() if ref is not None else None
                    if owner is not None and _is_single_token(x):
                        owner._moepath_state = x
                    return base_cls.__call__(self, x, *args, **kwargs)

                sub = _NORM_HOOKS[base_cls] = type(
                    base_cls.__name__, (base_cls,), {
                        "__call__": __call__,
                        "_moepath_base": base_cls,
                        "__module__": base_cls.__module__,
                        "__qualname__": base_cls.__qualname__,
                    }
                )
            norm.__class__ = sub
        norm._moepath_layer_ref = weakref.ref(layer)
        return "norm", norm, base_cls

    return "none", None, None


class LookaheadPrefetcher:
    """Async lookahead prefetcher backed by in-pool Shadow Slots."""

    def __init__(
        self,
        model,
        pools: dict[int, StreamingSwitchMLP],
        *,
        k_prefetch: int = 2,
        z_threshold: float = 0.25,
        max_z: float = 2.0,
        min_precision: float = 0.75,
        circuit_window: int = 16,
        workers: int = 6,
        window_budget: bool = True,
        predictor_fn=None,
    ):
        self.model = model
        self.pools = pools
        self.reader = next(iter(pools.values())).reader
        self.k_prefetch = max(0, int(k_prefetch))
        self.z_threshold = float(z_threshold)
        self.max_z = float(max_z)
        self.min_precision = float(min_precision)
        self.circuit_window = max(4, int(circuit_window))
        self.window_budget = bool(window_budget)
        self._custom_predictor = predictor_fn
        self._enabled = self.k_prefetch > 0
        self._closed = False
        self._lifecycle_lock = threading.Lock()
        self._ex = ThreadPoolExecutor(max_workers=max(1, int(workers)),
                                      thread_name_prefix="moepath-pf")

        self._layers = list(model.layers)
        self._ordered_layers = sorted(pools)
        self._next_layer: dict[int, int] = {
            a: b for a, b in zip(self._ordered_layers, self._ordered_layers[1:])
        }
        # Only target layers (layers that have a predecessor) ever receive prefetches;
        # Layer 0 never allocates shadow slots or takes lock overhead.
        self._target_layers: set[int] = set(self._next_layer.values())
        self._hooks: dict[int, tuple] = {}
        self._locks: dict[int, threading.Lock] = {l: threading.Lock() for l in pools}
        self._slots: dict[int, list[_ShadowSlot]] = {l: [] for l in pools}
        self._budgets: dict[int, _LayerBudget] = {
            l: _LayerBudget(
                z_thresh=self.z_threshold,
                initial_z=self.z_threshold,
                max_z=self.max_z,
                min_precision=self.min_precision,
                window_size=self.circuit_window,
            )
            for l in pools
        }
        self._enabled_layers: set[int] = set()
        self._tensor_meta: dict[int, list[tuple]] = {}

        # Cleanly close any previously attached prefetcher on these pools first.
        prev_pfs = {p._prefetcher for p in pools.values() if p._prefetcher is not None}
        for prev in prev_pfs:
            prev.close()

        for l in self._ordered_layers:
            layer_mod = self._layers[l]
            layer_mod._moepath_state = None
            self._hooks[l] = _capture_hook_for(layer_mod)
            pool = pools[l]
            pool._prefetcher = self
            meta = []
            for proj in pool.projs:
                for part in pool.parts:
                    loc = pool.triples_loc[proj][part]
                    meta.append((proj, part, loc, loc.row_stride, len(loc.shape) == 1))
            self._tensor_meta[l] = meta
            self._setup_layer_shadow(l)

        self.reader._prefetcher = self

    def _eligible(self, layer_idx: int) -> bool:
        if not self._enabled or self._closed:
            return False
        if layer_idx not in self._target_layers:
            return False
        pool = self.pools.get(layer_idx)
        if pool is None or (pool.router is None and self._custom_predictor is None):
            return False
        if len(pool.visits) > 1:
            return False
        if pool.holds_all():
            return False
        if pool.n_slots < 2 * pool.min_slots:
            return False
        if pool.n_slots + 1 > pool.n_experts:
            return False
        return True

    def _setup_layer_shadow(self, layer_idx: int) -> None:
        pool = self.pools[layer_idx]
        if not self._eligible(layer_idx):
            self._enabled_layers.discard(layer_idx)
            self._slots[layer_idx] = []
            return
        k = min(self.k_prefetch, pool.n_experts - pool.n_slots)
        if k <= 0:
            self._enabled_layers.discard(layer_idx)
            self._slots[layer_idx] = []
            return
        shadow_indices = pool.enable_shadow_slots(k)
        if not shadow_indices:
            self._enabled_layers.discard(layer_idx)
            self._slots[layer_idx] = []
            return
        self._slots[layer_idx] = [_ShadowSlot(slot_idx=idx) for idx in shadow_indices]
        self._enabled_layers.add(layer_idx)

    def on_shadow_disabled(self, layer_idx: int) -> None:
        """Called by `pool.disable_shadow_slots()` to clear stale slot pointers."""
        with self._locks[layer_idx]:
            self._enabled_layers.discard(layer_idx)
            self._slots[layer_idx] = []

    def on_pool_resized(self, layer_idx: int) -> None:
        self.drain_layer(layer_idx)
        self._setup_layer_shadow(layer_idx)

    def clear_state(self, layer_idx: int) -> None:
        """Release any captured activation tensor on `layer_idx` immediately."""
        if 0 <= layer_idx < len(self._layers):
            self._layers[layer_idx]._moepath_state = None

    # -- prediction ---------------------------------------------------------

    def build_prediction(self, layer_idx: int, fallback_x: mx.array):
        """Return lazy `(top_idx, top_vals, std)` packet for `next_layer`, or None."""
        src_layer = self._layers[layer_idx]
        state = getattr(src_layer, "_moepath_state", None)
        src_layer._moepath_state = None
        if not self._enabled or self._closed:
            return None
        nxt = self._next_layer.get(layer_idx)
        if nxt is None or nxt not in self._enabled_layers:
            return None
        b = self._budgets[nxt]
        if b.cooldown_left > 0:
            b.cooldown_left -= 1
            return None
        if not self._has_free_shadow(nxt):
            return None
        if state is None:
            state = fallback_x

        pool_nxt = self.pools[nxt]
        if self._custom_predictor is not None:
            lg = self._custom_predictor(nxt, state)
            if lg is None:
                return None
            lg = lg.astype(mx.float32).reshape(-1)
        else:
            kind, mod, base_cls = self._hooks[nxt]
            if kind == "mhc" and state.shape[-1] == mod.hc_count * mod.hidden_size:
                out = base_cls.__call__(mod, state)
                x_in = out[0] if isinstance(out, tuple) else out
            elif kind == "norm":
                # Guard against shape mismatch (e.g. latent experts) or double-norm.
                w_dim = getattr(getattr(mod, "weight", None), "shape", (None,))[-1]
                if w_dim is not None and state.shape[-1] != w_dim:
                    return None
                x_in = base_cls.__call__(mod, state)
            else:
                x_in = fallback_x
            lg = pool_nxt.router(x_in).astype(mx.float32).reshape(-1)

        k_top = max(1, pool_nxt.min_slots)
        m = min(pool_nxt.n_experts, max(2 * k_top, k_top + self.k_prefetch))
        top_idx = mx.argpartition(-lg, m - 1)[:m]
        top_vals = lg[top_idx]
        std = mx.sqrt(mx.mean((lg - mx.mean(lg)) ** 2))
        return (top_idx, top_vals, std)

    def _has_free_shadow(self, layer_idx: int) -> bool:
        with self._locks[layer_idx]:
            return any(s.state == "FREE" for s in self._slots[layer_idx])

    # -- fast span planning & parallel background submission ----------------

    def _plan_expert_spans(self, layer_idx: int, expert: int, row_index: int) -> tuple[list, list]:
        """Plan coalesced spans and any 1D vector copies without mutating storage yet."""
        reader = self.reader
        raw = []
        vecs = []
        for proj, part, loc, width, is_1d in self._tensor_meta[layer_idx]:
            if is_1d:
                vecs.append((proj, part, loc, row_index * width, expert * width, width))
                continue
            path, off, nb = reader.expert_row(loc, expert)
            raw.append((path, off, nb, (proj, part, row_index * width, nb)))
        raw.sort(key=lambda r: (r[0], r[1]))
        spans = []
        pack_path = reader.expert_pack.path if reader.expert_pack is not None else None
        shard_limit = min(reader.max_span, 2 * 1024 * 1024)
        pack_limit = min(reader.max_span, 4 * 1024 * 1024)
        for path, off, n, target in raw:
            if spans:
                s_path, s_off, s_n, items = spans[-1]
                gap = off - (s_off + s_n)
                limit = pack_limit if path == pack_path else shard_limit
                if path == s_path and gap == 0 and (off + n) - s_off <= limit:
                    items.append(target)
                    spans[-1] = (s_path, s_off, (off + n) - s_off, items)
                    continue
            spans.append((path, off, n, [target]))
        return spans, vecs

    def submit_next(self, layer_idx: int, pred_packet) -> int:
        """Launch bounded, confidence-gated parallel prefetches for `next_layer`."""
        if pred_packet is None or not self._enabled or self._closed:
            return 0
        nxt = self._next_layer.get(layer_idx)
        if nxt is None or nxt not in self._enabled_layers:
            return 0
        pool = self.pools[nxt]
        if pool.holds_all():
            return 0

        k_top = max(1, pool.min_slots)
        if isinstance(pred_packet, tuple) and len(pred_packet) == 3:
            t_idx, t_vals, t_std = pred_packet
            idx_np = np.array(t_idx, dtype=np.int32)
            vals_np = np.array(t_vals, dtype=np.float32)
            std = float(t_std.item())
            if std <= 1e-5:  # explicit flat-logit guard even at z_threshold=0.0
                return 0
            order = np.argsort(-vals_np)
            top_idx = idx_np[order]
            top_vals = vals_np[order]
            kth = float(top_vals[min(k_top - 1, top_vals.size - 1)])
        else:
            scores = np.asarray(pred_packet, dtype=np.float32).reshape(-1)
            n_exp = scores.size
            if n_exp != pool.n_experts:
                return 0
            std = float(scores.std())
            if std <= 1e-5:
                return 0
            m = min(n_exp, max(2 * k_top, k_top + self.k_prefetch))
            part = np.argpartition(-scores, m - 1)[:m]
            part = part[np.argsort(-scores[part])]
            top_idx = part
            top_vals = scores[part]
            kth = float(top_vals[min(k_top - 1, top_vals.size - 1)])

        b = self._budgets[nxt]
        k_cap = self.k_prefetch
        if self.window_budget and b.expert_io_ema_s > 0:
            fit = int(b.idle_ema_s / b.expert_io_ema_s)
            k_cap = max(1, min(self.k_prefetch, fit))

        with self._locks[nxt]:
            if nxt not in self._enabled_layers:
                return 0
            staged = {s.expert for s in self._slots[nxt]
                      if s.state in ("WRITING", "READY") and s.expert is not None}
            free_slots = [s for s in self._slots[nxt] if s.state == "FREE"]

        if not free_slots:
            return 0

        picks: list[int] = []
        limit = min(k_cap, len(free_slots))
        for e_raw, val in zip(top_idx, top_vals):
            e = int(e_raw)
            if e in pool.id2slot or e in staged:
                continue
            z = (float(val) - kth) / std
            if z < b.z_thresh:
                break
            picks.append(e)
            if len(picks) >= limit:
                break

        if not picks:
            return 0

        now = time.perf_counter()
        b.last_submit_at = now
        launched = 0
        for e, slot_obj in zip(picks, free_slots):
            spans, vecs = self._plan_expert_spans(nxt, e, slot_obj.slot_idx)
            cancel_ev = threading.Event()
            with self._lifecycle_lock:
                if self._closed:
                    break
                with self._locks[nxt]:
                    if slot_obj.state != "FREE" or nxt not in self._enabled_layers:
                        continue
                    # Apply 1D vector copies only AFTER acquiring the FREE slot!
                    for proj, part, loc, dst_off, src_off, width in vecs:
                        vec = memoryview(self.reader._vector(loc)).cast("B")
                        try:
                            with _storage(pool.pool[proj][part]) as mv:
                                mv[dst_off:dst_off + width] = vec[src_off:src_off + width]
                        finally:
                            vec.release()
                    if not spans:
                        slot_obj.state = "READY"
                        slot_obj.expert = e
                        slot_obj.futures = []
                        slot_obj.cancel_ev = cancel_ev
                        slot_obj.remaining = 0
                        slot_obj.failed = False
                        slot_obj.bytes_read = 0
                        slot_obj.reads_issued = 0
                        slot_obj.started_at = now
                        slot_obj.finished_at = now
                        b.submitted += 1
                        launched += 1
                        continue
                    slot_obj.state = "WRITING"
                    slot_obj.expert = e
                    slot_obj.cancel_ev = cancel_ev
                    slot_obj.remaining = len(spans)
                    slot_obj.failed = False
                    slot_obj.bytes_read = 0
                    slot_obj.reads_issued = 0
                    slot_obj.started_at = now
                    slot_obj.finished_at = 0.0
                    futs = []
                    try:
                        for sp in spans:
                            futs.append(self._ex.submit(
                                self._span_worker, nxt, pool, slot_obj, sp, cancel_ev
                            ))
                    except BaseException:
                        cancel_ev.set()
                        slot_obj.remaining = len(futs)
                        slot_obj.futures = futs
                        if not futs:
                            slot_obj.state = "FREE"
                            slot_obj.expert = None
                            slot_obj.cancel_ev = None
                        raise
                    slot_obj.futures = futs
                    b.submitted += 1
                    launched += 1
        return launched

    def _span_worker(self, layer_idx: int, pool: StreamingSwitchMLP,
                     slot_obj: _ShadowSlot, span: tuple,
                     cancel_ev: threading.Event) -> bool:
        """Read one span directly into its shadow slot; account all physical bytes."""
        path, off, n, items = span
        got_bytes = 0
        read_ok = False
        if not cancel_ev.is_set():
            try:
                fd = self.reader._fd(path)
                if len(items) == 1:
                    proj, part, boff, blen = items[0]
                    with _storage(pool.pool[proj][part]) as full_mv:
                        with full_mv[boff:boff + blen] as mv:
                            got = os.preadv(fd, [mv], off)
                    if got != n:
                        raise OSError(f"short prefetch read {got}/{n} at {off} of {path}")
                else:
                    buf = _scratch(n)
                    got = os.preadv(fd, [buf], off)
                    if got != n:
                        raise OSError(f"short prefetch read {got}/{n} at {off} of {path}")
                    pos = 0
                    for x in items:
                        if isinstance(x, int):
                            pos += x
                        else:
                            proj, part, boff, blen = x
                            with _storage(pool.pool[proj][part]) as mv:
                                mv[boff:boff + blen] = buf[pos:pos + blen]
                            pos += blen
                got_bytes = n
                read_ok = True
            except BaseException:
                read_ok = False

        if got_bytes:
            with self.reader._stats_lock:
                self.reader.bytes_read += got_bytes
                self.reader.reads += 1

        b = self._budgets[layer_idx]
        with self._locks[layer_idx]:
            if got_bytes:
                slot_obj.bytes_read += got_bytes
                slot_obj.reads_issued += 1
            if not read_ok:
                slot_obj.failed = True
            slot_obj.remaining -= 1
            if slot_obj.remaining == 0:
                slot_obj.finished_at = time.perf_counter()
                if cancel_ev.is_set() or slot_obj.failed:
                    # Credit EVERY physical byte read by cancelled or failed prefetches!
                    nb = slot_obj.bytes_read
                    if nb:
                        b.bytes_read += nb
                        b.wasted_bytes += nb
                    slot_obj.bytes_read = 0
                    slot_obj.reads_issued = 0
                    slot_obj.state = "FREE"
                    slot_obj.expert = None
                    slot_obj.futures = None
                    slot_obj.cancel_ev = None
                    return False
                slot_obj.state = "READY"
                return True
        return read_ok

    # -- resolution at Layer L arrival --------------------------------------

    def _record_outcome(self, b: _LayerBudget, hit: bool, bytes_read: int) -> None:
        b.bytes_read += bytes_read
        b.window_total += 1
        if hit:
            b.window_hits += 1
        else:
            b.wasted_bytes += bytes_read
        if b.window_total >= b.window_size:
            prec = b.window_hits / b.window_total
            if prec < b.min_precision:
                b.z_thresh = min(b.max_z, b.z_thresh + 0.35)
                if prec < 0.50 or b.z_thresh >= b.max_z:
                    b.cooldown_left = b.backoff_tokens
                    b.backoff_tokens = min(256, b.backoff_tokens * 2)
                    b.circuit_trips += 1
            elif prec >= 0.90 and b.z_thresh > b.initial_z:
                b.z_thresh = max(b.initial_z, b.z_thresh - 0.10)
                b.backoff_tokens = 32
            b.window_hits = 0
            b.window_total = 0

    def resolve_ready(self, layer_idx: int, uniq: list[int], routed) -> tuple[list[tuple], float]:
        """Harvest READY hits (O(1) shadow swap), cancel mispredictions, return WRITING hits."""
        if layer_idx not in self._enabled_layers:
            return [], 0.0
        pool = self.pools[layer_idx]
        b = self._budgets[layer_idx]
        now = time.perf_counter()
        if b.last_submit_at > 0:
            idle_dt = max(0.0, now - b.last_submit_at)
            b.idle_ema_s = 0.8 * b.idle_ema_s + 0.2 * min(idle_dt, 0.02)
            b.last_submit_at = 0.0

        want = set(uniq)
        ready_hits: list[tuple[int, _ShadowSlot, int, float]] = []
        inflight_hits: list[tuple[int, _ShadowSlot, list[Future]]] = []
        wasted_events: list[tuple[int, bool]] = []

        with self._locks[layer_idx]:
            for s in self._slots[layer_idx]:
                if s.state == "READY":
                    e = s.expert
                    nb = s.bytes_read
                    io_dt = max(0.0, s.finished_at - s.started_at)
                    if e in want and e not in pool.id2slot:
                        ready_hits.append((e, s, nb, io_dt))
                    else:
                        s.bytes_read = 0
                        s.state = "FREE"
                        s.expert = None
                        s.futures = None
                        s.cancel_ev = None
                        wasted_events.append((nb, False))
                elif s.state == "WRITING":
                    e = s.expert
                    if e in want and e not in pool.id2slot:
                        inflight_hits.append((e, s, list(s.futures or ())))
                    else:
                        if s.cancel_ev is not None:
                            s.cancel_ev.set()
                        s.state = "CANCELLING"
                        # Actual bytes read by this cancelled prefetch are credited
                        # inside _span_worker when its remaining spans finish!
                        wasted_events.append((0, True))

        avoided_s = 0.0
        for nb, was_cancelled in wasted_events:
            if was_cancelled:
                b.cancelled += 1
            b.wasted += 1
            self._record_outcome(b, False, nb)

        use_rank = routed is not None
        keep = set(routed) if use_rank else want
        for e, s, nb, io_dt in ready_hits:
            if io_dt > 0:
                b.expert_io_ema_s = 0.8 * b.expert_io_ema_s + 0.2 * min(io_dt, 0.02)
            new_shadow = pool.swap_in_shadow(e, s.slot_idx, keep=keep, use_rank=use_rank)
            with self._locks[layer_idx]:
                s.slot_idx = new_shadow
                s.bytes_read = 0
                s.state = "FREE"
                s.expert = None
                s.futures = None
                s.cancel_ev = None
            b.hits += 1
            avoided_s += io_dt if io_dt > 0 else b.expert_io_ema_s
            self._record_outcome(b, True, nb)

        return inflight_hits, avoided_s

    def finish_inflight(self, layer_idx: int, inflight_hits: list[tuple],
                        routed, wait_fn=None, *, use_rank: bool = True) -> list[int]:
        """Wait for WRITING hits, O(1)-swap succeeded ones, return failed expert IDs."""
        if not inflight_hits:
            return []
        pool = self.pools[layer_idx]
        b = self._budgets[layer_idx]
        all_futs = [f for _, _, futs in inflight_hits for f in futs]
        try:
            if wait_fn is not None and all_futs:
                wait_fn(all_futs)
        except BaseException:
            if all_futs:
                _wait_all(all_futs)
            raise
        for f in all_futs:
            try:
                f.result()
            except BaseException:
                pass
        failed: list[int] = []
        keep = set(routed) if routed is not None else set()
        for e, s, _ in inflight_hits:
            with self._locks[layer_idx]:
                ready = s.state == "READY" and s.expert == e and not s.failed
                nb = s.bytes_read
                io_dt = max(0.0, s.finished_at - s.started_at)
            if ready and e not in pool.id2slot:
                if io_dt > 0:
                    b.expert_io_ema_s = 0.8 * b.expert_io_ema_s + 0.2 * min(io_dt, 0.02)
                new_shadow = pool.swap_in_shadow(e, s.slot_idx, keep=keep, use_rank=use_rank)
                # Count promoted inflight prefetch consistently in pool accounting so
                # hits + misses always equals total routed accesses!
                pool.hits += 1
                with self._locks[layer_idx]:
                    s.slot_idx = new_shadow
                    s.bytes_read = 0
                    s.state = "FREE"
                    s.expert = None
                    s.futures = None
                    s.cancel_ev = None
                b.hits += 1
                b.inflight_hits += 1
                self._record_outcome(b, True, nb)
            else:
                with self._locks[layer_idx]:
                    rem_nb = s.bytes_read
                    if rem_nb:
                        b.bytes_read += rem_nb
                        b.wasted_bytes += rem_nb
                    s.bytes_read = 0
                    s.state = "FREE"
                    s.expert = None
                    s.futures = None
                    s.cancel_ev = None
                failed.append(e)
        return failed

    # -- lifecycle / drain barriers -----------------------------------------

    def drain_layer(self, layer_idx: int) -> None:
        futs = []
        with self._locks[layer_idx]:
            for s in self._slots[layer_idx]:
                if s.cancel_ev is not None:
                    s.cancel_ev.set()
                if s.futures:
                    futs.extend(s.futures)
        for fut in futs:
            try:
                fut.result()
            except BaseException:
                pass
        b = self._budgets[layer_idx]
        with self._locks[layer_idx]:
            for s in self._slots[layer_idx]:
                if s.bytes_read:
                    b.bytes_read += s.bytes_read
                    b.wasted_bytes += s.bytes_read
                    s.bytes_read = 0
                s.state = "FREE"
                s.expert = None
                s.futures = None
                s.cancel_ev = None

    def drain_all(self) -> None:
        for l in self._ordered_layers:
            self.drain_layer(l)
            self.clear_state(l)

    def reset_stats(self) -> None:
        for b in self._budgets.values():
            b.submitted = b.hits = b.inflight_hits = b.wasted = b.cancelled = 0
            b.bytes_read = b.wasted_bytes = b.circuit_trips = 0
            b.window_hits = b.window_total = b.cooldown_left = 0
            b.z_thresh = b.initial_z
            b.backoff_tokens = 32
            b.last_submit_at = 0.0

    @property
    def stats(self) -> dict:
        sub = sum(b.submitted for b in self._budgets.values())
        hits = sum(b.hits for b in self._budgets.values())
        ihits = sum(b.inflight_hits for b in self._budgets.values())
        wasted = sum(b.wasted for b in self._budgets.values())
        canc = sum(b.cancelled for b in self._budgets.values())
        br = sum(b.bytes_read for b in self._budgets.values())
        wb = sum(b.wasted_bytes for b in self._budgets.values())
        trips = sum(b.circuit_trips for b in self._budgets.values())
        resolved = hits + wasted
        return {
            "enabled_layers": len(self._enabled_layers),
            "submitted": sub,
            "hits": hits,
            "inflight_hits": ihits,
            "wasted": wasted,
            "cancelled": canc,
            "precision": hits / resolved if resolved else 0.0,
            "bytes_read": br,
            "wasted_bytes": wb,
            "circuit_trips": trips,
        }

    def close(self, *, compact: bool = True) -> None:
        with self._lifecycle_lock:
            if self._closed:
                return
            self._closed = True
        self.drain_all()
        self._ex.shutdown(wait=True)
        # Restore monkey-patched module classes and remove all capture references.
        for l, (kind, mod, base_cls) in self._hooks.items():
            if mod is not None and base_cls is not None:
                if getattr(mod, "_moepath_layer_ref", None) is not None:
                    delattr(mod, "_moepath_layer_ref")
                mod.__class__ = base_cls
            self.clear_state(l)
        for l in self._ordered_layers:
            pool = self.pools.get(l)
            if pool is not None:
                if compact:
                    pool.disable_shadow_slots()
                else:
                    self.on_shadow_disabled(l)
                    pool.shadow_slots = []
                if pool._prefetcher is self:
                    pool._prefetcher = None
        if getattr(self.reader, "_prefetcher", None) is self:
            self.reader._prefetcher = None


def install_moepath(model, pools: dict[int, StreamingSwitchMLP], **kwargs) -> LookaheadPrefetcher:
    """Attach a `LookaheadPrefetcher` to a loaded streaming model."""
    return LookaheadPrefetcher(model, pools, **kwargs)
