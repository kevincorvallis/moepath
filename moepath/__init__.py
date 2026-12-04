"""moepath: zero-extra-sync lookahead prefetching and graph-ordered compact packs for SSD MoE streaming."""

from .graph_pack import (
    ExpertPack,
    adjacent_weight,
    build_coactivation_matrix,
    build_pack,
    load_graph_orders,
    optimize_expert_order,
    pack_size,
)
from .prefetch import LookaheadPrefetcher, install_moepath

__all__ = [
    "ExpertPack",
    "LookaheadPrefetcher",
    "adjacent_weight",
    "build_coactivation_matrix",
    "build_pack",
    "install_moepath",
    "load_graph_orders",
    "optimize_expert_order",
    "pack_size",
]
