"""Compatibility shim forwarding to `moepath.graph_pack` (v1-v4 manifests)."""

from moepath.graph_pack import (  # noqa: F401
    ExpertPack,
    _BLOCK,
    _MANIFEST,
    _PARTS_BY_LAYOUT,
    _PAYLOAD,
    _TILE,
    _fingerprint,
    build_pack,
    main,
    pack_size,
)
