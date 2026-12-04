"""The `moepath` command.

    moepath generate <model dir> [options]    stream with optional --prefetch K
    moepath pack <model dir> --output DIR     build v3/v4 compact or full packs
    moepath serve <model dir> [options]       OpenAI-compatible streaming server
    moepath validate <model dir> [options]    bit-exactness validation vs resident
"""

from __future__ import annotations

import importlib
import sys

COMMANDS = {
    "generate": "streamlx.generate",
    "pack": "moepath.graph_pack",
    "serve": "streamlx.serve",
    "validate": "streamlx.validate",
}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print(__doc__.strip(), file=sys.stderr)
        raise SystemExit(0 if sys.argv[1:2] in (["-h"], ["--help"]) else 2)
    command = sys.argv.pop(1)
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        sys.argv[1:2] = ["--model", sys.argv[1]]
    sys.argv[0] = f"moepath {command}"
    raise SystemExit(importlib.import_module(COMMANDS[command]).main())


if __name__ == "__main__":
    main()
