"""Run the existing PlatformRuntime with the local LLM as its language engine.

This is an add-only runner:

1. It copies (on first run) the existing platform state to a separate directory,
   so the live 8765 server is not disturbed.
2. It points `christus_platform.runtime.STATE` at that copy before constructing
   the runtime. No existing file is edited.
3. It replaces only `runtime.language` with `LocalCognitiveLanguage`.

The Subject still performs its normal step, affect/memory updates, and stores the
conversation. The LLM never writes memory or executes actions directly.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from christus_hybrid_local.engine import DEFAULT_MODEL, LocalCognitiveEngine  # noqa: E402
from christus_hybrid_local.language import LocalCognitiveLanguage  # noqa: E402

ORIGINAL_STATE = ROOT / "christus_platform" / "state"
DEFAULT_STATE = Path(
    r"USER_HOME\workspace\christus-hybrid-state"
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--gpu-layers", type=int, default=24)
    parser.add_argument("--context", type=int, default=2048)
    args = parser.parse_args(argv)

    if not args.state.exists():
        print(f"copying state {ORIGINAL_STATE} -> {args.state}")
        shutil.copytree(ORIGINAL_STATE, args.state)
    else:
        print(f"using existing hybrid state {args.state}")

    # Patch the module-level state path before PlatformRuntime is constructed.
    import christus_platform.runtime as runtime_module
    runtime_module.STATE = args.state
    from christus_platform.runtime import PlatformRuntime

    engine = LocalCognitiveEngine(
        model=args.model, context=args.context, n_gpu_layers=args.gpu_layers
    ).start()
    print(f"engine ready {engine.status()}")
    try:
        runtime = PlatformRuntime()
        runtime.language = LocalCognitiveLanguage(engine)
        import christus_platform.server as server_module
        server_module.RUNTIME = runtime
        httpd = ThreadingHTTPServer((args.host, args.port), server_module.Handler)
        print(f"HYBRID_URL http://{args.host}:{args.port}")
        print(f"state={args.state} model={args.model}")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            httpd.server_close()
            runtime.close()
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
