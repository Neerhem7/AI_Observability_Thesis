"""Launch the local annotation app (Milestone 7N) on 127.0.0.1 only, with usage statistics off.

    python -m src.experiments.hybrid.annotation_app_launch --role primary
    python -m src.experiments.hybrid.annotation_app_launch --role secondary --port 8502

Run it from the project root. There is no option to bind another address or to share the app publicly.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from .annotation_app_core import DEFAULT_OUT_DIR, DEFAULT_RUN_DIR

LOOPBACK = "127.0.0.1"
APP = Path(__file__).with_name("annotation_app.py")
ROOT = Path(__file__).resolve().parents[3]


def streamlit_command(role: str, port: int = 8501, run_dir: Path = DEFAULT_RUN_DIR,
                      out_dir: Path = DEFAULT_OUT_DIR) -> list[str]:
    """The exact command: loopback bind, headless, no usage statistics, no CORS, no file watcher reloads."""
    if role not in ("primary", "secondary"):
        raise ValueError("role must be 'primary' or 'secondary'")
    if not 1024 <= int(port) <= 65535:
        raise ValueError("port must be between 1024 and 65535")
    return [sys.executable, "-m", "streamlit", "run", str(APP),
            "--server.address", LOOPBACK, "--server.port", str(int(port)), "--server.headless", "true",
            "--browser.gatherUsageStats", "false", "--browser.serverAddress", LOOPBACK,
            "--server.enableCORS", "true", "--server.enableXsrfProtection", "true",
            "--server.fileWatcherType", "none", "--global.developmentMode", "false",
            "--client.toolbarMode", "viewer", "--client.showErrorDetails", "false",
            "--", "--role", role, "--run-dir", str(run_dir), "--out-dir", str(out_dir)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Local annotation app (127.0.0.1 only; no network use).")
    ap.add_argument("--role", choices=["primary", "secondary"], required=True)
    ap.add_argument("--port", type=int, default=8501)
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--print-only", action="store_true", help="print the command instead of running it")
    a = ap.parse_args(argv)
    cmd = streamlit_command(a.role, a.port, a.run_dir, a.out_dir)
    if a.print_only:
        print(" ".join(cmd))
        return 0
    if Path.cwd().resolve() != ROOT:
        print(f"run this from the project root: cd {ROOT}", file=sys.stderr)
        return 2
    env = {**os.environ, "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false", "STREAMLIT_SERVER_ADDRESS": LOOPBACK}
    print(f"Annotation app ({a.role}) at http://{LOOPBACK}:{a.port}  (Ctrl+C to stop)")
    return subprocess.call(cmd, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
