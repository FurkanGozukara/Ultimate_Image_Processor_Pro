"""Ultimate Image Processing Toolkit by SECourses - launcher.

This process deliberately imports **no** machine-learning library: torch,
ultralytics, SAM 3.1 and GroundingDINO are only imported inside a job, which by
default runs in a throw-away subprocess.  The Gradio server therefore holds no
CUDA context and no model weights, and VRAM returns to zero after every task.

    python app.py                 # open the UI in your browser
    python app.py --share         # public Gradio link
    python app.py --no-browser --server-port 7861
"""

from __future__ import annotations

import argparse
import multiprocessing
import sys


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ultimate Image Processing Toolkit by SECourses",
    )
    parser.add_argument("--share", action="store_true", help="create a public Gradio link")
    parser.add_argument(
        "--server-port", type=int, default=None, help="port to serve on (default: auto)"
    )
    parser.add_argument(
        "--server-name", type=str, default=None, help="host to bind to (default: 127.0.0.1)"
    )
    parser.add_argument(
        "--no-browser", action="store_true", help="do not open a browser window on launch"
    )
    parser.add_argument(
        "--quiet", action="store_true", help="reduce Gradio's start-up output"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # spawn is required for CUDA workers and is the only method on Windows.
    try:
        multiprocessing.set_start_method("spawn")
    except RuntimeError:
        pass

    from uipp.logging_setup import configure_console_logging, configure_environment

    configure_environment()
    configure_console_logging()

    from uipp.app_ui import launch

    launch(
        share=args.share,
        inbrowser=not args.no_browser,
        server_port=args.server_port,
        server_name=args.server_name,
        quiet=args.quiet,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
