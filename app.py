"""Ultimate Image Processing Toolkit by SECourses - launcher.

This process deliberately imports **no** machine-learning library on start-up:
torch, ultralytics, SAM 3.1 and GroundingDINO are only imported once a job
actually runs.  Jobs run in this process by default and keep their model loaded
between runs; switching model unloads the previous one first, and ticking *Run
every task in a subprocess* on the Performance tab moves each job into a
throw-away process that returns its VRAM in full when it exits.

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
