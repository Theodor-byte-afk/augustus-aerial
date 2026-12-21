#!/usr/bin/env python3
"""Einstiegspunkt für Augustus Aerial v2 (schlanker 6-Schichten-Leitstand ohne Drohnen-Altlasten)."""

import argparse
import os
from pathlib import Path

from augustus.command.server import AugustusV2Runtime, create_v2_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Augustus Aerial v2 — Edge-Lagebild Leitstand")
    parser.add_argument("--port", type=int, default=8081, help="HTTP-Port (Standard: 8081)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind-Adresse")
    parser.add_argument("--video", type=str, default="", help="Optionaler Pfad zu Video-Datei")
    parser.add_argument("--rtsp", type=str, default="", help="Optionaler RTSP-Stream (oder AUGUSTUS_RTSP_URL aus .env)")
    args = parser.parse_args()

    rtsp_url = args.rtsp.strip() or (os.getenv("AUGUSTUS_RTSP_URL", "").strip() if not args.video else "")
    rt = AugustusV2Runtime(
        video_path=Path(args.video) if args.video else None,
        rtsp_url=rtsp_url or None,
        enable_ai=True,
    )
    rt.start()
    app = create_v2_app(rt)
    print(f"Augustus Aerial v2 Leitstand läuft auf http://{args.host}:{args.port}")
    try:
        app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)
    finally:
        rt.stop()


if __name__ == "__main__":
    main()
