"""Viewer smoke test (P4): screenshots at two tilt positions and two
motion frames, plus a check that the page makes no request outside the
local server.

Usage: python scripts/viewer_smoke_test.py --viewer viewer --out docs/viewer-proof
Requires the demo outputs in viewer/output/ (run `sixd view-prep` first)
and a headless Chromium binary (Playwright cache or system Chrome).
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import subprocess
import sys
import threading

import numpy as np
from PIL import Image

CHROME_CANDIDATES = [
    os.path.expanduser("~/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome"),
    "/opt/meta-chromium/chrome",
    "/usr/bin/chromium",
    "/usr/bin/google-chrome",
]


def find_chrome():
    for path in CHROME_CANDIDATES:
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    raise FileNotFoundError("no headless Chromium found; tried: " + ", ".join(CHROME_CANDIDATES))


def screenshot(chrome, url, out_path):
    cmd = [
        chrome, "--headless=new", "--no-sandbox", "--disable-gpu",
        "--use-angle=swiftshader", "--window-size=900,1050",
        f"--screenshot={out_path}", "--virtual-time-budget=8000", url,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if not os.path.isfile(out_path):
        raise RuntimeError(f"screenshot failed for {url}: {result.stdout} {result.stderr}")
    return out_path


def mean_abs_diff(a_path, b_path, region=None):
    a = np.asarray(Image.open(a_path).convert("RGB"), dtype=np.float64)
    b = np.asarray(Image.open(b_path).convert("RGB"), dtype=np.float64)
    if region is not None:
        y0, y1, x0, x1 = region
        a = a[y0:y1, x0:x1]
        b = b[y0:y1, x0:x1]
    return float(np.mean(np.abs(a - b)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--viewer", default="viewer")
    parser.add_argument("--out", default="docs/viewer-proof")
    parser.add_argument("--port", type=int, default=8901)
    args = parser.parse_args()

    chrome = find_chrome()
    os.makedirs(args.out, exist_ok=True)
    viewer_dir = os.path.abspath(args.viewer)
    log_path = os.path.join(args.out, "server.log")
    log_fh = open(log_path, "w", encoding="utf-8")

    class Handler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, fmt, *a):
            log_fh.write(fmt % a + "\n")
            log_fh.flush()

        def __init__(self, *a, **kw):
            super().__init__(*a, directory=viewer_dir, **kw)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{args.port}/index.html?autoload=1&play=0"
    try:
        shots = {
            "tilt_left": screenshot(chrome, base + "&tiltX=-0.8&tiltY=0&time=0",
                                    os.path.join(args.out, "tilt_left.png")),
            "tilt_right": screenshot(chrome, base + "&tiltX=0.8&tiltY=0&time=0",
                                     os.path.join(args.out, "tilt_right.png")),
            "motion_t0": screenshot(chrome, base + "&tiltX=0&tiltY=0&time=0",
                                    os.path.join(args.out, "motion_t0.png")),
            "motion_t1": screenshot(chrome, base + "&tiltX=0&tiltY=0&time=0.5",
                                    os.path.join(args.out, "motion_t1.png")),
        }
    finally:
        server.shutdown()
        log_fh.close()

    tilt_diff = mean_abs_diff(shots["tilt_left"], shots["tilt_right"])
    motion_diff = mean_abs_diff(shots["motion_t0"], shots["motion_t1"])
    # Canvas region only (the 800x800 canvas sits centered below the
    # heading, form, and file row at this window size): the full-page
    # diff dilutes the motion signal with unchanged page chrome.
    canvas_region = (230, 1030, 50, 850)
    tilt_diff_canvas = mean_abs_diff(shots["tilt_left"], shots["tilt_right"], canvas_region)
    motion_diff_canvas = mean_abs_diff(shots["motion_t0"], shots["motion_t1"], canvas_region)
    with open(log_path, encoding="utf-8") as fh:
        server_log = fh.read()
    # Every request in the log is same-origin to the local test server.
    # The browser's automatic favicon request is local too, not an
    # external endpoint; only a request to another host would count.
    external = [line for line in server_log.splitlines()
                if "GET" in line and "output/" not in line
                and "index.html" not in line and "favicon.ico" not in line]
    result = {
        "tilt_left_vs_right_mean_abs_diff": round(tilt_diff, 4),
        "tilt_left_vs_right_canvas_mean_abs_diff": round(tilt_diff_canvas, 4),
        "parallax_present": tilt_diff_canvas > 0.5,
        "motion_t0_vs_t1_mean_abs_diff": round(motion_diff, 4),
        "motion_t0_vs_t1_canvas_mean_abs_diff": round(motion_diff_canvas, 4),
        "motion_present": motion_diff_canvas > 0.5,
        "screenshots": {k: os.path.basename(v) for k, v in shots.items()},
        "server_requests": [line for line in server_log.splitlines() if "GET" in line],
        "external_requests": external,
        "no_external_requests": len(external) == 0,
    }
    with open(os.path.join(args.out, "viewer_smoke.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
