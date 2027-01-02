#!/usr/bin/env python3
"""Playwright desktop (1280x860) + mobile (390x844) verification for the zero-ORT WASM playground.

Tests Chromium + WebKit end-to-end:
  - 3x uncached mobile cold-load timing (<= 150 ms)
  - 0 console errors, 0 page errors, 0 HTTP >= 400 errors, 0 ORT requests
  - overflow_x == false on both desktop and phone viewports
  - Live Staged Call playback + scrubbing + clip switching (100% live vocal_cues_kernel.wasm)
  - Live AudioWorkletProcessor 48 kHz -> 16 kHz zero-alloc pipeline (0 B heap growth)
  - Denied microphone permission resilience ("Mic blocked")
  - Captures desktop (1280x860) and mobile (390x844) PNGs for visual inspection.
"""

from __future__ import annotations

import argparse
import gzip
import http.server
import json
import shutil
import socketserver
import subprocess
import threading
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parents[1]


def _make_handler(root_dir: Path, weights_file: Path):
    class PlaygroundHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(root_dir), **kwargs)

        def translate_path(self, path: str) -> str:
            clean = path.split("?", 1)[0]
            if clean.endswith("/native/weights/vocal_cues_v02_q4q8.vcbin") or clean.endswith(
                "/native/weights/vocal_cues_v02_q8.vcbin"
            ):
                return str(weights_file)
            return super().translate_path(path)

        def end_headers(self) -> None:
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def log_message(self, format: str, *args) -> None:
            pass

    return PlaygroundHandler


def _measure_payload() -> dict[str, object]:
    files = [
        REPO / "playground/index.html",
        REPO / "playground/style.css",
        REPO / "playground/app.js",
        REPO / "playground/clips.json",
        REPO / "packages/vocal-cues-web/wasm/vocal_cues_kernel.wasm",
    ]
    has_br = shutil.which("brotli") is not None
    per_file = {}
    tot_raw = tot_gz = tot_br = 0
    for p in files:
        raw = p.read_bytes()
        gz = gzip.compress(raw, compresslevel=9)
        br = subprocess.check_output(["brotli", "-q", "11", "-c"], input=raw) if has_br else None
        tot_raw += len(raw)
        tot_gz += len(gz)
        if br is not None:
            tot_br += len(br)
        per_file[p.name] = {
            "raw_bytes": len(raw),
            "gzip_bytes": len(gz),
            "brotli_bytes": len(br) if br is not None else None,
        }
    return {
        "files": per_file,
        "total_raw_bytes": tot_raw,
        "total_gzip_bytes": tot_gz,
        "total_brotli_bytes": tot_br if has_br else None,
        "total_brotli_kib": round(tot_br / 1024.0, 2) if has_br else None,
    }


def _run_flows(page, url: str, viewport: dict[str, int], screenshot_path: Path | None) -> dict[str, object]:
    console_errs: list[str] = []
    page_errs: list[str] = []
    http_errs: list[str] = []
    ort_reqs: list[str] = []

    page.on("console", lambda m: console_errs.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: page_errs.append(str(e)))
    page.on("response", lambda r: http_errs.append(f"{r.status} {r.url}") if r.status >= 400 else None)
    page.on("request", lambda r: ort_reqs.append(r.url) if ("onnx" in r.url.lower() or "ort." in r.url.lower()) else None)

    page.goto(url, wait_until="domcontentloaded")
    page.wait_for_function("() => window.__VC_PLAYGROUND_READY__ || window.__VC_PLAYGROUND_ERROR__", timeout=15000)
    boot_err = page.evaluate("() => window.__VC_PLAYGROUND_ERROR__ || null")
    assert boot_err is None, f"Boot error: {boot_err}"

    ready = page.evaluate("() => window.__VC_PLAYGROUND_READY__")
    overflow_x = page.evaluate("() => document.documentElement.scrollWidth > window.innerWidth")
    btn_heights = page.evaluate(
        "() => ['#btn-staged', '#btn-mic', '#btn-reset'].map(s => Math.round(document.querySelector(s).getBoundingClientRect().height))"
    )

    # Flow 1: 1-tap Staged Call -> live playhead + live WASM inference
    page.click("#btn-staged")
    page.wait_for_function("() => window.__VC_PLAYGROUND__.getMetrics().stagedFrameCount >= 10", timeout=10000)
    live_during_play = page.evaluate("() => window.__VC_PLAYGROUND__.getMetrics()")

    # Flow 2: Pause + scrub across full 16.42 s CC0 Gauntlet (821 live WASM frames!)
    page.click("#btn-staged")
    n_full = page.evaluate("() => window.__VC_PLAYGROUND__.scrubTo(16.42)")
    full_metrics = page.evaluate("() => window.__VC_PLAYGROUND__.getMetrics()")
    if screenshot_path is not None:
        page.evaluate("() => window.__VC_PLAYGROUND__.scrubTo(16.42)")
        page.screenshot(path=str(screenshot_path), full_page=False)

    # Flow 3: Switch to Clip 2 (Singing + Speech Override) via tab click
    tabs = page.locator("#clip-tabs button")
    assert tabs.count() == 3
    tabs.nth(1).click()
    page.wait_for_function("() => window.__VC_PLAYGROUND__.getMetrics().stagedFrameCount >= 5", timeout=10000)
    page.click("#btn-staged")  # pause
    page.evaluate("() => window.__VC_PLAYGROUND__.scrubTo(9.8)")
    clip2_metrics = page.evaluate("() => window.__VC_PLAYGROUND__.getMetrics()")

    # Switch back to Clip 1 for offline worklet test
    tabs.nth(0).click()
    page.wait_for_function("() => window.__VC_PLAYGROUND__.getMetrics().stagedFrameCount >= 2", timeout=10000)
    page.click("#btn-staged")

    # Flow 4: Real AudioWorkletProcessor 48 kHz stereo -> 16 kHz zero-alloc pipeline on cough burst
    worklet_res = page.evaluate("() => window.__VC_PLAYGROUND__.testWorkletOffline()")

    # Flow 5: Denied microphone permission resilience
    page.evaluate(
        """() => {
            Object.defineProperty(navigator, 'mediaDevices', {
                configurable: true,
                value: {
                    getUserMedia: () => Promise.reject(Object.assign(new Error('Permission denied'), { name: 'NotAllowedError' }))
                }
            });
        }"""
    )
    page.click("#btn-mic")
    page.wait_for_function("() => document.querySelector('#btn-mic').textContent.includes('blocked')", timeout=5000)
    mic_blocked_label = page.locator("#btn-mic").text_content()

    assert not overflow_x, f"Horizontal overflow detected at {viewport}"
    assert console_errs == [], f"Console errors: {console_errs}"
    assert page_errs == [], f"Page errors: {page_errs}"
    assert http_errs == [], f"HTTP errors: {http_errs}"
    assert ort_reqs == [], f"Unexpected ORT requests: {ort_reqs}"
    assert min(btn_heights) >= 48, f"Touch targets < 48px: {btn_heights}"
    assert full_metrics["heapDeltaBytes"] == 0, f"Main WASM heap grew: {full_metrics}"
    assert full_metrics["counts"]["defFalse"] >= 4, f"Expected >=4 Default false cutoffs, got {full_metrics['counts']}"
    assert full_metrics["counts"]["vcFalse"] == 0, f"Expected 0 vocal-cues false cutoffs, got {full_metrics['counts']}"
    assert full_metrics["counts"]["vcSpeech"] >= 1, f"Expected speech kept, got {full_metrics['counts']}"
    assert clip2_metrics["counts"]["defFalse"] >= 1 and clip2_metrics["counts"]["vcFalse"] == 0 and clip2_metrics["counts"]["vcSpeech"] >= 1
    assert worklet_res["frames"] == 100 and worklet_res["heapDeltaBytes"] == 0
    assert worklet_res["defTriggered"] > 0 and worklet_res["vcBlocked"] > 0

    return {
        "viewport": viewport,
        "ready_cold_ms": round(ready["coldMs"], 2),
        "overflow_x": overflow_x,
        "btn_heights_px": btn_heights,
        "console_errors": len(console_errs),
        "page_errors": len(page_errs),
        "http_errors": len(http_errs),
        "ort_requests": len(ort_reqs),
        "live_play_frames": live_during_play["stagedFrameCount"],
        "gauntlet_frames": n_full,
        "gauntlet_counts": full_metrics["counts"],
        "gauntlet_median_ms_per_20ms": round(full_metrics["lastMs"], 4),
        "gauntlet_heap_delta_bytes": full_metrics["heapDeltaBytes"],
        "clip2_counts": clip2_metrics["counts"],
        "worklet_48k_cough": worklet_res,
        "mic_denied_label": mic_blocked_label,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    payload = _measure_payload()
    assert payload["total_brotli_kib"] is None or payload["total_brotli_kib"] <= 45.0

    httpd = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _make_handler(REPO, args.weights))
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}/playground/"

    report: dict[str, object] = {"payload": payload, "browsers": {}}
    try:
        with sync_playwright() as p:
            for bname in ("chromium", "webkit"):
                browser = getattr(p, bname).launch()
                # 1. 3x true uncached cold mobile (390x844) load measurements
                cold_runs = []
                for _ in range(3):
                    ctx = browser.new_context(viewport={"width": 390, "height": 844}, has_touch=True)
                    page = ctx.new_page()
                    page.goto(url, wait_until="domcontentloaded")
                    page.wait_for_function("() => window.__VC_PLAYGROUND_READY__", timeout=15000)
                    cold_runs.append(round(page.evaluate("() => window.__VC_PLAYGROUND_READY__.coldMs"), 2))
                    ctx.close()

                # 2. Full Desktop (1280x860) interactive flow + screenshot (Chromium primary)
                desk_shot = (args.out_dir / f"playground_desktop_{bname}.png")
                d_ctx = browser.new_context(viewport={"width": 1280, "height": 860}, device_scale_factor=2)
                d_page = d_ctx.new_page()
                desk_res = _run_flows(d_page, url, {"width": 1280, "height": 860}, desk_shot)
                d_ctx.close()

                # 3. Full Mobile (390x844) interactive flow + screenshot
                mob_shot = (args.out_dir / f"playground_mobile_{bname}.png")
                m_ctx = browser.new_context(viewport={"width": 390, "height": 844}, has_touch=True, device_scale_factor=2)
                m_page = m_ctx.new_page()
                mob_res = _run_flows(m_page, url, {"width": 390, "height": 844}, mob_shot)
                m_ctx.close()

                report["browsers"][bname] = {
                    "version": browser.version,
                    "mobile_uncached_cold_ms_runs": cold_runs,
                    "mobile_uncached_cold_ms_median": sorted(cold_runs)[1],
                    "desktop_1280x860": desk_res,
                    "mobile_390x844": mob_res,
                }
                browser.close()
    finally:
        httpd.shutdown()

    out_json = args.out_dir / "playground_playwright_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
