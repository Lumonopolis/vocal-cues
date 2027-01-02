# Zero-ORT Browser Playground (`vocal-cues`)

Static live-mic and staged-call playground powered directly by `vocal_cues_kernel.wasm` (`34.4 KiB` raw / `13.7 KiB` gzip, zero `onnxruntime-web`, zero server calls) and `1.15 MiB` `Q4Q8` default weights (`vocal_cues_v02_q4q8.vcbin`).

## Local Preview

Export weights once (`native/export_vcbin.py --ckpt /path/to/vocal_cues_v02_best.pt --out-dir native/weights`) and serve the repo root:

```bash
python3 -m http.server 8000
# Open http://localhost:8000/playground/
```

Pass `?weights=/url/to/vocal_cues_v02_q4q8.vcbin` to load weights from a custom URL or Hugging Face Hub mirror.
