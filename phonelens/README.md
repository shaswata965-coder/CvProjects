# PhoneLens

Point a camera at a phone and PhoneLens tells you its **maker, model and release year**. Beside the
live feed, a panel shows **what the model is doing, frame by frame**, drawn from the pipeline's
actual intermediate values.

Everything runs in the browser. Frames never leave the device.

```
camera ──► EfficientDet-Lite0 ──► square crop ──► MobileCLIP-S0 ──► cosine vs 156 ──► softmax ──► maker / model / year
 frame      "where's the phone?"    256×256 tensor   image tower       text prototypes    + running
                                                     → 512-d vector                       average
```

## How it works

| # | Stage | What happens | What the panel shows (live) |
|---|-------|--------------|------------------------------|
| 1 | **Capture** | `getUserMedia` (rear camera by default) | the raw frame, resolution, rate |
| 2 | **Detect** | MediaPipe **EfficientDet-Lite0** (COCO) finds the phone. COCO detectors often call a hand-held phone a “remote”, so both labels count. | every box the detector returned, with scores and latency |
| 3 | **Crop → tensor** | A square crop around the phone, resized to 256×256 and scaled to 0‥1. This is exactly MobileCLIP's input. | the actual tensor as an image, RGB histograms, mean/std |
| 4 | **Encode** | **MobileCLIP-S0** image tower (Apple, ~11 M params, fp16, 23 MB) in a Web Worker on **WebGPU**, falling back to **WASM** | the 512-d embedding as a heat-grid, latency, frame-to-frame cosine |
| 5 | **Match** | Cosine similarity against 156 *text prototypes*, one per phone, precomputed with MobileCLIP's text tower from prompts like “a photo of the back of the Google Pixel 7 Pro” and a short visual description | t-SNE map of all prototypes with the probability mass moving over it, and every cosine ranked next to its softmax |
| 6 | **Decide** | `softmax(100 · cos)` and an exponential running average across frames. Maker and year are **marginals** (summed over models), so each gets its own honest confidence. Two zero-shot checks reuse the same embedding: *phone in view?* and *back or screen?* | top-5 with cosine and probability (bar = averaged, tick = this frame), maker and year distributions, confidence over time |
| 7 | **Evidence** | Occlusion test: the crop is re-encoded with each of 16 tiles greyed out in turn. The drop in log P(answer) shows which regions the decision rests on. These passes are interleaved with live ones. | the crop with a green/purple attribution grid, filling in as passes complete |

The pipeline strip above the cards sends a packet along each edge whenever real work happens, timed by
the measured latencies. Detector packets (purple) and encoder packets (green) flow at their true rates.

### Teaching

Zero-shot recognition of exact phone models is hard (see *Accuracy* below). If a guess is wrong, tap
**Wrong? Teach it** and pick the right phone. The last few embeddings of that phone are stored in
`localStorage` and used as a nearest-neighbour cache next to the text prototypes (Tip-Adapter style:
`+α·exp(-β(1−cos))` logits). The phone you showed it is then recognised reliably on that device. The
Decide card marks boosted entries with `+x.x`.

## Run it

```bash
cd phonelens
npm install
npm run dev          # http://localhost:5173 — camera works on localhost
```

**On a phone:** browsers only allow the camera on secure origins.

- `npm run dev:https` serves the app over HTTPS on your LAN (self-signed certificate; accept the warning).
  Open the printed `https://192.168.x.x:5173` on the phone.
- Or deploy the static build (`npm run build` → `dist/`) to any HTTPS host. The repo includes a
  GitHub Pages workflow (`.github/workflows/phonelens-pages.yml`). Enable *Settings → Pages → Source:
  GitHub Actions* and push to `main`.

No phone handy? **Use a photo or video** runs the same pipeline on a file.

Debug overrides: `?device=wasm|webgpu` (encoder backend) and `?detector=cpu|gpu`. By default both
benchmark themselves and pick the faster path. Press <kbd>Space</kbd> to freeze a frame and inspect the panel.

The first visit downloads about 30 MB of model weights (from Hugging Face and Google's model storage) plus the WebAssembly runtimes.
The browser caches them after that.

## Accuracy, honestly

MobileCLIP learned phone names from web captions, so:

- **Maker** is usually right: 8/12 on a small, messy set of Wikimedia photos (`npm run eval`).
- **Exact model** is much harder: 1/12 top-1 and 3/12 top-5 on the same photos. Siblings like the
  iPhone 14 Pro and 14 Pro Max look the same on camera, and phones newer than the model's training
  data (roughly 2023 onwards) are only recognisable through the visual descriptions in the catalogue.
- **Year** comes from the catalogue entry of the predicted model. Its confidence is the probability
  mass summed over all phones from that year.
- The **back** of a phone is far more informative than the screen. The app detects the screen side and
  asks you to turn the phone over.

The UI reports each field's own confidence instead of hiding uncertainty, and *teaching* fixes misses
for phones you care about.

## Customise the catalogue

`catalog/phones.json` lists every phone (`brand`, `model`, `year`, `look`) plus the zero-shot gates.
After editing it, rebuild the prototypes:

```bash
npm run embeddings   # downloads the text tower once (~170 MB), writes public/embeddings/*
npm run eval -- path/to/photos   # files named <class-id>_N.jpg are scored
```

## Project layout

```
phonelens/
  catalog/phones.json          phones + gate prompts (source of truth)
  scripts/build-embeddings.mjs text tower → prototypes (.bin) + metadata/t-SNE layout (.json)
  scripts/eval.mjs             offline accuracy check on still images
  public/embeddings/           generated prototypes shipped with the app
  src/lib/                     camera, detector, encoder worker, preprocessing, classifier, scanner loop
  src/viz/                     camera overlay, pipeline strip, "inside the model" cards
```

## Credits & licences

- [MobileCLIP](https://github.com/apple/ml-mobileclip) by Apple (ONNX export `Xenova/mobileclip_s0`). The weights
  are under Apple's own model licence; check it before any commercial use.
- [EfficientDet-Lite0](https://ai.google.dev/edge/mediapipe/solutions/vision/object_detector) via MediaPipe Tasks (Apache-2.0).
- [Transformers.js](https://github.com/huggingface/transformers.js) / ONNX Runtime Web.
- App code: MIT.
