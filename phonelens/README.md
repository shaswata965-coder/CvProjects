# PhoneLens

Point a camera at a phone and PhoneLens tells you its **maker, model and release year**. Beside the
live feed, a panel shows **what the vision transformer is doing, frame by frame**: how the crop is cut
into tokens, where each of its 12 layers looks, what its read-out heads attend to, at which depth the
answer appears, and which parts of the phone the decision rests on. All of it comes from the model's
real intermediate values.

Everything runs in the browser. Frames never leave the device, unless you choose to
[share the scan live](#share-live-to-another-screen) with another screen.

```
camera ─► EfficientDet-Lite0 ─► square crop ─► SigLIP2 B/16 (open weights) ─────────► 768-d embedding ─► cosine vs 275 phones ─► maker / model / year
           finds the phone       256×256 =      12 layers × 12 heads, exported              + 17 maker prompts
                                 16×16 patches  with attention, logit lens, token norms     + "back or screen?" checks
```

## The model: SigLIP2 B/16, open weights

[SigLIP2](https://huggingface.co/google/siglip2-base-patch16-256) (Google, **Apache-2.0**) is a
vision-language model: it maps images and text into the same space, so a photo can be matched with
descriptions like *"a photo of the back of the OPPO Find X6 Pro"* without any phone-specific training.

`scripts/export_model.py` exports its vision tower to ONNX **with extra outputs** for the UI:
attention per layer, attention of every read-out head, attention rollout, a per-layer *logit lens*
(each layer's state through the final read-out), and token norms. Weights are int8 weight-only
(`MatMulNBits`, block 32): **114 MB**, with embeddings matching fp32 at cosine similarity 0.9999. The
file is split into parts under 25 MB so any static host can serve it.

It runs with ONNX Runtime Web on **WebGPU** when available, otherwise on **multi-threaded WebAssembly**.
Threads need cross-origin isolation: `vercel.json` sets the headers, and `public/coi.js` provides it
on GitHub Pages.

### Why not the earlier model? The benchmark

We tested 9 open models zero-shot on **1,217 real marketplace photos** of phones from 15 makers
(OPPO, vivo, realme, OnePlus, Xiaomi/Redmi/POCO, Huawei, Honor, Tecno, Infinix, Samsung, Motorola,
Apple, Google, Nothing, Sony). The photos are from the
[lalafo.kg phones dataset](https://huggingface.co/datasets/aiacademy-kg/lalafo-kg-phones), used for
evaluation only and not redistributed. Below: maker accuracy on the 731 photos that show the back of
the phone, which is what the app asks for.

| Model | Licence | Maker, whole photo | Maker, cropped like the app | Per listing (2 photos) | Exact model, top-5 |
|---|---|---:|---:|---:|---:|
| MobileCLIP-S0 (previous version) | Apple research | 38% | 51% | 55% | 21% |
| TinyCLIP 61M/32 | MIT | 41% | — | — | 26%¹ |
| OpenAI CLIP B/16 | MIT | 43% | — | — | 13%¹ |
| LAION CLIP B/32 | MIT | 48% | — | — | 27%¹ |
| SigLIP B/16-224 | Apache-2.0 | 67% | 72% | 75% | 55% |
| SigLIP2 B/32-256 | Apache-2.0 | 54% | — | — | 54%¹ |
| **SigLIP2 B/16-256 (used)** | Apache-2.0 | 68%² | **77%** | **82%** | **66%** |

¹ whole photo. ² the 224-pixel version. Exact-model scores count only photos whose model is in the catalogue (215).
The used model's row includes the app's maker weighting (about +1 point); the other rows weight both maker routes equally.

**Per maker** (SigLIP2 B/16-256, cropped, back visible):

| ≥ 85% | 75–85% | 65–75% | ≤ 60% |
|---|---|---|---|
| Apple 95%, Samsung 92%, Google 87% (Sony 94%, Motorola 100%: < 20 photos each) | realme 84%, Xiaomi 84%, Honor 78%, OnePlus 77% | OPPO 70%, Huawei 69%, vivo 67% | Tecno 52%, Infinix 50% (Nothing 61%: < 20 photos) |

**How reliable is it?** Apple, Samsung, Google, Xiaomi and realme are recognised reliably. OPPO, vivo
and Huawei are right about two-thirds of the time from a single photo. Tecno and Infinix are about a
coin flip. Combining views helps: per listing (two photos) the maker is right 82% of the time, and the
live app averages many frames. Exact models are much harder. The right one is in the top 5 about
two-thirds of the time, but siblings (Pro vs Pro Max, A54 vs A55) often look identical. Phones newer
than the model's training data are matched only through their visual description.

## Train on live examples

Below the live view, **Train on live examples** lets you teach PhoneLens a phone from your own photos. It
can be a phone in the catalogue it keeps getting wrong, or one it has never heard of ("Grandma's vivo").

1. **Capture.** Name the phone, then use *Capture* or *Burst × 8* while turning it a little, or *Add last
   views*. *Not this phone* captures counter-examples (another phone, the table, your hand). Each capture
   is the same square crop the live view uses, encoded by the frozen model together with a mirrored copy
   as augmentation.
2. **Train.** For every phone, a logistic-regression head, `P(phone) = σ(w·e + b)` (768 weights + 1
   bias), is trained with Adam for 200 steps in the browser. Its negatives are your other phones, your
   counter-examples, and 275 *synthetic other phones*: the catalogue's text prototypes shifted across
   the image/text modality gap (`t − mean(t) + mean(image)`). The image mean is a single vector averaged
   from 56 Creative Commons phone photos (Wikimedia Commons); no photos ship with the app. A held-out
   check leaves each photo out in turn, retrains, and tests on it.
3. **Recognise.** Trained phones are checked first. A head that is more than 80% sure (averaged over
   frames) decides; otherwise the zero-shot model does. Everything is stored on the device.

The *How the training works* panels show it live: each photo as its 768 numbers, the loss falling step by
step, a 2-D map (PCA) of your photos among the synthetic other phones with the classifier's boundary
moving as it trains, and, for the current frame, `w·e + b → σ → 80% threshold` with the largest terms of
`w·e`.

**How well does it work?** Simulated on the benchmark photos with the strictest case, one photo of a
phone to train and a different photo of the same phone to test, the head recognised the same phone 41%
of the time, versus 24% for the nearest-neighbour cache it replaces. It wrongly matched 0.08% of 1,200
photos of other makers' phones. Live captures from several angles in the same light do much better than
that single photo. Other units of the same model are matched about 20% of the time (usually what you
want).

## Share live to another screen

**Share live** (top right) shows what the phone is scanning on another screen, such as a laptop, TV or tablet,
as it happens: the camera with its tracking box and label, the maker / model / year card, and the whole
*Inside the model* panel, rendered from the phone's real values. A big screen is where that panel has room.
The two devices **don't need to be on the same network**: the other screen can be anywhere with internet.

1. On the phone: **Share live → Start sharing**. It shows a QR code, a link and a 6-character code (`K7M-4QX`).
2. On the other screen: scan the QR code or open the link, or open PhoneLens there and choose **Watch it on this
   screen** and type the code. The watching screen downloads nothing heavy: only the ≈ 1 MB phone catalogue, which it
   needs to draw the match map and the logit lens. The phone runs the models.
3. From the other screen you can **freeze** the frame, switch **Auto-detect / Centre square**, and **flip** the
   phone's camera. The phone shows who did it. Up to **4 screens** can watch at once. The phone lists them and can
   remove one, make a **new code** (the old link stops working), or **stop sharing**.

**How it travels.** Phone and screen connect with WebRTC, peer to peer and encrypted:

```
phone ──camera track (WebRTC video, ≤ 2.5 Mbit/s per screen)──────────────────────────► screen <video>
      ──data channel: every scanner event (detections, crop, score + internals, evidence)─► same views, replayed
      ◄─data channel: freeze / resume / mode / flip──────────────────────────────────────
         pairing only: the free PeerJS server (0.peerjs.com) passes the connection handshake
```

**Different networks.** WebRTC first tries a direct path: on the same network, or across the internet once
STUN (Google, Cloudflare) has told each device its public address. That works between many networks, but mobile
data (carrier-grade NAT) and strict firewalls often block it; then only a **TURN relay** can connect the devices,
forwarding the stream still end-to-end encrypted (the relay sees only encrypted packets). One device reaching the
relay is enough. The phone's list of screens and the watching screen's badge say which route is in use: *direct*
or *via relay*.

**A relay needs an account.** There is no dependable free relay without one: PeerJS's own (`*.turn.peerjs.com`)
no longer exist, and Metered's public "Open Relay" no longer answers (checked: no TLS handshake on 443, no answer on
80, while Cloudflare's relay answered through the same path). Without a relay, sharing works on the same network
and across networks that allow a direct path, and the share dialog warns: *No relay server is set up for this
site*. Set one up in the **Vercel project → Settings → Environment Variables**, then redeploy. `api/turn.js`
hands short-lived credentials to the app; keys stay on the server:

| Relay | Environment variables | Free allowance |
|---|---|---|
| **Cloudflare TURN** (recommended): dashboard → *Realtime → TURN Server* → create a TURN key (a *Serverless SFU* app's App ID / Secret won't work) | `CLOUDFLARE_TURN_KEY_ID`, `CLOUDFLARE_TURN_KEY_API_TOKEN` | 1,000 GB a month, then $0.05/GB |
| Metered: free account → TURN credentials | `METERED_TURN_APP` (the `<app>` in `<app>.metered.live`), `METERED_TURN_API_KEY` | 20 GB a month |
| Any TURN server with fixed credentials (your coturn, ExpressTURN, …) | `TURN_URLS` (comma-separated `turn:`/`turns:` URLs), `TURN_USERNAME`, `TURN_CREDENTIAL` | — |

Static hosting (GitHub Pages) has no `api/turn`; there, build with `VITE_TURN_CREDENTIALS_URL` (the Pages workflow
takes it from the repository variable `TURN_CREDENTIALS_URL`; e.g. Metered's
`https://<app>.metered.live/api/v1/turn/credentials?apiKey=…`, returning `RTCIceServer[]` or `{ iceServers }`),
`VITE_TURN_URLS` + `VITE_TURN_SECRET` (your coturn with `use-auth-secret`; the secret ends up in the page), or a
fixed `VITE_ICE_SERVERS='[…]'` list (replaces everything, STUN included).

**Checking it.** When sharing starts, the phone tests whether it can get an address on the relay and the share
dialog says *Relay ready (Cloudflare)*, *can't reach the relay server*, *set up but not working* with the reason (for
example Cloudflare not knowing the key: an SFU App ID instead of a TURN key ID), or *No relay server is set up*.
Changed environment variables take effect only after a redeploy. Values are trimmed, so pasted spaces don't matter. A watching
screen shows each step (*Reaching the pairing server*, *Looking for the phone*, *Found the phone. Connecting…*) and,
if two devices find each other but can't connect, why: no relay set up, relay unreachable, or both routes failed.
Add `?relay=1` to the phone's or the screen's address to force the relay route, the way two devices behind
blocking networks connect, and test cross-network sharing from one network. (Tested with a local coturn behind the
real `api/turn.js`: relay-only video, panel and controls; the no-relay and wrong-credentials cases report the
right reason.)

- Each analysed frame is ≈ 65 KB: the score with the transformer's internals (attention per layer and head,
  rollout, logit-lens states and token norms, sent as float16 to halve them) plus the crop as JPEG. That is up to
  ≈ 0.6 MB/s on a fast phone (≈ 9 frames/s), much less on slower ones. A screen that falls behind skips frames
  rather than lagging. Messages are cut into 16 KB pieces, which every browser's data channel accepts.
- Photos and video files are shared too (through a canvas copy of them). Switching camera or source swaps the
  video track without reconnecting.
- Trained phones go along: the screen receives each trained phone's classifier weights, so its logit lens shows
  them layer by layer.
- If the phone reloads, it keeps sharing under the same code and screens reconnect by themselves. A screen
  that disappears without closing (tab killed, network gone) is dropped after ≈ 15 s, which frees its place.
- Text from the other device (for example a trained phone's name) can never become HTML on the watching screen.

**Privacy.** Nothing is sent until you press *Start sharing*. While sharing, the *On-device* badge is replaced by
the sharing button, and the camera's tools show a counter of the screens watching. Anyone with the code or link
can watch until you stop, from any network. Pairing goes through the free [PeerJS](https://peerjs.com) cloud
server; it sees the connection handshake and the code, not the video or the results. A relay, when one is needed,
forwards only encrypted packets.

**Your own pairing server** (optional, at build time): `VITE_PEER_SERVER=https://peer.example.com:443/myapp`
points pairing at your own [PeerServer](https://github.com/peers/peerjs-server).

## How it works (and what the panel shows)

| # | Stage | What happens | Live in the panel |
|---|---|---|---|
| 1 | Capture | camera (rear by default), or a photo / video file | raw frame |
| 2 | Detect | MediaPipe EfficientDet-Lite0 (COCO) finds the phone; "remote" counts too. If it finds nothing for ~1 s, the model looks at the centre and the zero-shot *phone in view?* check decides. | all boxes and scores |
| 3 | Tokens | square crop → 256×256 → normalised → 16×16 patches of 16×16 px | the crop cut into patches; patches unrolled into their 768 numbers in turn |
| 4 | Attention by layer | 12 transformer layers | how much attention every patch receives in each layer, plus the rollout through all layers (auto-plays; hover or tap to hold) |
| 5 | Read-out heads | SigLIP's attention-pooling head gathers the image into one vector | the attention map of each of its 12 heads |
| 6 | Depth | logit lens: each layer's state through the final read-out, then matched | P(final phone) and P(final maker) layer by layer; token norms (layers × patches) |
| 7 | Embedding | 768-d, L2-normalised | heat grid; latency; frame-to-frame cosine |
| 8 | Match | cosine against 275 phone prototypes and 17 maker prototypes (text tower, precomputed) | t-SNE map with the probability mass; all cosines ranked with their softmax |
| 9 | Decide | your trained phones first (80% gate); otherwise maker = (sum over its phones)^½ × (direct maker prompts), phones re-weighted to agree; running average over frames | your trained phones, gates, both maker routes, top 5, year distribution, confidence over time |
| 10 | Evidence | occlusion test: tiles greyed out in turn, drop in log-probability (4×4 on fast devices, 3×3 on slow), between live frames | green/purple attribution grid |

## Run it

```bash
cd phonelens
npm install
npm run dev          # http://localhost:5173 — camera works on localhost
```

**On a phone** the camera needs HTTPS:

- `npm run dev:https` serves over HTTPS on your LAN (self-signed; accept the warning) → open the printed `https://192.168.x.x:5173`.
- Or deploy (see below). No phone handy? **Use a photo or video** runs the same pipeline on a file.

Debug overrides: `?device=wasm|webgpu`, `?threads=N`, `?detector=cpu|gpu`. <kbd>Space</kbd> freezes a frame.

### Models are downloaded once, with your permission

On the first visit PhoneLens **asks before downloading anything heavy**: a dialog lists what it needs
(the 114 MB vision model plus ≈ 18 MB of phone detector and runtimes) and nothing is fetched until you
agree. *Start camera* and *Use a photo* ask too, if you said "Not now".

After that everything stays **on the device**:

- the vision model goes into Cache Storage, and the browser is asked to protect it from automatic
  clean-up (`navigator.storage.persist()`);
- a service worker (`public/sw.js`) keeps the detector, WebAssembly runtimes and app files, serving them
  without network requests;
- the fastest backend (WebGPU or WASM) is remembered, so later starts skip the benchmark.

Later visits download nothing and work offline. In a three-visit test, the second visit made no network
requests for models or runtimes, and the third, with the network switched off, still recognised a photo.
The start screen shows what is stored, with a **Remove** link. When the model is updated, the old version
is deleted automatically. The runtime lives under a versioned path (`ort/<version>/`), so a library
upgrade never mixes old and new files.

## Deploy

It's a static site (`npm run build` → `dist/`).

- **Vercel:** import the repository. The root `vercel.json` builds `phonelens/` and sets the
  cross-origin-isolation headers. Nothing to configure.
- **GitHub Pages:** *Settings → Pages → Source: GitHub Actions*; `.github/workflows/phonelens-pages.yml`
  deploys on every push to `main`. The first load reloads once while the service worker enables isolation.

## Re-export the model, edit the catalogue, re-run the benchmark

```bash
python -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r scripts/requirements.txt

python scripts/export_model.py google/siglip2-base-patch16-256 siglip2-b16-256 "SigLIP2 B/16"   # → public/models/
python scripts/build_prototypes.py google/siglip2-base-patch16-256 siglip2-b16-256 [--reference-photos DIR]  # → public/embeddings/
python scripts/benchmark.py manifest.json google/siglip2-base-patch16-256 [other models…]
```

`catalog/phones.json` holds the phones (`brand`, `model`, `year`, `look`), the direct maker prompts
and the zero-shot gates. Rebuild the prototypes after editing it. Any CLIP or SigLIP checkpoint on
Hugging Face works with these scripts; point `MODEL_ID` in `src/main.ts` at the new folder.

## Project layout

```
phonelens/
  catalog/phones.json        phones, maker prompts, gates (source of truth)
  scripts/                   export_model.py · build_prototypes.py · benchmark.py (Python, offline)
  public/models/             SigLIP2 ONNX parts + model.json; EfficientDet-Lite0
  public/embeddings/         text prototypes (.bin) + metadata and t-SNE layout (.json)
  public/sw.js               service worker: keeps models/runtimes on the device, offline start, cross-origin isolation
  public/coi.js              registers it (and reloads once where isolation needs the worker)
  src/lib/                   camera, detector, ONNX worker, preprocessing, classifier, trainer, scanner loop
  src/viz/                   camera overlay, pipeline strip, "inside the model" cards, training studio
  src/ui/                    result card (shared by the phone and the watching screen)
  src/share/                 live share: wire protocol, phone side (host), screen side (viewer), relays (ice.ts), dialogs, QR code
  api/turn.js                Vercel function: relay (TURN) credentials for the live share (Cloudflare, Metered or any TURN server)
```

## Credits & licences

- [SigLIP2](https://huggingface.co/google/siglip2-base-patch16-256), Google — Apache-2.0.
- [EfficientDet-Lite0](https://ai.google.dev/edge/mediapipe/solutions/vision/object_detector) via MediaPipe Tasks — Apache-2.0.
- [ONNX Runtime Web](https://onnxruntime.ai) — MIT. Plus Jakarta Sans & JetBrains Mono — SIL OFL.
- [PeerJS](https://peerjs.com) (live share) and [qrcode-generator](https://github.com/kazuhikoarase/qrcode-generator) — MIT.
- Benchmark photos: [aiacademy-kg/lalafo-kg-phones](https://huggingface.co/datasets/aiacademy-kg/lalafo-kg-phones) (evaluation only, not included).
- App code: MIT.
