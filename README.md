# CV Projects

| Project | What it is |
|---------|------------|
| [**PhoneLens**](phonelens/) | Live, on-device phone recognition (maker, model, year) from a camera feed, with a real-time view of the vision transformer's internals: attention per layer, read-out heads, a logit lens and an occlusion test. Open-weights SigLIP2 B/16 + EfficientDet-Lite0, running in the browser. **Share live** streams the camera, the result and the model's internals to up to 4 other screens on any network (WebRTC, with a TURN relay when needed). |

## Hosting

PhoneLens is a static site; phones only allow the camera on HTTPS pages, which both of these provide.

- **Vercel** — import this repository; `vercel.json` at the root builds `phonelens/` and sets the
  cross-origin-isolation headers (multi-threaded WebAssembly). No settings needed. For sharing between networks
  that block a direct connection (often mobile data), set a relay: `CLOUDFLARE_TURN_KEY_ID` and
  `CLOUDFLARE_TURN_KEY_API_TOKEN` (or a Metered / TURN server alternative, see
  [PhoneLens → Share live](phonelens/README.md#share-live-to-another-screen)).
- **GitHub Pages** — *Settings → Pages → Source: GitHub Actions*. The workflow in
  `.github/workflows/phonelens-pages.yml` builds and deploys on every push to `main`.
