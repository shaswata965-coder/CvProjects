#!/usr/bin/env python3
"""Text prototypes the browser compares camera crops against.

For every phone in catalog/phones.json we write a few prompts (its name, "the back
of …", and a short visual description), run them through the *text* tower,
L2-normalise, average and re-normalise (prompt ensembling). Same for the direct
maker prompts and the yes/no gates. The browser then only needs the image tower.

Also lays the phone prototypes out in 2-D (t-SNE + de-overlap) for the map.

It also stores `imageMean`, the average image embedding of a set of reference
phone photos. The in-browser trainer uses it to synthesise "other phone"
negatives: each text prototype shifted across the image/text modality gap
(t − mean(t) + mean(image)). The shipped value is the mean of 56 Creative
Commons phone photos from Wikimedia Commons; no photos or per-photo
embeddings are included in the app.

usage: python scripts/build_prototypes.py google/siglip2-base-patch16-256 siglip2-b16-256 [--reference-photos DIR ...]
"""
import json, sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import BRANDS, CATALOG, PHONES, ROOT, brand_prompts, phone_prompts  # noqa: E402
from model_io import VLModel  # noqa: E402


def layout(P, seed=7):
    from sklearn.manifold import TSNE

    Y = TSNE(n_components=2, perplexity=12, metric="cosine", init="pca", random_state=seed).fit_transform(P)
    lo, hi = np.percentile(Y, 2, axis=0), np.percentile(Y, 98, axis=0)
    Y = np.clip(0.05 + 0.9 * (Y - lo) / (hi - lo), 0.04, 0.96)
    # nudge apart points that would overlap on screen
    for _ in range(300):
        d = Y[None] - Y[:, None]
        dist = np.linalg.norm(d, axis=-1) + np.eye(len(Y))
        push = np.clip(0.035 - dist, 0, None) / 2
        np.fill_diagonal(push, 0)
        Y -= (d / dist[..., None] * push[..., None]).sum(1)
        Y = np.clip(Y, 0.04, 0.96)
    return Y


def image_mean(m, dirs, previous):
    from PIL import Image

    files = sorted(f for d in dirs for f in Path(d).iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
    if not files:
        return previous  # keep the value already shipped
    ims = []
    for f in files:
        try:
            ims.append(Image.open(f).convert("RGB"))
        except OSError:
            pass
    E = np.concatenate([m.images(ims[i:i + 8]) for i in range(0, len(ims), 8)])
    print(f"image mean from {len(E)} reference photos")
    return [round(float(v), 6) for v in E.mean(0)]


def main(hf_name, model_id, reference_dirs=()):
    m = VLModel(hf_name)
    ids = [p["id"] for p in PHONES]
    assert len(set(ids)) == len(ids), "duplicate phone ids in catalogue"
    rows = [m.prototype(phone_prompts(p)) for p in PHONES]
    gate_meta, row = [], len(rows)
    for g in CATALOG["gates"]:
        opts = []
        for o in g["options"]:
            rows.append(m.prototype(o["prompts"]))
            opts.append(dict(id=o["id"], label=o["label"], row=row))
            row += 1
        gate_meta.append(dict(id=g["id"], question=g["question"], options=opts))
    brand_meta = []
    for b in BRANDS:
        rows.append(m.prototype(brand_prompts(b)))
        brand_meta.append(dict(name=b, row=row))
        row += 1
    W = np.stack(rows).astype(np.float32)
    xy = layout(W[: len(PHONES)])

    out = ROOT / "public" / "embeddings"
    out.mkdir(parents=True, exist_ok=True)
    old = out / f"{model_id}.json"
    previous = json.loads(old.read_text()).get("imageMean") if old.exists() else None
    (out / f"{model_id}.bin").write_bytes(W.tobytes())
    meta = dict(
        model=model_id, source=hf_name, dims=int(W.shape[1]), logitScale=m.scale, logitBias=m.bias,
        generated=str(date.today()), templates=phone_prompts(dict(brand="{brand}", model="{model}", look="{look}")),
        rows=int(W.shape[0]),
        classes=[dict(id=p["id"], brand=p["brand"], model=p["model"], year=p["year"], look=p["look"],
                      xy=[round(float(v), 4) for v in xy[i]]) for i, p in enumerate(PHONES)],
        gates=gate_meta, brands=brand_meta,
        imageMean=image_mean(m, reference_dirs, previous),
    )
    (out / f"{model_id}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(f"{len(PHONES)} phones, {len(BRANDS)} makers, {sum(len(g['options']) for g in gate_meta)} gate options → {out}/{model_id}.*")


if __name__ == "__main__":
    args = sys.argv[1:]
    refs = args[args.index("--reference-photos") + 1:] if "--reference-photos" in args else []
    main(args[0], args[1], refs)
