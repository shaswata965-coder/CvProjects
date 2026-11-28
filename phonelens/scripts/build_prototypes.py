#!/usr/bin/env python3
"""Text prototypes the browser compares camera crops against.

For every phone in catalog/phones.json we write a few prompts (its name, "the back
of …", and a short visual description), run them through the *text* tower,
L2-normalise, average and re-normalise (prompt ensembling). Same for the direct
maker prompts and the yes/no gates. The browser then only needs the image tower.

Also lays the phone prototypes out in 2-D (t-SNE + de-overlap) for the map.

usage: python scripts/build_prototypes.py google/siglip-base-patch16-224 siglip-b16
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


def main(hf_name, model_id):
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
    (out / f"{model_id}.bin").write_bytes(W.tobytes())
    meta = dict(
        model=model_id, source=hf_name, dims=int(W.shape[1]), logitScale=m.scale, logitBias=m.bias,
        generated=str(date.today()), templates=phone_prompts(dict(brand="{brand}", model="{model}", look="{look}")),
        rows=int(W.shape[0]),
        classes=[dict(id=p["id"], brand=p["brand"], model=p["model"], year=p["year"], look=p["look"],
                      xy=[round(float(v), 4) for v in xy[i]]) for i, p in enumerate(PHONES)],
        gates=gate_meta, brands=brand_meta,
    )
    (out / f"{model_id}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(f"{len(PHONES)} phones, {len(BRANDS)} makers, {sum(len(g['options']) for g in gate_meta)} gate options → {out}/{model_id}.*")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
