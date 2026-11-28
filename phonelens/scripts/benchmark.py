#!/usr/bin/env python3
"""Zero-shot benchmark: how often does a model get the maker / exact model right?

usage: python scripts/benchmark.py manifest.json google/siglip-base-patch16-224 [more models…]

manifest.json: [{"file": "img.jpg", "brand": "OPPO", "model_id": "oppo-find-x6-pro" | null,
                 "group": "<listing id, optional — photos of the same phone>"}, …]
`brand` must be one of the makers in catalog/phones.json; `model_id` a catalogue id.

Reports, on all photos and on the subset where the back of the phone is visible
(that's what the app asks for): maker accuracy via route 1 (sum over the maker's
phones), route 2 (direct maker prompts), both combined (what the app shows), and
per group (photos of one phone combined, like the app averaging frames), plus
exact-model top-1/top-5.
"""
import json, sys, time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from common import BRANDS, CATALOG, PHONES, brand_prompts, phone_prompts  # noqa: E402
from model_io import VLModel  # noqa: E402


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def evaluate(m, manifest):
    P = np.stack([m.prototype(phone_prompts(p)) for p in PHONES])
    B = np.stack([m.prototype(brand_prompts(b)) for b in BRANDS])
    side = next(g for g in CATALOG["gates"] if g["id"] == "side")
    S = np.stack([m.prototype(o["prompts"]) for o in side["options"]])
    F = np.concatenate([m.images([Image.open(r["file"]) for r in manifest[i:i + 16]]) for i in range(0, len(manifest), 16)])
    pm = softmax(m.scale * F @ P.T)
    owner = np.array([BRANDS.index(p["brand"]) for p in PHONES])
    marg = np.stack([pm[:, owner == b].sum(1) for b in range(len(BRANDS))], 1)
    head = softmax(m.scale * F @ B.T)
    combo = np.sqrt(marg) * head  # same weighting as the app (MODEL_ROUTE_WEIGHT = 0.5)
    combo /= combo.sum(1, keepdims=True)
    back = softmax(m.scale * F @ S.T)[:, 0] > 0.6
    return dict(pm=pm, marg=marg, head=head, combo=combo, back=back)


def report(R, manifest, mask):
    idx = np.where(mask)[0]
    gold = np.array([BRANDS.index(manifest[i]["brand"]) for i in idx])
    out = {k: float((R[k][idx].argmax(1) == gold).mean()) for k in ("marg", "head", "combo")}
    groups = {}
    for i in idx:
        groups.setdefault(manifest[i].get("group", i), []).append(i)
    out["group"] = float(np.mean([np.log(R["combo"][g] + 1e-9).sum(0).argmax() == BRANDS.index(manifest[g[0]]["brand"]) for g in groups.values()]))
    ids = np.array([p["id"] for p in PHONES])
    ranks = [int(np.where(ids[np.argsort(-R["pm"][i])] == manifest[i]["model_id"])[0][0]) for i in idx if manifest[i].get("model_id") in ids]
    out["top1"] = float(np.mean([r == 0 for r in ranks])) if ranks else float("nan")
    out["top5"] = float(np.mean([r < 5 for r in ranks])) if ranks else float("nan")
    out["n"], out["n_model"] = len(idx), len(ranks)
    per = {}
    for k, i in enumerate(idx):
        per.setdefault(manifest[i]["brand"], []).append(R["combo"][i].argmax() == gold[k])
    out["per_maker"] = {b: round(float(np.mean(v)), 3) for b, v in sorted(per.items())}
    return out


if __name__ == "__main__":
    manifest = json.loads(Path(sys.argv[1]).read_text())
    results = {}
    for name in sys.argv[2:]:
        t0 = time.time()
        R = evaluate(VLModel(name), manifest)
        results[name] = {"all": report(R, manifest, np.ones(len(manifest), bool)), "back": report(R, manifest, R["back"])}
        for k, r in results[name].items():
            print(f"{name:42s} {k:4s} n={r['n']:4d} maker {r['combo']:.3f} (via models {r['marg']:.3f}, via maker prompts {r['head']:.3f}, "
                  f"per phone {r['group']:.3f}) | model top-1 {r['top1']:.3f} top-5 {r['top5']:.3f} (n={r['n_model']})  [{time.time() - t0:.0f}s]")
        print("   per maker (back):", results[name]["back"]["per_maker"])
    Path("benchmark_results.json").write_text(json.dumps(results, indent=1))
