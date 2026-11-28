#!/usr/bin/env python3
"""Export a CLIP/SigLIP vision tower to ONNX for the browser — with its internals.

Besides the image embedding, the graph returns what happens inside the network,
so the app can draw it live (B = batch, L = layers, H = heads, P = patches, D = dim):

  image_embeds  [B, D]     final image embedding
  layer_attn    [B, L, P]  per layer: attention each patch receives from the read-out query
                           (CLIP: the [CLS] row; SigLIP: mean over all queries), head-averaged
  head_attn     [B, H, P]  attention of each read-out head (CLIP: last-layer [CLS] heads;
                           SigLIP: the multi-head attention-pooling head)
  rollout       [B, P]     attention rollout through all layers (Abnar & Zuidema, 2020)
  layer_embeds  [B, L, D]  "logit lens": each layer's state through the final norm + read-out
  token_norms   [B, L, P]  L2 norm of every patch token after every layer

Weights are quantised to int8 *weight-only* (MatMulNBits, block 32): ~3x smaller
than fp32 with embeddings matching fp32 to cos ≥ 0.9998. The file is split into
parts < 25 MB so any static host (GitHub Pages, Vercel) can serve it.

usage: python scripts/export_model.py google/siglip-base-patch16-224 siglip-b16 "SigLIP B/16"
"""
import json, os, sys, hashlib, tempfile
from pathlib import Path

import numpy as np
import torch, torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT  # noqa: E402

torch.set_grad_enabled(False)
PART = 24 * 1024 * 1024


def rollout_of(A):
    T = A.shape[-1]
    I = torch.eye(T, dtype=A.dtype)
    R = I.unsqueeze(0).expand(A.shape[0], T, T)
    for l in range(A.shape[1]):
        Al = 0.5 * A[:, l] + 0.5 * I
        Al = Al / Al.sum(-1, keepdim=True)
        R = torch.bmm(Al, R)
    return R


class ClipIntrospect(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.vm, self.proj = m.vision_model, m.visual_projection

    def forward(self, pixel_values):
        o = self.vm(pixel_values=pixel_values, output_attentions=True, output_hidden_states=True)
        att, hs = o.attentions, o.hidden_states[1:]
        A = torch.stack([a.mean(1) for a in att], 1)
        layer_attn = A[:, :, 0, 1:]
        head_attn = att[-1][:, :, 0, 1:]
        rollout = rollout_of(A)[:, 0, 1:]
        cls = torch.stack([h[:, 0] for h in hs], 1)
        layer_embeds = self.proj(self.vm.post_layernorm(cls))
        token_norms = torch.stack([h[:, 1:].norm(dim=-1) for h in hs], 1)
        return layer_embeds[:, -1], layer_attn, head_attn, rollout, layer_embeds, token_norms


class SiglipIntrospect(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.vm = m.vision_model

    def pool(self, x):
        head = self.vm.head
        probe = head.probe.repeat(x.shape[0], 1, 1)
        h, w = head.attention(probe, x, x, need_weights=True, average_attn_weights=False)
        r = h
        h = r + head.mlp(head.layernorm(h))
        return h[:, 0], w[:, :, 0, :]

    def forward(self, pixel_values):
        o = self.vm(pixel_values=pixel_values, output_attentions=True, output_hidden_states=True)
        att, hs = o.attentions, o.hidden_states[1:]
        A = torch.stack([a.mean(1) for a in att], 1)
        layer_attn = A.mean(2)
        B, L = pixel_values.shape[0], len(hs)
        # one pass of the pooling head over all layers at once (weights used once → quantisable)
        pooled, w = self.pool(self.vm.post_layernorm(torch.stack(hs, 1).flatten(0, 1)))
        layer_embeds = pooled.view(B, L, -1)
        head_attn = w.view(B, L, *w.shape[1:])[:, -1]
        rollout = torch.bmm(head_attn.mean(1, keepdim=True), rollout_of(A))[:, 0]
        token_norms = torch.stack([h.norm(dim=-1) for h in hs], 1)
        return layer_embeds[:, -1], layer_attn, head_attn, rollout, layer_embeds, token_norms


NAMES = ["image_embeds", "layer_attn", "head_attn", "rollout", "layer_embeds", "token_norms"]


def main(hf_name, model_id, label):
    from transformers import AutoModel, AutoProcessor
    import onnx, onnxruntime as ort
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    m = AutoModel.from_pretrained(hf_name, attn_implementation="eager", dtype=torch.float32).eval()
    ip = AutoProcessor.from_pretrained(hf_name).image_processor
    kind = "siglip" if "siglip" in m.config.model_type else "clip"
    wrap = SiglipIntrospect(m) if kind == "siglip" else ClipIntrospect(m)
    vc = m.config.vision_config
    size = vc.image_size
    x = torch.rand(2, 3, size, size) * 2 - 1
    ref = wrap(x)

    out_dir = ROOT / "public" / "models" / model_id
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        fp32 = os.path.join(tmp, "fp32.onnx")
        torch.onnx.export(wrap, (x,), fp32, input_names=["pixel_values"], output_names=NAMES,
                          dynamic_axes={"pixel_values": {0: "batch"}, **{n: {0: "batch"} for n in NAMES}},
                          opset_version=17, dynamo=False)
        q = MatMulNBitsQuantizer(onnx.load(fp32), bits=8, block_size=32, is_symmetric=True)
        q.process()
        q8 = os.path.join(tmp, "q8.onnx")
        q.model.save_model_to_file(q8, use_external_data_format=False)
        got = ort.InferenceSession(q8).run(None, {"pixel_values": x.numpy()})
        e0, e1 = ref[0].numpy(), got[0]
        cos = (e0 * e1).sum(-1) / np.linalg.norm(e0, axis=-1) / np.linalg.norm(e1, axis=-1)
        print("int8 vs fp32 embedding cosine:", cos.round(5))
        data = Path(q8).read_bytes()

    for old in out_dir.glob("model.*"):
        old.unlink()
    digest = hashlib.sha256(data).hexdigest()[:10]
    parts = []
    for i in range(0, len(data), PART):
        name = f"model.{digest}.{i // PART:02d}.part"
        (out_dir / name).write_bytes(data[i:i + PART])
        parts.append(name)
    cfg = dict(
        id=model_id, name=hf_name.split("/")[-1], label=label, source=f"https://huggingface.co/{hf_name}",
        license="Apache-2.0" if kind == "siglip" else "MIT", kind=kind,
        size=size, patch=vc.patch_size, grid=size // vc.patch_size, layers=vc.num_hidden_layers,
        heads=vc.num_attention_heads, dim=int(ref[0].shape[-1]),
        mean=[float(v) for v in ip.image_mean], std=[float(v) for v in ip.image_std],
        weights="int8 weight-only (MatMulNBits, block 32)", bytes=len(data), parts=parts,
    )
    (out_dir / "model.json").write_text(json.dumps(cfg, indent=1))
    print(f"wrote {len(parts)} parts, {len(data) / 1e6:.1f} MB → {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else sys.argv[2])
