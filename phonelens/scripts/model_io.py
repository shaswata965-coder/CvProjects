"""Loads a CLIP or SigLIP checkpoint from Hugging Face for the offline scripts."""
import numpy as np
import torch
from PIL import Image

torch.set_grad_enabled(False)


class VLModel:
    def __init__(self, name):
        from transformers import AutoModel, AutoProcessor

        self.name = name
        self.model = AutoModel.from_pretrained(name, attn_implementation="eager", dtype=torch.float32).eval()
        self.proc = AutoProcessor.from_pretrained(name)
        self.kind = "siglip" if "siglip" in self.model.config.model_type else "clip"
        self.scale = float(self.model.logit_scale.exp())
        self.bias = float(self.model.logit_bias) if hasattr(self.model, "logit_bias") else 0.0
        ip = self.proc.image_processor
        self.size = self.model.config.vision_config.image_size
        self.mean = list(map(float, ip.image_mean))
        self.std = list(map(float, ip.image_std))

    @staticmethod
    def square(im):
        """Pad to a square, like the app's square crop around the phone."""
        im = im.convert("RGB")
        s = max(im.size)
        out = Image.new("RGB", (s, s), (128, 128, 128))
        out.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
        return out

    def pixels(self, ims):
        """Exactly the browser preprocessing: square → resize → (x - mean) / std."""
        arr = [np.asarray(self.square(i).resize((self.size, self.size), Image.BILINEAR), dtype=np.float32) / 255 for i in ims]
        x = (np.stack(arr) - np.array(self.mean, dtype=np.float32)) / np.array(self.std, dtype=np.float32)
        return torch.from_numpy(x.transpose(0, 3, 1, 2).copy())

    def images(self, ims):
        f = self.model.get_image_features(pixel_values=self.pixels(ims))
        f = getattr(f, "pooler_output", f)
        return torch.nn.functional.normalize(f, dim=-1).numpy()

    def texts(self, ts):
        if "siglip2" in self.name:
            ts = [t.lower() for t in ts]
        if self.kind == "siglip":
            x = self.proc(text=ts, return_tensors="pt", padding="max_length", max_length=64, truncation=True)
        else:
            x = self.proc(text=ts, return_tensors="pt", padding=True, truncation=True)
        f = self.model.get_text_features(**x)
        f = getattr(f, "pooler_output", f)
        return torch.nn.functional.normalize(f, dim=-1).numpy()

    def prototype(self, prompts):
        e = self.texts(prompts).mean(0)
        return e / np.linalg.norm(e)
