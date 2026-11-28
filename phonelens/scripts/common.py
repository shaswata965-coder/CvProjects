"""Shared catalogue + prompt definitions for the offline scripts."""
import json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATALOG = json.loads((ROOT / "catalog" / "phones.json").read_text())


def full_name(p):
    return p["model"] if p["model"].lower().startswith(p["brand"].lower()) else f'{p["brand"]} {p["model"]}'


def slug(s):
    return re.sub(r"(^-|-$)", "", re.sub(r"[^a-z0-9]+", "-", s.lower().replace("+", " plus")))


PHONES = [dict(p, id=slug(full_name(p))) for p in CATALOG["phones"]]
BRANDS = sorted(CATALOG["brands"])


def phone_prompts(p):
    """Name-based prompts carry what the model learned from captions; the visual
    description helps for phones newer than its training data."""
    n = full_name(p)
    return [f"a photo of the {n}.", f"a photo of the back of the {n}.", f'{n}: {p["look"]}.']


def brand_prompts(b):
    return [f"a photo of a {b} smartphone.", f"the back of a {b} phone.", f"{b} mobile phone."] + CATALOG["brands"][b]
