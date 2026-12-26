"""
Scene caption datasets (strictly disjoint train vs unseen eval prompts)
and a self-contained tokenizer for zero-dependency multimodal CLIP training.
"""

from __future__ import annotations

import re
from typing import Dict, List

import torch

CLASSES = ("buildings", "forest", "glacier", "mountain", "sea", "street")

# Rich training descriptions per class (used only during training)
TRAIN_PROMPTS: Dict[str, List[str]] = {
    "buildings": [
        "a photo of buildings",
        "tall city architecture and skyscrapers",
        "urban apartment blocks and concrete towers",
        "residential houses and office buildings",
        "modern glass facade building exterior",
        "historic brick building in a town",
        "city skyline with many high-rise structures",
        "rooftops and windows of city buildings",
        "a view of architecture under the sky",
        "large commercial building complex",
    ],
    "forest": [
        "a photo of a forest",
        "dense green trees in the woods",
        "thick woodland canopy with sunlight",
        "tall pine trees in a deep forest",
        "lush green jungle foliage and branches",
        "quiet trail surrounded by forest trees",
        "autumn woodland filled with trees",
        "natural greenery and dense forest floor",
        "wild trees covering the hillside",
        "shady forest with mossy trunks",
    ],
    "glacier": [
        "a photo of a glacier",
        "massive frozen ice sheet and snow",
        "blue glacial ice formation in winter",
        "icy glacier valley surrounded by frost",
        "thick arctic ice cliffs and snowfield",
        "frozen river of ice winding through rock",
        "cold glacial landscape covered in snow",
        "deep crevasses in a bright white glacier",
        "glacier meeting cold icy water",
        "snow and pale blue glacial ridges",
    ],
    "mountain": [
        "a photo of a mountain",
        "high rocky mountain peaks under clouds",
        "steep mountain range against the sky",
        "snow-capped mountain summit in the distance",
        "rugged alpine slopes and highland ridges",
        "scenic mountain landscape with clear air",
        "dramatic rocky cliffs on a tall mountain",
        "mountain horizon at sunrise or sunset",
        "towering peak rising above the valley",
        "vast highland mountain terrain",
    ],
    "sea": [
        "a photo of the sea",
        "open blue ocean water and horizon",
        "calm sea waves reaching the shore",
        "deep marine water under a bright sky",
        "coastal view of the sparkling ocean",
        "rolling waves on a wide open sea",
        "seascape with clouds over water",
        "blue tide and gentle ocean ripples",
        "vast expanse of peaceful sea water",
        "horizon where the sky meets the ocean",
    ],
    "street": [
        "a photo of a street",
        "city road lined with sidewalks and shops",
        "urban avenue with cars and crosswalks",
        "busy town street with buildings on both sides",
        "paved roadway winding through a neighborhood",
        "narrow cobblestone street with storefronts",
        "street view showing traffic and streetlights",
        "quiet residential lane with parked cars",
        "downtown road full of pedestrians and signs",
        "asphalt street stretching into the city",
    ],
}

# Strictly disjoint prompts for unseen-prompt evaluation
UNSEEN_EVAL_PROMPTS: Dict[str, List[str]] = {
    "buildings": [
        "structures constructed of stone glass or steel",
        "an outdoor shot of urban architecture",
        "many windows along a towering city structure",
    ],
    "forest": [
        "numerous wild trunks leaves and branches together",
        "an outdoor shot of dense woodland",
        "thick greenery packed tightly across the ground",
    ],
    "glacier": [
        "enormous compressed snow and ancient blue ice",
        "an outdoor shot of a frozen glacial mass",
        "bright white frost and thick arctic ice",
    ],
    "mountain": [
        "elevated rocky summit above the landscape",
        "an outdoor shot of a steep mountain slope",
        "high stone ridges reaching toward the clouds",
    ],
    "sea": [
        "endless saltwater stretching to the distant horizon",
        "an outdoor shot of ocean waves",
        "wide shimmering blue water beneath the sky",
    ],
    "street": [
        "a paved urban thoroughfare between buildings",
        "an outdoor shot of a city roadway",
        "sidewalk traffic lane and neighborhood shops",
    ],
}

# Free-form retrieval queries to run over the unlabeled 7,301 seg_pred images
RETRIEVAL_QUERIES: List[str] = [
    "snowy rocky mountain peak under clouds",
    "tall urban buildings and glass architecture",
    "dense green woodland trees and foliage",
    "massive frozen blue glacial ice",
    "open blue ocean waves and horizon",
    "busy city road with cars and sidewalks",
]


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z]+", text.lower())


class SimpleSceneTokenizer:
    """Lightweight deterministic word tokenizer for scene descriptions."""

    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"

    def __init__(self, texts: List[str], max_len: int = 16):
        self.max_len = max_len
        vocab = [self.PAD_TOKEN, self.UNK_TOKEN]
        seen = set(vocab)
        for text in texts:
            for tok in _tokenize(text):
                if tok not in seen:
                    seen.add(tok)
                    vocab.append(tok)
        self.itos = vocab
        self.stoi = {tok: i for i, tok in enumerate(vocab)}
        self.pad_id = 0
        self.unk_id = 1

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> tuple[torch.Tensor, torch.Tensor]:
        ids = [self.stoi.get(tok, self.unk_id) for tok in _tokenize(text)]
        ids = ids[: self.max_len]
        mask = [1] * len(ids)
        while len(ids) < self.max_len:
            ids.append(self.pad_id)
            mask.append(0)
        return torch.tensor(ids, dtype=torch.long), torch.tensor(mask, dtype=torch.bool)

    def encode_batch(self, texts: List[str]) -> tuple[torch.Tensor, torch.Tensor]:
        all_ids, all_masks = zip(*(self.encode(t) for t in texts))
        return torch.stack(all_ids, dim=0), torch.stack(all_masks, dim=0)

    def state_dict(self) -> dict:
        return {"itos": self.itos, "max_len": self.max_len}

    @classmethod
    def from_state_dict(cls, state: dict) -> "SimpleSceneTokenizer":
        obj = cls.__new__(cls)
        obj.itos = list(state["itos"])
        obj.max_len = int(state["max_len"])
        obj.stoi = {tok: i for i, tok in enumerate(obj.itos)}
        obj.pad_id = 0
        obj.unk_id = 1
        return obj


def build_default_tokenizer(max_len: int = 16) -> SimpleSceneTokenizer:
    all_texts: List[str] = []
    for prompts in TRAIN_PROMPTS.values():
        all_texts.extend(prompts)
    # Also include class names so single-word prompts are always in vocab
    all_texts.extend(CLASSES)
    return SimpleSceneTokenizer(all_texts, max_len=max_len)
