"""The model + SAE pairs that the discovery funnel can mine.

Feature indices mean nothing outside their own SAE, so each profile keeps its
candidates and review sheets in its own folder.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out"


@dataclass(frozen=True)
class Profile:
    model: str              # Hugging Face id
    sae_release: str
    sae_id: str
    layer: int              # as the SAE counts it; "unrolled" for a looped model
    width: int
    neuronpedia_model: str
    neuronpedia_sae: str
    out: Path
    looped: bool = False

    def sae_meta(self) -> dict:
        return {"release": self.sae_release, "id": self.sae_id,
                "layer": self.layer, "width": self.width}


GEMMA = "gemma-3-4b-it"
INKLING = "inkling-2-mini"

PROFILES = {
    GEMMA: Profile(
        model="google/gemma-3-4b-it",
        sae_release="gemma-scope-2-4b-it-res",
        sae_id="layer_17_width_16k_l0_medium",
        layer=17, width=16384,
        neuronpedia_model="gemma-3-4b-it",
        neuronpedia_sae="17-gemmascope-2-res-16k",
        out=OUT,
    ),
    INKLING: Profile(
        model="thinkingmachines/Inkling-2-Mini",
        sae_release="neuronpedia/inkling-2-mini-saes",
        sae_id="residpost-matryoshka-32k/layer_35",
        layer=35, width=32768,
        neuronpedia_model="inkling-2-mini",
        neuronpedia_sae="35-residpost-matryoshka-32k",
        out=OUT / INKLING,
        looped=True,
    ),
}
