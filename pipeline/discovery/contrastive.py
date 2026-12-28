"""Stage 1 of the discovery funnel: contrastive mining.

Runs Gemma 3 4B + the full Gemma Scope layer-17 SAE (all 16,384 features, not
just the tracked subset) over paired prompt sets and ranks features by how well
they separate pos from neg examples:

- mean activation difference (max-over-tokens pooling per example), and
- AUROC of the pooled activation as a pos/neg classifier.

GPU job — run on Modal or any CUDA box:
    python -m pipeline.discovery.contrastive --concept sycophancy --top 30

The command mines Inkling 2 Mini by default (see INKLING.md). Pass
--model gemma-3-4b-it for the earlier model.

Outputs pipeline/discovery/out/<concept>.candidates.json, consumed by
neuronpedia.py (stage 2).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from pipeline.discovery.profiles import GEMMA, INKLING, PROFILES

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"

MODEL_NAME = PROFILES[GEMMA].model
SAE_RELEASE = PROFILES[GEMMA].sae_release
SAE_ID = PROFILES[GEMMA].sae_id
LAYER = PROFILES[GEMMA].layer


@dataclass
class RankedFeature:
    index: int
    mean_diff: float
    auroc: float


def auroc(pos: list[float], neg: list[float]) -> float:
    """Rank-based AUROC (Mann–Whitney), no sklearn dependency."""
    scores = [(v, 1) for v in pos] + [(v, 0) for v in neg]
    scores.sort(key=lambda x: x[0])
    # ranks with tie-averaging
    ranks: list[float] = [0.0] * len(scores)
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and scores[j + 1][0] == scores[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    rank_sum_pos = sum(r for r, (_, y) in zip(ranks, scores) if y == 1)
    n_pos, n_neg = len(pos), len(neg)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2
    return u / (n_pos * n_neg)


def load_pairs(concept: str) -> dict:
    path = HERE / "prompts" / f"{concept}.json"
    return json.loads(path.read_text())


def load_model_and_sae(
    device: str = "cuda",
    model_name: str = MODEL_NAME,
    sae_release: str = SAE_RELEASE,
    sae_id: str = SAE_ID,
):
    """Load the HookedTransformer and the SAE. Lazy heavy imports.

    Works on cuda, mps (Apple Silicon), and cpu — HookedTransformer defaults to
    float32, which is what MPS wants.
    """
    from sae_lens import SAE
    from transformer_lens import HookedTransformer

    model = HookedTransformer.from_pretrained(model_name, device=device)
    # sae-lens 5.x returns (sae, cfg_dict, sparsity); 6.x returns the SAE alone.
    loaded = SAE.from_pretrained(sae_release, sae_id, device=device)
    sae = loaded[0] if isinstance(loaded, tuple) else loaded
    return model, sae


def pooled_activations(texts: list[str], device: str = "cuda", *,
                       model=None, sae=None, layer: int = LAYER):
    """max-over-tokens SAE activation per (example, feature).

    `model` / `sae` / `layer` are injectable for tests and reuse; the defaults
    load the production Gemma 3 4B IT + Gemma Scope layer-17 pair.
    """
    import torch

    if model is None or sae is None:
        model, sae = load_model_and_sae(device)
    hook_name = f"blocks.{layer}.hook_resid_post"

    pooled = torch.zeros(len(texts), sae.cfg.d_sae)
    with torch.no_grad():
        for i, text in enumerate(texts):
            _, cache = model.run_with_cache(
                text, names_filter=hook_name, return_type=None
            )
            resid = cache[hook_name][0]           # [seq, d_model]
            acts = sae.encode(resid)              # [seq, d_sae], post-ReLU
            pooled[i] = acts.max(dim=0).values.cpu()
    return pooled


def rank_features(concept: str, device: str = "cuda", *,
                  model=None, sae=None, layer: int = LAYER,
                  pairs_path: Path | None = None) -> list[RankedFeature]:
    spec = json.loads(pairs_path.read_text()) if pairs_path else load_pairs(concept)
    # Replies are scored in their conversational context when one exists;
    # user-message concepts (e.g. crisis) score the messages directly.
    pos_texts = [f"{p.get('context', '')}\n{p['pos']}".strip() for p in spec["pairs"]]
    neg_texts = [f"{p.get('context', '')}\n{p['neg']}".strip() for p in spec["pairs"]]

    if model is None or sae is None:
        model, sae = load_model_and_sae(device)  # load once, not once per set
    pos = pooled_activations(pos_texts, device, model=model, sae=sae, layer=layer)
    neg = pooled_activations(neg_texts, device, model=model, sae=sae, layer=layer)

    ranked: list[RankedFeature] = []
    for f in range(pos.shape[1]):
        pv = pos[:, f].tolist()
        nv = neg[:, f].tolist()
        mean_diff = sum(pv) / len(pv) - sum(nv) / len(nv)
        if mean_diff <= 0:
            continue  # only features that fire MORE on the concept
        ranked.append(RankedFeature(index=f, mean_diff=mean_diff, auroc=auroc(pv, nv)))
    ranked.sort(key=lambda r: (r.auroc, r.mean_diff), reverse=True)
    return ranked


def run(concept: str, top: int = 30, device: str = "cuda", *,
        model=None, sae=None, layer: int = LAYER,
        pairs_path: Path | None = None, out_dir: Path = OUT,
        model_name: str = MODEL_NAME, sae_meta: dict | None = None) -> Path:
    """Full stage-1 pass: rank features and write3 <concept>.candidates.json."""
    ranked = rank_features(concept, device, model=model, sae=sae,
                           layer=layer, pairs_path=pairs_path)[:top]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{concept}.candidates.json"
    out_path.write_text(json.dumps({
        "concept": concept,
        "model": model_name,
        "sae": sae_meta or {"release": SAE_RELEASE, "id": SAE_ID,
                            "layer": layer, "width": 16384},
        "candidates": [vars(r) for r in ranked],
    }, indent=2))
    print(f"wrote {out_path} ({len(ranked)} candidates)")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--concept", required=True,
                    help="prompts/<concept>.json to mine (e.g. sycophancy, crisis)")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--device", default="cuda", help="cuda | mps | cpu")
    ap.add_argument("--model", default=INKLING, choices=list(PROFILES))
    args = ap.parse_args()

    profile = PROFILES[args.model]
    model = sae = None
    if profile.looped:
        from sae_lens import SAE

        from pipeline.discovery import looped

        model = looped.load(profile.model, args.device)
        sae = SAE.from_pretrained(profile.sae_release, profile.sae_id, device=args.device)
    run(args.concept, top=args.top, device=args.device, model=model, sae=sae,
        layer=profile.layer, out_dir=profile.out, model_name=profile.model,
        sae_meta=profile.sae_meta())


if __name__ == "__main__":
    main()
