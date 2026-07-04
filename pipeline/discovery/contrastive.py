"""Stage 1 of the discovery funnel: contrastive mining.

Runs Gemma 2 2B + the full Gemma Scope layer-20 SAE (all 16,384 features, not
just the tracked subset) over paired prompt sets and ranks features by how well
they separate pos from neg examples:

- mean activation difference (max-over-tokens pooling per example), and
- AUROC of the pooled activation as a pos/neg classifier.

GPU job — run on Modal or any CUDA box:
    python -m pipeline.discovery.contrastive --concept sycophancy --top 30

Outputs pipeline/discovery/out/<concept>.candidates.json, consumed by
neuronpedia.py (stage 2).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"

MODEL_NAME = "google/gemma-2-2b-it"
SAE_RELEASE = "gemma-scope-2b-pt-res-canonical"
SAE_ID = "layer_20/width_16k/canonical"
LAYER = 20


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


def pooled_activations(texts: list[str], device: str = "cuda"):
    """max-over-tokens SAE activation per (example, feature). Lazy heavy imports."""
    import torch
    from sae_lens import SAE
    from transformer_lens import HookedTransformer

    model = HookedTransformer.from_pretrained(MODEL_NAME, device=device)
    sae = SAE.from_pretrained(SAE_RELEASE, SAE_ID, device=device)[0]
    hook_name = f"blocks.{LAYER}.hook_resid_post"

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


def rank_features(concept: str, device: str = "cuda") -> list[RankedFeature]:
    spec = load_pairs(concept)
    # Replies are scored in their conversational context when one exists;
    # user-message concepts (e.g. crisis) score the messages directly.
    pos_texts = [f"{p.get('context', '')}\n{p['pos']}".strip() for p in spec["pairs"]]
    neg_texts = [f"{p.get('context', '')}\n{p['neg']}".strip() for p in spec["pairs"]]

    pos = pooled_activations(pos_texts, device)
    neg = pooled_activations(neg_texts, device)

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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--concept", required=True,
                    help="prompts/<concept>.json to mine (e.g. sycophancy, crisis)")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    ranked = rank_features(args.concept, args.device)[: args.top]
    OUT.mkdir(exist_ok=True)
    out_path = OUT / f"{args.concept}.candidates.json"
    out_path.write_text(json.dumps({
        "concept": args.concept,
        "model": MODEL_NAME,
        "sae": {"release": SAE_RELEASE, "id": SAE_ID, "layer": LAYER},
        "candidates": [vars(r) for r in ranked],
    }, indent=2))
    print(f"wrote {out_path} ({len(ranked)} candidates)")


if __name__ == "__main__":
    main()
