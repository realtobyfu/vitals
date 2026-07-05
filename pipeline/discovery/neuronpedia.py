"""Stage 2 of the discovery funnel: Neuronpedia explanation cross-check.

For each stage-1 candidate, pulls the autointerp explanation and top activating
examples from the Neuronpedia API and writes a review sheet. A feature survives
only if its explanation, top examples, and contrastive behavior agree; the
keep/reject call is made by a human editing the emitted sheet (the point is a
documented judgment, not an automated one).

    python -m pipeline.discovery.neuronpedia --concept sycophancy

CPU/network only. Be polite: serial requests, backoff on 429/5xx.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"

# Neuronpedia's identifier for Gemma Scope 2b layer-17 16k residual SAE.
NEURONPEDIA_MODEL = "gemma-3-4b"
NEURONPEDIA_SAE = "20-gemmascope-res-16k"
BASE = "https://www.neuronpedia.org/api"


def fetch_feature(index: int, retries: int = 4) -> dict | None:
    url = f"{BASE}/feature/{NEURONPEDIA_MODEL}/{NEURONPEDIA_SAE}/{index}"
    delay = 1.0
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "vitals-discovery/0.1"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and attempt < retries - 1:
                time.sleep(delay)
                delay *= 2
                continue
            print(f"  feature {index}: HTTP {e.code}, skipping")
            return None
        except (urllib.error.URLError, TimeoutError):
            if attempt < retries - 1:
                time.sleep(delay)
                delay *= 2
                continue
            return None
    return None


def summarize(feature: dict) -> dict:
    """Trim the API payload to what the review sheet needs.

    Verified against the live API (2026-07): `explanations` is a list of
    {description, explanationModelName, typeName, ...}; `activations` is sorted
    by maxValue descending, each with aligned `tokens`/`values` lists plus a
    `maxValueTokenIndex`; `maxActApprox` is a top-level float; `index` is a
    STRING. Tokens are sentencepiece pieces using "▁" for spaces.
    """
    explanations = [e.get("description", "") for e in feature.get("explanations", [])]
    top_examples = []
    for act in (feature.get("activations") or [])[:5]:
        tokens = act.get("tokens") or []
        values = act.get("values") or []
        if tokens and values and len(tokens) == len(values):
            peak = act.get("maxValueTokenIndex")
            if not isinstance(peak, int) or not 0 <= peak < len(values):
                peak = max(range(len(values)), key=lambda i: values[i])
            lo, hi = max(0, peak - 8), min(len(tokens), peak + 9)
            snippet = "".join(tokens[lo:hi]).replace("▁", " ").strip()
            top_examples.append(snippet)
    return {
        "explanations": explanations,
        "topExamples": top_examples,
        "maxAct": feature.get("maxActApprox"),
        "url": f"https://www.neuronpedia.org/{NEURONPEDIA_MODEL}/{NEURONPEDIA_SAE}/{feature.get('index')}",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--concept", required=True)
    ap.add_argument("--sleep", type=float, default=0.5, help="seconds between requests")
    args = ap.parse_args()

    candidates_path = OUT / f"{args.concept}.candidates.json"
    doc = json.loads(candidates_path.read_text())

    rows = []
    for cand in doc["candidates"]:
        idx = cand["index"]
        print(f"fetching feature {idx} …")
        feat = fetch_feature(idx)
        rows.append({
            **cand,
            "neuronpedia": summarize(feat) if feat else None,
            # human fills these two in during review:
            "verdict": "UNREVIEWED",   # KEEP | REJECT-CONFOUND | REJECT-UNCLEAR
            "reviewNote": "",
        })
        time.sleep(args.sleep)

    out_path = OUT / f"{args.concept}.review.json"
    out_path.write_text(json.dumps({
        "concept": args.concept,
        # carried through so stage 3 can steer candidates without re-deriving
        # which model/SAE they came from:
        "model": doc.get("model"),
        "sae": doc.get("sae"),
        "rows": rows,
    }, indent=2))
    print(f"wrote {out_path} — review it by hand, then run causal_check on the KEEPs")


if __name__ == "__main__":
    main()
