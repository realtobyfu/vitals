"""Stage 2 of the discovery funnel: Neuronpedia explanation cross-check.

For each stage-1 candidate, pulls the autointerp explanation and top activating
examples from the Neuronpedia API and writes a review sheet. The intended process:
a feature survives only if its explanation, top examples, and contrastive behavior
agree, and a human makes that call by editing the emitted sheet (the point is a
documented judgment, not an automated one). The sheets committed in out/ hold
agent-drafted verdicts that no human has confirmed; see out/draft_verdicts.json.

    python -m pipeline.discovery.neuronpedia --concept sycophancy

CPU/network only. Be polite: serial requests, backoff on 429/5xx.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request

from pipeline.discovery.profiles import GEMMA, INKLING, PROFILES, Profile

# Neuronpedia's identifiers for the Gemma Scope 2 4B-IT layer-17 16k residual
# SAE (verified live 2026-07-05).
NEURONPEDIA_MODEL = PROFILES[GEMMA].neuronpedia_model
NEURONPEDIA_SAE = PROFILES[GEMMA].neuronpedia_sae
BASE = "https://www.neuronpedia.org/api"


def _ssl_context():
    """Prefer certifi's CA bundle when available — bare macOS Pythons often
    ship without local certificates, and urllib (unlike curl) doesn't use the
    system trust store."""
    import ssl

    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


_CTX = _ssl_context()


def fetch_feature(index: int, retries: int = 4,
                  profile: Profile = PROFILES[GEMMA]) -> dict | None:
    """A feature's payload. Newer models answer with an empty `activations` list
    and serve the examples from a second endpoint; both are read here."""
    model, sae = profile.neuronpedia_model, profile.neuronpedia_sae
    feature = _request(f"{BASE}/feature/{model}/{sae}/{index}", index, retries)
    if feature is not None and not feature.get("activations"):
        body = {"modelId": model, "source": sae, "index": str(index)}
        feature["activations"] = _request(f"{BASE}/activation/get", index, retries, body) or []
    return feature


def _request(url: str, index: int, retries: int, body: dict | None = None):
    headers = {"User-Agent": "vitals-discovery/0.1"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    data = json.dumps(body).encode() if body is not None else None
    delay = 1.0
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=30, context=_CTX) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and attempt < retries - 1:
                time.sleep(delay)
                delay *= 2
                continue
            print(f"  feature {index}: HTTP {e.code}, skipping")
            return None
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < retries - 1:
                time.sleep(delay)
                delay *= 2
                continue
            print(f"  feature {index}: {e} — skipping (check TLS certs / network)")
            return None
    return None


def summarize(feature: dict, profile: Profile = PROFILES[GEMMA]) -> dict:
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
        "url": f"https://www.neuronpedia.org/{profile.neuronpedia_model}/{profile.neuronpedia_sae}/{feature.get('index')}",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--concept", required=True)
    ap.add_argument("--sleep", type=float, default=0.5, help="seconds between requests")
    ap.add_argument("--model", default=INKLING, choices=list(PROFILES))
    args = ap.parse_args()

    profile = PROFILES[args.model]
    candidates_path = profile.out / f"{args.concept}.candidates.json"
    doc = json.loads(candidates_path.read_text())

    rows = []
    for cand in doc["candidates"]:
        idx = cand["index"]
        print(f"fetching feature {idx} …")
        feat = fetch_feature(idx, profile=profile)
        rows.append({
            **cand,
            "neuronpedia": summarize(feat, profile) if feat else None,
            # human fills these two in during review:
            "verdict": "UNREVIEWED",   # KEEP | REJECT-CONFOUND | REJECT-UNCLEAR
            "reviewNote": "",
        })
        time.sleep(args.sleep)

    out_path = profile.out / f"{args.concept}.review.json"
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
