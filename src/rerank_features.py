"""Features for a chemistry-prior retrosynthesis candidate reranker.

Design constraint: every feature must be computable from ONLY
  (product, candidate reactant set, UAlign logit, reaction class)
with NO access to ground-truth reactants. Otherwise the model leaks.

The features are deliberately simple and auditable:

  logit features
    logit             raw UAlign candidate logit
    logit_rank        rank within the 10 candidates (0 = best)
    logit_gap1        logit[0] - logit[i]  (how far behind the top candidate)
    logit_gap_prev    logit[i-1] - logit[i]
    logit_z           z-score of logit within this sample's 10 candidates

  chemical-composition features (the claimed chemistry prior)
    atom_count_diff   |heavy atoms(candidate) - heavy atoms(product)|
    elem_l1           L1 distance of heavy-element histograms
    elem_missing      number of product element types absent from candidate
    elem_extra        number of candidate element types absent from product
    charge_cand       total formal charge of candidate
    charge_diff       |charge_cand - charge_product|

  structural features
    n_fragments       number of disconnected fragments in candidate
    n_frag_diff       |n_fragments(candidate) - n_fragments(product)|
    valid             candidate parses as a molecule

  class prior (optional, only when reaction class is known)
    class_atom_diff_z  atom_count_diff standardized within this reaction class

All SMILES are canonicalized with the SAME WASM backend used by the official
evaluator and our scorer, so no new chemistry engine enters the comparison.
"""
from __future__ import annotations

import re
from collections import Counter

from smiles_canon import canonicalize_many, strip_atom_maps

# Heavy elements: C, N, O, S, P, F, Cl, Br, I, B, Si, and metals seen in USPTO.
ELEM_RE = re.compile(r"([A-Z][a-z]?|\[[^\]]+\])")


def parse_elements(smiles: str | None) -> tuple[Counter, int, int]:
    """Return (heavy element histogram, fragment count, total formal charge).

    Works on canonical SMILES strings. Bracket atoms are parsed for element
    symbol and charge; attached H inside brackets is not counted as heavy.
    """
    empty = Counter()
    if not smiles:
        return empty, 0, 0
    hist: Counter = Counter()
    charge = 0
    for fragment in smiles.split("."):
        if not fragment:
            continue
        for token in ELEM_RE.findall(fragment):
            if token.startswith("["):
                body = token[1:-1]
                # element symbol is the leading alpha run, possibly lowercase
                m = re.match(r"([A-Z][a-z]?|[a-z])", body)
                if not m:
                    continue
                symbol = m.group(1)
                if symbol != "H":
                    hist[symbol] += 1
                # crude formal charge: trailing +N / -N inside brackets
                cm = re.search(r"([+-])(\d*)", body)
                if cm:
                    n = int(cm.group(2)) if cm.group(2) else 1
                    charge += n if cm.group(1) == "+" else -n
            else:
                if token != "H":
                    hist[token] += 1
    return hist, len([f for f in smiles.split(".") if f]), charge


def sample_features(product: str, candidates: list[str], probs: list[float],
                    reaction_class: int | None = None,
                    canonical_backend: str = "auto",
                    _precanonical: list | None = None) -> list[dict]:
    """Compute feature dicts for one sample's candidate list (no labels used).

    _precanonical: optional pre-computed canonical SMILES list
                   [product, cand1, ..., candN] from canonicalize_batch().
                   Pass this when processing many samples to avoid one WASM
                   process per row.
    """
    if _precanonical is not None:
        p_canon, c_canon = _precanonical[0], _precanonical[1:]
    else:
        def clean(s):
            if s is None:
                return ""
            return strip_atom_maps(s)
        pool = [clean(product)] + [clean(c) for c in candidates]
        canon = canonicalize_many(pool, backend=canonical_backend)
        p_canon, c_canon = canon[0], canon[1:]

    p_hist, p_frag, p_charge = parse_elements(p_canon)
    p_total = sum(p_hist.values()) or 1

    # logit context
    n = len(probs)
    mean = sum(probs) / n if n else 0.0
    var = sum((x - mean) ** 2 for x in probs) / n if n else 0.0
    std = var ** 0.5

    rows = []
    prev = None
    for i, (cand, logit) in enumerate(zip(c_canon, probs)):
        c_hist, c_frag, c_charge = parse_elements(cand)
        keys = set(p_hist) | set(c_hist)
        elem_l1 = sum(abs(p_hist[k] - c_hist[k]) for k in keys)
        elem_missing = sum(1 for k in p_hist if p_hist[k] > c_hist[k])
        elem_extra = sum(1 for k in c_hist if k not in p_hist)
        rows.append({
            "rank": i,
            "logit": float(logit),
            "logit_gap1": float(probs[0] - logit),
            "logit_gap_prev": float(prev - logit) if prev is not None else 0.0,
            "logit_z": float((logit - mean) / std) if std > 0 else 0.0,
            "atom_count_diff": abs(sum(c_hist.values()) - sum(p_hist.values())) / p_total,
            "atom_count_signed": (sum(c_hist.values()) - sum(p_hist.values())) / p_total,
            "elem_l1": elem_l1 / p_total,
            "elem_missing": elem_missing / max(1, len(p_hist)),
            "elem_extra": elem_extra / max(1, len(p_hist)),
            "charge_cand": c_charge,
            "charge_diff": abs(c_charge - p_charge),
            "n_fragments": c_frag,
            "n_frag_diff": abs(c_frag - p_frag),
            "valid": 1.0 if cand else 0.0,
            "reaction_class": reaction_class if reaction_class is not None else -1,
        })
        prev = logit
    return rows


def canonicalize_batch(records: list[dict], backend: str = "auto") -> list[list]:
    """Canonicalize ALL samples in ONE WASM batch call.

    Returns a list aligned with `records`, each element being
    [product_canon, cand1_canon, ..., candN_canon].
    """
    from smiles_canon import canonicalize_many
    pool: list[str] = []
    spans: list[tuple[int, int]] = []
    for rec in records:
        start = len(pool)
        product = rec.get("product") or ""
        pool.append(strip_atom_maps(product) if product else "")
        for c in rec["candidates"]:
            pool.append(strip_atom_maps(c) if c else "")
        spans.append((start, len(pool)))
    print(f"  batch canonicalizing {len(pool)} SMILES ...", flush=True)
    canon = canonicalize_many(pool, backend=backend)
    return [canon[a:b] for a, b in spans]


FEATURE_NAMES = [
    "logit", "logit_gap1", "logit_gap_prev", "logit_z",
    "atom_count_diff", "atom_count_signed", "elem_l1", "elem_missing", "elem_extra",
    "charge_cand", "charge_diff", "n_fragments", "n_frag_diff", "valid",
]
