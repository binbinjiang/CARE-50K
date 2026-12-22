"""Consistency tests for the Top-3 exact-match scorer.

Runs against every canonicalization backend available on the host. On hosts
where native RDKit is available, the native and WASM backends are cross-checked
against each other; on this host native RDKit DLLs are blocked, so the WASM
backend is the reference. These tests are the executable statement of the
locked exact-match convention (atom maps removed, stereo/charge preserved,
fragment order invariant, full precursor set).
"""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("evaluate_top3", ROOT / "src" / "evaluate_top3.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

spec2 = importlib.util.spec_from_file_location("smiles_canon", ROOT / "src" / "smiles_canon.py")
canon_module = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(canon_module)

BACKENDS = ["wasm"]
if canon_module._Chem is not None:
    BACKENDS.append("rdkit")


@pytest.mark.parametrize("backend", BACKENDS)
def test_fragment_order_mapping_and_canonicalization(backend):
    canonical = lambda s: canon_module.canonical_reactant_set(s, backend=backend)
    assert canonical("[CH3:1][OH:2].N") == canonical("N.CO")
    assert canonical("N.CO") == canonical("CO.N")
    assert canonical("N.CO") is not None


@pytest.mark.parametrize("backend", BACKENDS)
def test_stereo_is_preserved(backend):
    canonical = lambda s: canon_module.canonical_reactant_set(s, backend=backend)
    a = canonical("F[C@H](Cl)Br")
    b = canonical("F[C@@H](Cl)Br")
    assert a is not None and b is not None and a != b


@pytest.mark.parametrize("backend", BACKENDS)
def test_invalid_and_missing_are_not_correct(backend):
    canonical = lambda s: canon_module.canonical_reactant_set(s, backend=backend)
    assert canonical("") is None
    assert canonical("C1CC") is None
    gt = {"a": {"id": "a", "reactants": "C.O"}}
    pred = {"a": {"id": "a", "candidates": ["", "N", "C"]}}
    result, rows = module.evaluate(gt, pred, backend=backend)
    assert result["topk_correct"]["3"] == 0
    assert rows[0]["top3_correct"] == 0


@pytest.mark.parametrize("backend", BACKENDS)
def test_top3_and_dedup_vs_raw(backend):
    gt = {"a": {"id": "a", "reactants": "N.CO"}}
    pred = {"a": {"id": "a", "candidates": ["C", "C", "N.CO", "O"]}}
    unique, _ = module.evaluate(gt, pred, backend=backend)
    raw, _ = module.evaluate(gt, pred, duplicate_policy="raw", backend=backend)
    assert unique["topk_correct"]["3"] == 1
    assert raw["topk_correct"]["3"] == 1
    pred2 = {"a": {"id": "a", "candidates": ["C", "C", "C", "N.CO"]}}
    unique2, _ = module.evaluate(gt, pred2, backend=backend)
    raw2, _ = module.evaluate(gt, pred2, duplicate_policy="raw", backend=backend)
    assert unique2["topk_correct"]["3"] == 1
    assert raw2["topk_correct"]["3"] == 0


@pytest.mark.parametrize("backend", BACKENDS)
def test_missing_ids_and_metadata_mismatch_rejected(backend):
    gt = {"a": {"id": "a", "reactants": "C", "product": "CC", "reaction_class": 3}}
    with pytest.raises(ValueError):
        module.evaluate(gt, {}, backend=backend)
    with pytest.raises(ValueError):
        module.evaluate(gt, {"a": {"id": "a", "candidates": ["C"], "reaction_class": 2}}, backend=backend)
    with pytest.raises(ValueError):
        module.evaluate(gt, {"a": {"id": "a", "candidates": ["C"], "product": "CO"}}, backend=backend)


def test_thresholds_and_strict_inequality():
    n = 5007
    assert int(0.83483 * n + 0.5) == 4180
    assert __import__("math").floor(0.82 * 1.03 * n) + 1 == 4229
    assert 4229 - 4180 == 49
    assert 4228 / n <= 0.82 * 1.03 < 4229 / n


@pytest.mark.skipif(canon_module._Chem is None, reason="native RDKit blocked on this host")
def test_native_and_wasm_backends_agree():
    samples = [
        "N.CO", "[CH3:1][OH:2].N", "F[C@H](Cl)Br", "F[C@@H](Cl)Br",
        "C(=O)(OC(C)(C)C)OC(=O)OC(C)(C)C", "[Na+:1].[Cl-:2]",
        "C1CC", "", "CC(=O)O.CCO", "[NH2:1][c:2]1[cH:3]cccc1",
    ]
    native = canon_module.canonicalize_many(samples, backend="rdkit")
    wasm = canon_module.canonicalize_many(samples, backend="wasm")
    assert native == wasm


def test_official_evaluator_replica_agrees_with_unified_scorer():
    """The faithful port of UAlign's evaluate_answer.py must match our scorer."""
    spec3 = importlib.util.spec_from_file_location(
        "run_official_eval", ROOT / "scripts" / "run_official_eval.py"
    )
    official = importlib.util.module_from_spec(spec3)
    spec3.loader.exec_module(official)
    answers = [
        {"query": "N.CO>>CNO", "answer": ["C.N", "C", "N.CO"]},
        {"query": "C>>CC", "answer": ["C", "C", "C"]},
        {"query": "[CH3:1][OH:2]>>CO", "answer": ["CO", "C", "O"]},
    ]
    official_topk, official_hits = official.compute_topk_accuracy(answers, beam=10)
    gt = {str(i): {"id": str(i), "reactants": a["query"].split(">>")[0]} for i, a in enumerate(answers)}
    pred = {
        str(i): {"id": str(i), "candidates": a["answer"]}
        for i, a in enumerate(answers)
    }
    unified, rows = module.evaluate(gt, pred, duplicate_policy="raw", backend="wasm")
    for k in (1, 3, 5, 10):
        assert official_topk[k - 1] == unified["topk_fraction"][str(k)]
    assert [int(h[2]) for h in official_hits] == [r["top3_correct"] for r in rows]


def test_real_ground_truth_if_present():
    """When the frozen real split is present, enforce its integrity."""
    path = ROOT / "real" / "ground_truth.jsonl"
    if not path.exists():
        pytest.skip("real ground truth not built yet")
    gt = module.read_jsonl(path)
    assert len(gt) == 5007
    assert len({str(v["id"]) for v in gt.values()}) == 5007
    assert all("reaction_class" in v and "reactants" in v for v in gt.values())
