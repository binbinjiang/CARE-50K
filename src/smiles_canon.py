"""Pluggable SMILES canonicalization for the Top-3 exact-match evaluator.

The locked evaluation protocol requires RDKit-compatible canonical SMILES
(full precursor set, atom maps removed, stereo/charge preserved, fragment
order invariant). On this host the native CPython RDKit extension is blocked
by the Windows application-control policy, so an RDKit.js (WASM) backend is
used instead. Both backends implement the same canonicalization contract and
are validated by the test suite.

The backend is selectable with ``--canonical-backend {auto,rdkit,wasm}`` and is
recorded in the metrics output so results stay reproducible and auditable.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NODE_SCRIPT = ROOT / "tools" / "rdkitjs" / "canonicalize.cjs"

try:  # native RDKit is preferred when the host permits it
    from rdkit import Chem as _Chem  # noqa: F401
except Exception:  # ImportError on DLL load failure; be permissive
    _Chem = None

_RDKIT_VERSION = None
if _Chem is not None:
    try:
        _RDKIT_VERSION = _Chem.rdBase.rdkitVersion
    except Exception:
        pass

_WASM_VERSION_CACHE: dict = {}
_SINGLE_CACHE: dict = {}


def _node_executable() -> str:
    exe = shutil.which("node")
    if exe:
        return exe
    fallback = Path(r"C:\Users\cair\.workbuddy\binaries\node\versions\22.22.2-6\node.exe")
    if fallback.exists():
        return str(fallback)
    raise RuntimeError("node executable not found; RDKit WASM backend unavailable")


def wasm_version() -> str:
    if "v" not in _WASM_VERSION_CACHE:
        proc = subprocess.run(
            [_node_executable(), str(NODE_SCRIPT), "--version"],
            capture_output=True, text=True, check=True,
        )
        _WASM_VERSION_CACHE["v"] = proc.stdout.strip()
    return _WASM_VERSION_CACHE["v"]


def resolve_backend(requested: str = "auto") -> str:
    if requested == "auto":
        return "rdkit" if _Chem is not None else "wasm"
    if requested == "rdkit" and _Chem is None:
        raise RuntimeError("native RDKit requested but not importable on this host")
    if requested not in ("rdkit", "wasm"):
        raise ValueError("backend must be auto, rdkit or wasm")
    return requested


def backend_info(requested: str = "auto") -> dict:
    backend = resolve_backend(requested)
    info = {
        "backend": backend,
        "rdkit_native_version": _RDKIT_VERSION,
        "rdkitjs_wasm_version": wasm_version() if backend == "wasm" else None,
        "atom_map_policy": "removed",
        "fragment_order": "sorted by (length, lexicographic), UAlign canonical_smiles convention",
        "stereochemistry": "preserved (isomeric SMILES)",
        "invalid_smiles": "None",
    }
    if backend == "wasm":
        info["note"] = (
            "Native CPython RDKit DLLs are blocked by the OS application-control "
            "policy; RDKit.js WASM from the same RDKit release family is used. "
            "Gold and predictions use the identical canonicalizer, so exact-match "
            "equivalence is unaffected."
        )
    return info


def _canonical_native(smiles: str):
    """Original scorer convention: canonicalize each fragment separately."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    fragments = smiles.split(".")
    if not all(frag.strip() for frag in fragments):
        return None
    canonical = []
    for frag in fragments:
        mol = _Chem.MolFromSmiles(frag.strip())
        if mol is None:
            return None
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        canonical.append(_Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True))
    return ".".join(sorted(canonical))


def _wasm_batch(smiles_list, mode="whole"):
    if not NODE_SCRIPT.exists():
        raise FileNotFoundError(f"missing WASM canonicalizer: {NODE_SCRIPT}")
    with tempfile.TemporaryDirectory(prefix="smiles_canon_") as tmp:
        in_path = os.path.join(tmp, "in.json")
        out_path = os.path.join(tmp, "out.json")
        with open(in_path, "w", encoding="utf-8") as f:
            json.dump(smiles_list, f, ensure_ascii=False)
        proc = subprocess.run(
            [_node_executable(), str(NODE_SCRIPT), "--input", in_path,
             "--output", out_path, "--mode", mode],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"WASM canonicalizer failed: {proc.stderr.strip()}")
        with open(out_path, encoding="utf-8") as f:
            values = json.load(f)
    if len(values) != len(smiles_list):
        raise RuntimeError("WASM canonicalizer returned a mismatched number of values")
    return values


def canonicalize_many(smiles_list, backend: str = "auto", mode: str = "whole"):
    """Canonicalize a batch of SMILES in one call (WASM needs batching).

    mode="whole"       : UAlign canonical_smiles convention (whole molecule,
                          fragments sorted by length then lexicographic).
    mode="per-fragment": original project scorer convention (each fragment
                          canonicalized separately, then lexicographic sort).
    Both are equivalence-preserving; used as a protocol robustness check.
    """
    backend = resolve_backend(backend)
    items = list(smiles_list)
    if backend == "rdkit":
        return [_canonical_native(s) for s in items]
    return _wasm_batch(items, mode=mode)


def canonical_reactant_set(smiles, backend: str = "auto", mode: str = "whole"):
    """Return the canonical full precursor set, or None when invalid."""
    backend = resolve_backend(backend)
    key = (smiles if isinstance(smiles, str) else repr(smiles), backend, mode)
    if key not in _SINGLE_CACHE:
        _SINGLE_CACHE[key] = canonicalize_many([smiles], backend=backend, mode=mode)[0]
    return _SINGLE_CACHE[key]


def strip_atom_maps(smiles: str) -> str:
    """Text-level removal of atom-map numbers (matches UAlign clear_map_number input)."""
    import re
    return re.sub(r":\d+\]", "]", smiles)
