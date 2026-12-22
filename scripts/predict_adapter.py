"""Use a trained adapter on an unlabeled CSV with product,class columns."""
import argparse
import csv
import json
from pathlib import Path

from atom_adapter import base, build, decode, fix_seed, out, sha
from safe_rank import reorder

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preserve-top3", action="store_true")
    args = parser.parse_args()
    stats = json.loads((out/"training.json").read_text())
    if (sha(base/"our_class_known.pth") != stats["base_sha256"] or
            sha(out/"adapter.pt") != stats["adapter_sha256"]):
        raise ValueError("Checkpoint mismatch")
    with args.input.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    inputs = []
    for i, row in enumerate(rows):
        smi, cls = row["product"].strip(), int(row["class"])
        if not smi or ">" in smi or cls not in range(1,11):
            raise ValueError(f"Invalid product or class at row {i+2}")
        inputs.append((">>"+smi,cls))
    fix_seed(2026)
    model, tok = build(out/"adapter.pt")
    answers = decode(model,tok,inputs,list(range(len(inputs))),1)
    if args.preserve_top3:
        del model
        model, tok = build()  # zero residual reproduces frozen baseline
        baseline = decode(model,tok,inputs,list(range(len(inputs))),1)
        answers = {i:reorder(baseline[i],answers[i]) for i in baseline}
    with args.output.open("x",encoding="utf8") as f:
        json.dump(dict(adapter_sha256=stats["adapter_sha256"], preserve_top3=args.preserve_top3,
                       answer=[answers[i] for i in range(len(inputs))]),f)

if __name__ == "__main__":
    main()

