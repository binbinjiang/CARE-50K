"""Post-lock audit, no filtering or candidate generation."""
from pathlib import Path
import hashlib, json, csv
from rdkit import Chem
from multiprocessing import Pool

root = Path(__file__).resolve().parents[1]
data = root/"data/upstream/ualign/drive/Data/USPTO-50K"

def canonical(s):
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        raise ValueError("Invalid split molecule")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, isomericSmiles=True)

def pair(row):
    left,right = row["reactants>reagents>production"].split(">>")
    return canonical(right), canonical(left)

if __name__=="__main__":
    assert (root/"reports/validation_choice.json").is_file()
    report = {"sha256":{},"counts":{}}
    splits = {}
    with Pool(4) as pool:
        for part in ["train","val","test"]:
            for prefix in ("raw","canonicalized_raw"):
                path = data/f"{prefix}_{part}.csv"
                report["sha256"][path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
            with path.open() as f:
                splits[part] = pool.map(pair,csv.DictReader(f),chunksize=128)
            report["counts"][part]=len(splits[part])
    overlap = set()
    for part in ["train","val"]:
        pairs=set(splits[part])
        overlap.update(i for i,x in enumerate(splits["test"]) if x in pairs)
        products={p for p,r in pairs}
        report[part]={"test_rows_with_same_product":sum(p in products for p,r in splits["test"]),
                      "test_rows_with_same_reaction":sum(x in pairs for x in splits["test"])}
    report["overlap_indices"] = sorted(overlap)
    report["upstream_training_exposure"]="Unknown outside supplied splits"
    print(report)
    (root/"reports/split_overlap.json").write_text(json.dumps(report,indent=2))
