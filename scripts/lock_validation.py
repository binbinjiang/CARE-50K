"""Compare fixed validation rows, lock the inference policy before test."""
import csv, hashlib, json, random
from pathlib import Path
from run_official_eval import compute_topk_accuracy

root = Path(__file__).resolve().parents[1]
path = root/"data/upstream/ualign/drive/Data/USPTO-50K/canonicalized_raw_val.csv"
rows = list(csv.DictReader(path.open(encoding="utf8")))
ids = sorted(random.Random(2026).sample(range(len(rows)),1000))
scores = {}
for name in ("base_one","ft_one","ft_extra"):
    d = json.loads((root/f"work/{name}.json").read_text())
    meta = d["args"]
    assert meta["data_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert [a["idx"] for a in d["answer"]] == ids
    if name=="ft_one":
        ft = meta
    elif name=="ft_extra":
        assert all(ft[k]==meta[k] for k in ft)
    for a,i in zip(d["answer"],ids):
        query = rows[i]["reactants>reagents>production"]
        assert a["query"]==">>"+query.split(">>")[1] and int(rows[i]["class"])==a["rxn_class"]
        a["query"] = query
    _, hits = compute_topk_accuracy(d["answer"],3,backend="rdkit")
    scores[name] = sum(x[2] for x in hits)
    print(name,scores[name])
choice = dict(n=1000,seed=2026,top3=scores,extra_rows=meta["extra_view_rows"],
              script_sha256=meta["script_sha256"],checkpoint_sha256=meta["checkpoint_sha256"],
              validation_sha256=meta["data_sha256"],
              gap=1.5 if scores["ft_extra"]>scores["ft_one"] else 0)
if max(scores["ft_one"],scores["ft_extra"]) < scores["base_one"]:
    raise SystemExit("Validation regression; stop before test")
with (root/"reports/validation_choice.json").open("x") as f:
    json.dump(choice,f,indent=2)
