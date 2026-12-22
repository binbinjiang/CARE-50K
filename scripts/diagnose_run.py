"""Post-score sensitivity checks. Never used for model selection."""
import csv, json, hashlib
from pathlib import Path
from collections import Counter
from run_official_eval import canonicalize_many

root = Path(__file__).resolve().parents[1]
reports = root/"reports"
overlap = set(json.loads((reports/"split_overlap.json").read_text())["overlap_indices"])
pred = root/"predictions/our_model/0-5007.json"
ans = json.loads(pred.read_text())["answer"]
with (reports/"our_model_per_sample.csv").open() as f:
    rows = list(csv.DictReader(f))
assert len(rows)==len(ans)==5007
with (root/"data/upstream/ualign/drive/Data/USPTO-50K/canonicalized_raw_test.csv").open() as f:
    labels = [r["reactants>reagents>production"].split(">>")[0] for r in csv.DictReader(f)]
pool = labels+[s for a in ans for s in a["answer"][:10]]
lookup = dict(zip(pool,canonicalize_many(pool,backend="wasm")))
hits = 0
for i,a in enumerate(ans):
    assert i==a["idx"]==int(rows[i]["row"])
    unique = list(dict.fromkeys(lookup[s] for s in a["answer"][:10] if lookup[s]))
    hits += lookup[labels[i]] in unique[:3]
def count(ids):
    return dict(n=len(ids),our=sum(int(rows[i]["our_top3_correct"]) for i in ids),
                released=sum(int(rows[i]["released_top3_correct"]) for i in ids))
report = dict(prediction_sha256=hashlib.sha256(pred.read_bytes()).hexdigest(),
              top3_dedup=hits,changes=Counter(r["delta_top3"] for r in rows),
              full=count(range(len(rows))),overlap=count(overlap),
              disjoint=count(set(range(len(rows)))-overlap))
print(report)
(reports/"our_model_diagnostics.json").write_text(json.dumps(report,indent=2))
