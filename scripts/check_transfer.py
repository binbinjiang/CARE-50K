"""Audit actual parameter changes on CPU."""
import torch, json, hashlib
from pathlib import Path
from gpu_decode import grouped, PretrainModel

root = Path(__file__).resolve().parents[1]
old = root/"data/upstream/ualign/drive/checkpoints/USPTO-50K/class_known.pth"
new = root/"models/our_model/our_class_known.pth"
a,b = [torch.load(p,map_location="cpu") for p in (old,new)]
assert a.keys()==b.keys()
diff = [k for k in a if not torch.equal(a[k],b[k])]
assert diff and not any(k.startswith("encoder.") for k in diff)
assert any(k.startswith("decoder.") for k in diff)
torch.manual_seed(2026)
for n in [1,8,24]:
    owners = torch.arange(n).repeat_interleave(torch.randint(10,101,(n,)))
    owners = owners[torch.randperm(len(owners))]
    scores = torch.randperm(len(owners)).float()
    args = (n,10,scores,owners,owners,torch.arange(len(owners)))
    assert all(torch.equal(x,y) for x,y in zip(grouped(*args),PretrainModel._select_topk_per_batch(*args)))
report = dict(changed_tensors=len(diff),total_tensors=len(a),encoder_changed=0,
              decoder_changed=sum(k.startswith("decoder.") for k in diff),
              sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [old,new]},
              grouped_topk_non_tied_checks=3)
print(report)
(root/"reports/transfer_audit.json").write_text(json.dumps(report,indent=2))
