"""Paired validation only. No access to test examples or test predictions."""
import csv
import json
import random
from atom_adapter import AtomAdapter, base, data, key, out, root, sha
from run_official_eval import compute_topk_accuracy
from safe_rank import reorder
import torch

def check_layer():
    torch.manual_seed(2026)
    layer = AtomAdapter()
    memory = torch.randn(2,4,512)
    mask = torch.tensor([[False,False,True,True],[False]*4])
    classes = torch.tensor([1,2])
    assert torch.equal(layer(memory,mask,classes),memory)
    layer.load_state_dict(torch.load(out/'adapter.pt',map_location='cpu'))
    actual = layer(memory,mask,classes)
    assert torch.equal(actual[mask],memory[mask])
    assert not torch.equal(actual[~mask],memory[~mask])
    assert not torch.equal(actual,layer(memory,mask,classes.flip(0)))
    changed = memory.clone()
    changed[mask] = 100
    assert torch.allclose(layer(changed,mask,classes)[~mask],actual[~mask])

def compare():
    check_layer()
    stats = json.loads((out/'training.json').read_text())
    ref = json.loads((root/'work/ft_one.json').read_text())
    val = data/'canonicalized_raw_val.csv'
    assert sha(base/'our_class_known.pth') == stats['base_sha256'] == ref['args']['checkpoint_sha256']
    assert sha(out/'adapter.pt') == stats['adapter_sha256']
    assert sha(val) == ref['args']['data_sha256']
    assert sha(root/'scripts/gpu_decode.py') == ref['args']['script_sha256']
    with val.open() as f:
        rows = list(csv.DictReader(f))
    ids = sorted(random.Random(2026).sample(range(len(rows)),1000))
    trial = json.loads((out/'validation.json').read_text())
    summary = dict(n=len(ids),split='val',seed=2026,base=stats['base_sha256'],
                   adapter=stats['adapter_sha256'],val_sha256=sha(val))
    ranks = []
    safe = [reorder(a,b) for a,b in zip(ref['answer'],trial)]
    for a,b in zip(ref['answer'],safe):
        assert sorted(a['answer'][:3]) == sorted(b['answer'][:3])
        assert a['answer'][3:] == b['answer'][3:]
    for name,answers in [('baseline',ref['answer']),('adapted',trial),('reranked',safe)]:
        assert [a['idx'] for a in answers]==ids
        for a,i in zip(answers,ids):
            assert a['query']=='>>'+rows[i][key].split('>>')[1]
            assert int(a['rxn_class'])==int(rows[i]['class'])
            a['query']=rows[i][key]
        acc,hits = compute_topk_accuracy(answers,10,backend='rdkit')
        summary[name] = {str(k):round(len(ids)*acc[k-1]) for k in (1,3,5,10)}
        ranks.append([hit[3] for hit in hits])
    with (out/'paired.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['validation_idx','baseline_rank','adapter_rank','reranked_rank'])
        writer.writerows(zip(ids,*ranks))
    deltas = [int(0<b<=3)-int(0<a<=3) for a,b in zip(*ranks[:2])]
    assert all((0<a<=3)==(0<b<=3) for a,b in zip(ranks[0],ranks[2]))
    summary['reranked_top1_gained'] = sum(a!=1 and b==1 for a,b in zip(ranks[0],ranks[2]))
    summary['reranked_top1_lost'] = sum(a==1 and b!=1 for a,b in zip(ranks[0],ranks[2]))
    summary.update(gained=deltas.count(1),lost=deltas.count(-1),net=sum(deltas))
    print(summary)
    (root/'reports/adapter_validation.json').write_text(json.dumps(summary,indent=2))

if __name__ == '__main__':
    compare()

