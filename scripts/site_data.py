"""Frozen, pre-position graph memories. No reactants are read for prediction."""
import csv, json, sys
from collections import Counter
from pathlib import Path
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from torch.utils.data import DataLoader
from center_model import atom_changes, data, root, key, build, fix_seed, sha
from utils.Dataset import col_fn_inference
from utils.graph_utils import smiles2graph
from center_risk import verify

cache = root/'work/site'
logs = root/'reports/site'
weights = root/'models/site'
seeds = (11,29,47,71,101)
N = 4096

def read(split):
    with (data/f'canonicalized_raw_{split}.csv').open() as f:
        return [(r[key].split('>>')[-1],int(r['class']),r[key].split('>>')[0] if split=='train' else None)
                for r in csv.DictReader(f)]

def unmapped(s):
    m = Chem.MolFromSmiles(s)
    if m:
        for a in m.GetAtoms(): a.SetAtomMapNum(0)
    return m

def fp(m,info=None):
    return Counter(rdMolDescriptors.GetMorganFingerprint(m,2,bitInfo=info if info is not None else {}).GetNonzeroElements())

def edits(p,r):
    return [(0,h) for h in p-r]+[(1,h) for h in r-p]

def sample(row):
    p,cls,r = row
    mol = unmapped(p)
    # Preserve node order by clearing maps inside the feature representation.
    # OGB atom/bond features omit mapping numbers. No positional encoding.
    g = smiles2graph(p,with_amap=False)
    assert g['num_nodes']==mol.GetNumAtoms()
    if r is not None:
        targets = atom_changes(r,p)
        diff = edits(fp(mol),fp(unmapped(r)))
    else:
        targets = [-1]*g['num_nodes']
        diff = []
    return ([g],p,[cls],0),targets,diff

def collate(rows):
    a,b,c = zip(*[sample(x) for x in rows])
    graph,*_ = col_fn_inference(a)
    return graph,torch.tensor(sum(b,[]),dtype=torch.int8),list(c)

@torch.no_grad()
def encode(rows,model,workers=4):
    loader = DataLoader(rows,batch_size=128,collate_fn=collate,num_workers=workers)
    nodes,targets,sizes,labels = [],[],[],[]
    for j,(graph,y,diff) in enumerate(loader):
        sizes.extend(graph.batch_mask.sum(-1).tolist())
        h,_ = model.encoder(graph.cuda())
        nodes.append(h.half().cpu())
        targets.append(y)
        labels.extend(diff)
        if j%80==0: print('cache',j,len(rows),flush=True)
    x = torch.cat(nodes)
    assert x.shape==(sum(sizes),512) and torch.isfinite(x).all()
    return dict(h=x,labels=torch.cat(targets),sizes=torch.tensor(sizes),
                cls=torch.tensor([r[1] for r in rows])),labels

def prepare(split):
    assert split in ('train','val','test')
    verify()
    if split=='test':
        from site_rank import check
        check()
    RDLogger.DisableLog('rdApp.*')
    fix_seed(11)
    for d in [cache,logs,weights]: d.mkdir(parents=True,exist_ok=True)
    model,_ = build()
    rows = read(split)
    pack,labels = encode(rows,model)
    if split=='train':
        vocab = [v for v,n in Counter(e for row in labels for e in row).most_common(N)]
        index = {v:i for i,v in enumerate(vocab)}
        y = torch.zeros((len(rows),N),dtype=torch.uint8)
        for i,row in enumerate(labels):
            y[i,[index[e] for e in row if e in index]]=1
        pack['edits'] = y
        with (weights/'vocab.json').open('x') as f: json.dump(vocab,f)
    pack['source'] = sha(data/f'canonicalized_raw_{split}.csv')
    pack['code'] = sha(__file__)
    print(split,pack['h'].shape,pack['source'])
    with (cache/(split+'.pt')).open('xb') as f: torch.save(pack,f)

if __name__=='__main__':
    prepare(sys.argv[1])
