"""Auxiliary supervised atom gate. Reactants enter training and label audits only."""
import csv, json, sys
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from atom_adapter import (AtomAdapter, build, data, base, root, key, fix_seed, sha,
                          RDLogger, RetroDataset, col_fn_retro, load_data, generate_tgt_mask)
from rdkit import Chem

out = root/'models/center'
reports = root/'reports/center'

def atom_changes(reac, prod):
    # Mapped product atoms incident to changed bonds, including leaving groups.
    # Ignore maps absent or ambiguous in either graph.
    def parse(smiles):
        mol = Chem.MolFromSmiles(smiles)
        ids = [a.GetAtomMapNum() for a in mol.GetAtoms()]
        bonds = {}
        for b in mol.GetBonds():
            u,v = ids[b.GetBeginAtomIdx()],ids[b.GetEndAtomIdx()]
            bonds[tuple(sorted((u,v)))] = b.GetBondTypeAsDouble()
        return ids,bonds
    r,x = parse(reac)
    p,y = parse(prod)
    changed = {i for pair in x.keys() | y.keys() if x.get(pair)!=y.get(pair) for i in pair}
    return [int(i in changed) if i and r.count(i)==p.count(i)==1 else -1 for i in p]

class Labeled(RetroDataset):
    def remap_reac_prod(self, reac, prod):
        r,p = super().remap_reac_prod(reac,prod)
        self.target = atom_changes(r,p)
        return r,p

    def __getitem__(self, i):
        item = super().__getitem__(i)
        assert item[0]['num_nodes']==len(self.target)
        return item,torch.tensor(self.target)

def batch(items):
    rows,labels = zip(*items)
    g,tokens = col_fn_retro(rows)
    y = nn.utils.rnn.pad_sequence(labels,batch_first=True,padding_value=-1)
    assert y.shape==g.batch_mask.shape
    return g,tokens,y

class CenterAdapter(AtomAdapter):
    def __init__(self):
        super().__init__()
        self.site = nn.Sequential(nn.Linear(512+32,96), nn.SiLU(), nn.Linear(96,1))

    def forward(self,memory,pad,classes):
        valid = (~pad).unsqueeze(-1)
        h = self.norm(memory)
        z = self.down(h)
        avg = (z*valid).sum(1,keepdim=True)/valid.sum(1,keepdim=True)
        cls = self.cls(classes)[:,None,:].expand_as(z)
        gate = torch.sigmoid(self.context(z-avg)+cls)
        self.logits = self.site(torch.cat([h,cls],-1)).squeeze(-1)
        # Site confidence controls residual strength, never replaces the base.
        scale = 0.5 + self.logits.sigmoid().unsqueeze(-1)
        return memory + self.up(F.silu(z)*gate*scale)*valid

def make(mode,load=True):
    fix_seed(2026)
    RDLogger.DisableLog('rdApp.*')
    m,tok = build()
    m.adapter = CenterAdapter().cuda()
    if load:
        m.adapter.load_state_dict(torch.load(out/(mode+'.pt'),map_location='cpu'))
    return m.eval(),tok

def loader(split):
    r,p,c = load_data(data,split)
    ds = Labeled(p,r,rxn_cls=c,aug_prob=0.5 if split=='train' else 0.)
    return DataLoader(ds,batch_size=48,shuffle=split=='train',num_workers=4,collate_fn=batch)

@torch.no_grad()
def audit(m):
    counts = dict(positive=0,labeled=0,with_sites=0,hit1=0,hit3=0)
    for g,_,y in loader('val'):
        m.encode(g.cuda())
        scores = m.adapter.logits.cpu().masked_fill(y<0,-torch.inf)
        top = y.gather(1,scores.topk(3,dim=1).indices)
        counts['positive']+=int((y==1).sum())
        counts['labeled']+=int((y>=0).sum())
        counts['with_sites']+=int((y==1).any(1).sum())
        counts['hit1']+=int((top[:,0]==1).sum())
        counts['hit3']+=int((top==1).any(1).sum())
    return counts

def train(mode):
    coef = {'joint':0.12,'control':0.0}[mode]
    model,tok = make(mode,False)
    model.adapter.train()
    stream = loader('train')
    opt = torch.optim.AdamW(model.adapter.parameters(),lr=0.0005)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,len(stream))
    pad = tok.token2idx['<PAD>']
    weights = torch.tensor(6.,device='cuda')
    losses = []
    for j,(g,seq,y) in enumerate(stream,1):
        ids = torch.tensor(tok.encode2d(seq,pad_token='<PAD>'),device='cuda')
        x = ids[:,:-1]
        pm,mask = generate_tgt_mask(x,tok,device='cuda')
        logits = model(g.cuda(),x,mask,pm)
        gen = F.cross_entropy(logits.transpose(1,2),ids[:,1:],ignore_index=pad)
        y = y.cuda()
        ok = y>=0
        site = F.binary_cross_entropy_with_logits(model.adapter.logits[ok],y[ok].float(),pos_weight=weights)
        opt.zero_grad(set_to_none=True)
        (gen+coef*site).backward()
        nn.utils.clip_grad_norm_(model.adapter.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        losses.append([gen.item(),site.item()])
        if j%100==0 or j==1: print(mode,j,losses[-1],flush=True)
    out.mkdir(exist_ok=True)
    reports.mkdir(parents=True,exist_ok=True)
    target = out/(mode+'.pt')
    with target.open('xb') as f: torch.save(model.adapter.state_dict(),f)
    stats = dict(mode=mode,aux_weight=coef,positive_weight=6,seed=2026,n=len(stream.dataset),
                 batches=len(stream),parameters=sum(p.numel() for p in model.adapter.parameters()),
                 base=sha(base/'our_class_known.pth'),source=sha(__file__),weights=sha(target),
                 train=sha(data/'canonicalized_raw_train.csv'),gpu=torch.cuda.get_device_name(),
                 means=torch.tensor(losses).mean(0).tolist(),validation_sites=audit(model.eval()))
    print(stats,flush=True)
    (reports/(mode+'.json')).write_text(json.dumps(stats,indent=2))

if __name__=='__main__':
    train(sys.argv[1])

