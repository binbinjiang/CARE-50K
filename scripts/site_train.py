"""Paired seed training of the edit adapter on cached graph encoder outputs."""
import hashlib, json
import torch
from torch import nn
from torch.nn import functional as F
from site_data import cache, logs, weights, seeds, fix_seed, sha, N, root, data

class SiteEdits(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.Sequential(nn.LayerNorm(512),nn.Linear(512,128))
        self.cls = nn.Embedding(11,128)
        self.context = nn.Sequential(nn.LayerNorm(128),nn.Linear(128,128),nn.SiLU())
        self.site = nn.Sequential(nn.Linear(128,64),nn.SiLU(),nn.Linear(64,1))
        self.readout = nn.Sequential(nn.LayerNorm(256),nn.Linear(256,256),nn.SiLU(),
                                     nn.Dropout(.15),nn.Linear(256,N))
        nn.init.constant_(self.readout[-1].bias,-3.)

    def forward(self,h,mask,cls):
        x = self.down(h)+self.cls(cls)[:,None]
        x = x + self.context(x)
        a = self.site(x).squeeze(-1)
        gate = torch.softmax(a.masked_fill(~mask,-torch.inf)*.65,dim=1)
        local = (x*gate.unsqueeze(-1)).sum(1)
        avg = (x*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
        return a,self.readout(torch.cat((local,avg),-1))

def pack(split):
    d = torch.load(cache/f'{split}.pt',map_location='cpu')
    assert d['code']==sha(root/'scripts/site_data.py')
    assert d['source']==sha(data/f'canonicalized_raw_{split}.csv')
    return device(d)

def device(d):
    d['start'] = d['sizes'].cumsum(0)-d['sizes']
    d['length'] = d['sizes'].numpy()
    return {k:v.cuda() if torch.is_tensor(v) else v for k,v in d.items()}

def batch(d,ii):
    n = int(d['length'][ii].max())
    ids = torch.as_tensor(ii,device='cuda')
    steps = torch.arange(n,device='cuda')[None]
    mask = steps<d['sizes'][ids,None]
    index = (d['start'][ids,None]+steps).masked_fill(~mask,0)
    return d['h'][index].float(), mask, d['cls'][ids], d['labels'][index].float(), ids

def train(d,seed,supervised):
    import numpy as np
    tag = ('site' if supervised else 'control')+str(seed)
    fix_seed(seed)
    m = SiteEdits().cuda()
    init = hashlib.sha256(b''.join(t.detach().cpu().numpy().tobytes() for t in m.parameters())).hexdigest()
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01,fused=True)
    epochs,bs = 8,192
    n = len(d['length'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*((n+bs-1)//bs),eta_min=.0001)
    hist = []
    pos = torch.tensor(12.,device='cuda')
    wp = torch.tensor(5.,device='cuda')
    order = hashlib.sha256()
    for epoch in range(epochs):
        idx = rng.permutation(n)
        order.update(idx.tobytes())
        total = torch.zeros(3,device='cuda')
        for j in range(0,n,bs):
            h,mask,c,y,ids = batch(d,idx[j:j+bs])
            a,ed = m(h,mask,c)
            valid = mask & (y>=0)
            loc = F.binary_cross_entropy_with_logits(a,y.clamp_min(0),pos_weight=wp,reduction='none')
            loc = (loc*valid).sum()/valid.sum()
            env = F.binary_cross_entropy_with_logits(ed,d['edits'][ids].float(),pos_weight=pos)
            loss = env+(.045 if supervised else 0.)*loc
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),1.)
            opt.step()
            sched.step()
            total += torch.stack([loss.detach(),env.detach(),loc.detach()])*len(ids)
        assert torch.isfinite(total).all()
        hist.append((total/n).tolist())
        print(tag,epoch+1,hist[-1],flush=True)
    file = weights/(tag+'.pt')
    with file.open('xb') as f: torch.save(m.state_dict(),f)
    return dict(seed=seed,supervised=supervised,n=n,epochs=epochs,batch=bs,init=init,order=order.hexdigest(),
                coef=.045 if supervised else 0.,params=sum(p.numel() for p in m.parameters()),
                epoch_mean_total_edit_site=hist,weights=sha(file),data=d['source'],tag=tag)

if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=True
    d = pack('train')
    assert len(d['sizes'])==40004
    for seed in seeds:
        pair = [train(d,seed,on) for on in [True,False]]
        assert all(pair[0][k]==pair[1][k] for k in ('init','order','params'))
        with (logs/f'train{seed}.json').open('x') as f:
            json.dump(dict(pair=pair,source=sha(__file__),vocab=sha(weights/'vocab.json'),
                           gpu=torch.cuda.get_device_name(),torch=torch.__version__),f,indent=2)
