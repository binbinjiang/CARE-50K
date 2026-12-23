"""Mapping-free agreement of predicted edits with the same five candidates for all runs."""
import json, sys
from multiprocessing import Pool
import numpy as np
import torch
from site_data import fp, unmapped, edits, read, cache, weights, seeds, RDLogger, logs, sha, root
from site_train import SiteEdits, pack, batch
from center_validate import views
from center_risk import verify, ranked, scores

def descriptors(row):
    product,answers = row
    info = {}
    p = fp(unmapped(product),info)
    # A count deficit is shared by indistinguishable atom neighborhoods.
    neighborhoods = [(h,[i for i,r in atoms if r==1]) for h,atoms in info.items()]
    items = []
    for s in answers:
        mol = unmapped(s)
        if mol is None:
            items.append(None)
            continue
        r = fp(mol)
        deficits = [(idx,(p[h]-r[h])/p[h]) for h,idx in neighborhoods if idx and p[h]>r[h]]
        items.append((edits(p,r),deficits))
    return items

def inputs(split):
    cfg = verify()
    if split=='test':
        from site_rank import check
        check()
        prior = json.loads((root/'predictions/center/heldout.json').read_text())['answer']
        history = json.loads((root/'reports/center/test.json').read_text())
        assert sha(root/'work/center_test_joint.json')==history['third']
        assert sha(root/'predictions/center/heldout.json')==history['predictions']
    else:
        assert split=='val'
        for f,h in cfg['evidence'].items(): assert sha(root/'work'/f)==h
    rows = read(split)
    candidates,base = [],[]
    model = cfg['models']['joint']
    for i,v in enumerate(views(split,'joint')):
        prod,cls,_ = rows[i]
        assert v[0]['query']=='>>'+prod and v[0]['rxn_class']==cls and v[0]['idx']==i
        order = ranked(v,model,'risk')
        if split=='test': assert prior[i]['answer']==order
        candidates.append(order)
        values = scores(v,model)
        base.append([float(np.log(values[s]/(1-values[s]))) for s in order[:5]]+[0.]*(5-len(order)))
    assert len(rows)==len(candidates)
    return rows,candidates,np.array(base)

def matrices(rows,candidates,workers=5):
    from scipy.sparse import csr_matrix
    vocab = {tuple(k):i for i,k in enumerate(json.loads((weights/'vocab.json').read_text()))}
    pairs = [(r[0],a[:5]) for r,a in zip(rows,candidates,strict=True)]
    if workers:
        with Pool(workers) as pool: ds = pool.map(descriptors,pairs,chunksize=64)
    else: ds = list(map(descriptors,pairs))
    n = len(rows)
    miss = np.zeros((n,5,2),dtype=np.float32)
    er,ec,ar,ac,av = [],[],[],[],[]
    offset = 0
    for i,items in enumerate(ds):
        for j,item in enumerate(items):
            if item is None:
                miss[i,j] = [20,20]
                continue
            changes,deficits = item
            for e in changes:
                if e in vocab:
                    er.append(i*5+j)
                    ec.append(vocab[e])
                else: miss[i,j,e[0]]+=1
            for ids,part in deficits:
                for k in ids:
                    ar.append(i*5+j)
                    ac.append(offset+k)
                    av.append(part)
        offset+=unmapped(rows[i][0]).GetNumAtoms()
    a = csr_matrix((np.ones(len(er),dtype=np.float32),(er,ec)),shape=(n*5,len(vocab)))
    b = csr_matrix((np.float32(av),(ar,ac)),shape=(n*5,offset))
    return a,b,miss

@torch.no_grad()
def extract(d,matrices,tag):
    net = SiteEdits()
    net.load_state_dict(torch.load(weights/(tag+'.pt'),map_location='cpu'))
    net.cuda().eval()
    E,A,miss = matrices
    n = len(d['length'])
    assert A.shape[1]==len(d['h'])
    sites,edit,ids = [],[],[]
    for j in range(0,n,192):
        h,mask,cls,_,_ = batch(d,np.arange(j,min(n,j+192)))
        a,z = net(h,mask,cls)
        sites.append(a[mask].cpu())
        edit.append(z.cpu())
        ids.append(a.masked_fill(~mask,-torch.inf).argmax(-1).cpu())
    a = torch.cat(sites).numpy()
    z = torch.cat(edit).numpy()
    # Remove class-weight shift; clip extreme logits before summing evidence.
    prob = 1/(1+5*np.exp(-a.clip(-15,15)))
    nr = np.repeat(np.arange(n),5)
    mean = np.add.reduceat(prob,d['start'].cpu().numpy())
    unexplained = mean[nr]-A@prob
    inactive = A@(1-prob)
    cov = (A@prob)/(mean[nr]+.01)
    sums = np.zeros(n*5,dtype=np.float32)
    bad = np.zeros_like(sums)
    m = E.tocoo()
    logit = z[m.row//5,m.col]-np.log(12.)
    np.add.at(sums,m.row,logit.clip(-5,5))
    np.add.at(bad,m.row,np.minimum(logit+2.,0.).clip(-4,0))
    numbers = np.asarray(E.sum(1)).ravel()
    signal = np.stack([sums/10,bad/10,numbers/10,*miss.reshape(-1,2).T,
                       unexplained,inactive/5,cov],axis=-1).reshape(n,5,-1)
    return signal,torch.cat(ids).numpy()

def main(split):
    RDLogger.DisableLog('rdApp.*')
    rows,orders,base = inputs(split)
    d = pack(split)
    assert len(rows)==len(d['length'])
    mats = matrices(rows,orders)
    arrays = dict(base=base)
    for seed in seeds:
        stats = json.loads((logs/f'train{seed}.json').read_text())
        assert stats['source']==sha(root/'scripts/site_train.py') and stats['vocab']==sha(weights/'vocab.json')
        for run in stats['pair']:
            tag = run['tag']
            assert run['weights']==sha(weights/(tag+'.pt'))
            arrays[tag],arrays[tag+'_index'] = extract(d,mats,tag)
            print(tag,flush=True)
    np.savez_compressed(cache/(split+'.npz'),**arrays)
    (cache/(split+'.json')).write_text(json.dumps(orders))

if __name__=='__main__':
    main(sys.argv[1])
