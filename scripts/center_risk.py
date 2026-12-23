"""Candidate-level logistic risk estimates and capped top-three replacement."""
import json, math, hashlib
from pathlib import Path
from fusion_rank import fuse

root = Path(__file__).resolve().parents[1]
reports = root/'reports/center'
lock = reports/'lock.json'

def sha(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def verify():
    cfg = json.loads(lock.read_text())
    for name,digest in cfg['files'].items():
        if sha(root/name)!=digest: raise ValueError(name)
    return cfg

def features(views):
    maps = []
    for r in views:
        assert (r['idx'],r['query'],r['rxn_class'])==tuple(views[0][k] for k in ('idx','query','rxn_class'))
        assert len(r['answer'])==len(r['prob'])==len(set(r['answer']))
        maps.append({s:(j+1,max(-12.,p),max(-12.,p-r['prob'][0])) for j,(s,p) in enumerate(zip(r['answer'],r['prob']))})
    vectors = {}
    for s in dict.fromkeys(s for m in maps for s in m):
        values = [m.get(s,(99,-12.,-12.)) for m in maps]
        feat = []
        for rank,p,gap in values:
            feat.extend([1./rank,p,gap,math.exp(gap),float(rank==1),float(rank<=3),float(rank<=10)])
        feat.extend([max(v[j] for v in values) for j in (1,2)])
        feat.append(sum(v[0]<=5 for v in values)**2)
        vectors[s] = feat
    return vectors

def fit(examples):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    x,y = zip(*examples)
    reg = LogisticRegression(C=.25,max_iter=1000,tol=1e-7)
    reg.fit(np.asarray(x),np.asarray(y))
    assert reg.n_iter_[0]<1000
    return dict(w=reg.coef_[0].tolist(),bias=float(reg.intercept_[0]),n=len(y),positives=sum(y))

def scores(views,model):
    def estimate(v):
        z = model['bias']+sum(a*b for a,b in zip(model['w'],v,strict=True))
        return 1/(1+math.exp(-z))
    return {s:estimate(v) for s,v in features(views).items()}

def ranked(views,model,policy):
    old = fuse(*views[:2],.5,.1)['answer']
    if policy=='old': return old
    if policy=='equal':
        maps = [{s:math.exp(p-row['prob'][0]) for s,p in zip(row['answer'],row['prob'])} for row in views]
        values = {s:sum(m.get(s,0) for m in maps) for s in features(views)}
    else:
        values = scores(views,model)
    order = sorted(values,key=values.get,reverse=True)
    if policy in ('equal','free'): return order[:10]
    head = old[:3]
    # Only one incumbent may be replaced. Risk scores are estimates, not guarantees.
    outsiders = [s for s in order if s not in head]
    if policy=='risk' and len(head)==3 and outsiders:
        weak = min(head,key=values.get)
        best = outsiders[0]
        votes = sum(best in r['answer'][:5] for r in views)
        if votes>=2 and values[weak]<=.06 and values[best]-values[weak]>=.035:
            head[head.index(weak)] = best
    elif policy!='risk' and policy!='strict':
        raise ValueError(policy)
    if policy=='strict': assert set(old[:3])<=set(head)
    first = max(head,key=values.get)
    if values[first]-values[head[0]]>.08:
        head.remove(first)
        head.insert(0,first)
    return (head+[s for s in order if s not in head])[:10]

def hit(r,k):
    return int(0<r<=k)

def metrics(v,base):
    result = {'n':len(v),'mrr':sum(1/r for r in v if r)/len(v)}
    for k in (1,3,5,10):
        delta = [hit(y,k)-hit(x,k) for x,y in zip(base,v,strict=True)]
        g,l = delta.count(1),delta.count(-1)
        p = min(1.,2*sum(math.comb(g+l,i) for i in range(min(g,l)+1))/2**(g+l))
        result[str(k)] = dict(hits=sum(hit(y,k) for y in v),gain=g,loss=l,net=g-l,p=p)
    return result
