"""Final center coverage rule and prespecified controls, separate from pilot."""
import sys,json,csv
import numpy as np
from site_rank import (root,logs,cache,lock,sha,check,seeds,load,swap,apply,rerank,metrics,
                       write_csv)
choice = logs/'coverage.json'
output = root/'predictions/site'

def codes(arr,n,alpha,margin):
    # Column 7: predicted site mass covered by deficits in radius-one atom environments.
    # Same transformation for supervised and no-supervision models.
    base = arr['base']
    result = {'rank_only':swap(base,n,margin),'previous':np.zeros(len(n),dtype=int)}
    for m in ('site','control'):
        scores = []
        for s in seeds:
            f = arr[m+str(s)][:,:,7].astype(float)
            assert np.all((f>=0)&(f<=1.0001))
            adjusted = base + alpha*np.log(.05+f)
            result[m+str(s)] = swap(adjusted,n,margin)
            scores.append(adjusted)
        result[m] = swap(np.mean(scores,axis=0),n,margin)
    return result

def summarize(y,cc,ids):
    rr = {name:rerank(y,v)[ids].tolist() for name,v in cc.items()}
    contrasts = {}
    for m in ['previous','rank_only','control']:
        paired = [metrics(rr['site'+str(s)],rr[m+str(s) if m=='control' else m])['3'] for s in seeds]
        contrasts[m] = dict(ensemble=metrics(rr['site'],rr[m])['3'],paired=paired)
    return rr,dict(scores={k:metrics(v,rr['previous'])['3'] for k,v in rr.items()},
                   swaps={k:int(np.count_nonzero(v[ids])) for k,v in cc.items()},comparisons=contrasts)

def freeze():
    check()
    with (logs/'validation.csv').open() as f: r=list(csv.DictReader(f))
    ids = [int(i['idx']) for i in r]
    a,arr,n = load('val')
    y = np.zeros(len(n),dtype=int)
    y[ids] = [int(i['previous']) for i in r]
    plan = {'primary':0.,'conservative':.75}
    results = {}
    for policy,t in plan.items():
        rr,res = summarize(y,codes(arr,n,.25,t),ids)
        write_csv(logs/('val_'+policy+'.csv'),ids,rr)
        results[policy] = res
        print(policy,{k:[i['net'] for i in v['paired']] for k,v in res['comparisons'].items()})
    tracked = [lock,root/'scripts/site_final.py',logs/'validation.csv',*logs.glob('val_*.csv')]
    with choice.open('x') as f:
        json.dump(dict(alpha=.25,margins=plan,seeds=seeds,validation=results,
                       files={p.relative_to(root).as_posix():sha(p) for p in tracked}),f,indent=2)

def verify():
    check()
    cfg = json.loads(choice.read_text())
    assert cfg['seeds']==seeds
    for f,h in cfg['files'].items():
        if sha(root/f)!=h: raise ValueError(f)
    return cfg

def predict():
    cfg=verify()
    orders,arr,n=load('test')
    prior=json.loads((root/'predictions/center/heldout.json').read_text())['answer']
    assert [r['answer'] for r in prior]==orders and len(orders)==5007
    variants = {p:{m:c.tolist() for m,c in codes(arr,n,cfg['alpha'],t).items()}
                for p,t in cfg['margins'].items()}
    output.mkdir(exist_ok=True)
    with (output/'swaps.json').open('x') as f:
        json.dump(dict(freeze=sha(choice),variants=variants),f)
    with (output/'final.json').open('x') as f:
        json.dump([dict(idx=i,answer=apply(order,variants['primary']['site'][i]),
                        conservative=apply(order,variants['conservative']['site'][i]))
                   for i,order in enumerate(orders)],f)

if __name__=='__main__':
    {'freeze':freeze,'predict':predict}[sys.argv[1]]()
