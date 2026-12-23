"""Frozen candidate corrections. No training or gold labels needed by predict()."""
import csv, json, random, sys
import numpy as np
from center_risk import root, sha, verify, metrics
from center_validate import data, key, write_csv
from run_official_eval import canonicalize_many
cache = root/'work/site'
logs = root/'reports/site'
weights = root/'models/site'
lock = logs/'lock.json'
seeds = [11,29,47,71,101]

def check():
    verify()
    cfg = json.loads(lock.read_text())
    for f,h in cfg['files'].items():
        if sha(root/f)!=h: raise ValueError(f)
    return cfg

def fit(dev,y,base,X):
    # Conditional pairwise likelihood with prior ranker's log odds as a fixed offset.
    from scipy.optimize import minimize
    from scipy.special import expit
    pairs = [(i,y[i]-1,k) for i in dev if 1<=y[i]<=5 for k in range(5)
             if k!=y[i]-1 and base[i,k]!=0]
    i,j,k = np.array(pairs).T
    dx = (X[i,j]-X[i,k]).astype(float)
    b = base[i,j]-base[i,k]
    def fun(w):
        z = b+dx@w
        return np.logaddexp(0,-z).sum()+3*w@w, -dx.T@expit(-z)+6*w
    result = minimize(fun,np.zeros(X.shape[-1]),jac=True,method='L-BFGS-B')
    if not result.success: raise RuntimeError(result.message)
    return result.x

def swap(s,length,margin):
    # Keep top one and top five. At most one pair straddles the boundary.
    s = np.where(np.arange(5)[None,:]<length[:,None],s,-np.inf)
    i = np.arange(len(s))
    low = s[:,1:3].argmin(1)+1
    high = s[:,3:].argmax(1)+3
    valid = (length>=4)&(s[i,high]>s[i,low]+margin)
    return np.where(valid,10*(low+1)+high+1,0)

def rerank(r,code):
    a,b = code//10,code%10
    return np.where((code>0)&(r==a),b,np.where((code>0)&(r==b),a,r))

def apply(row,code):
    a,b = divmod(int(code),10)
    dst = row.copy()
    if code: dst[a-1],dst[b-1]=dst[b-1],dst[a-1]
    assert dst[:1]==row[:1] and set(dst[:5])==set(row[:5]) and dst[5:]==row[5:]
    return dst

def corrections(arr,coef):
    # Only feature vectors or subsets change. The risk rule, candidate set
    # and coefficients are identical in the matched comparison.
    w = np.asarray(coef['site'])
    vals = {'rank_only':arr['base']}
    for seed in seeds:
        j,c = (arr[m+str(seed)].astype(float) for m in ('site','control'))
        for m,v in [('site',j@w),('control',c@w),('refit',c@coef['control']),
                    ('no_local',j[:,:,:5]@w[:5]),('local_only',j[:,:,5:]@w[5:])]:
            vals[m+str(seed)] = arr['base']+v
    for m in ['site','control','refit','no_local','local_only']:
        vals[m] = np.mean([vals[m+str(seed)] for seed in seeds],axis=0)
    return vals

def results(r,codes,ids):
    r = r[ids]
    rr = {k:rerank(r,v[ids]).tolist() for k,v in codes.items()}
    rr['previous'] = r.tolist()
    scores = {k:metrics(v,r.tolist())['3'] for k,v in rr.items()}
    contrasts = {}
    for k in ['previous','rank_only','control','refit','no_local','local_only']:
        contrasts[k] = metrics(rr['site'],rr[k])['3']
    for k in ['control','refit','no_local','previous']:
        contrasts['paired_'+k] = [metrics(rr['site'+str(s)],rr[k if k=='previous' else k+str(s)])['3'] for s in seeds]
    return rr,dict(scores=scores,contrasts=contrasts)

def truth(split,orders):
    with (data/f'canonicalized_raw_{split}.csv').open() as f:
        gold = [r[key].split('>>')[0] for r in csv.DictReader(f)]
    assert len(gold)==len(orders)
    pool = sorted(set(gold).union(s for row in orders for s in row))
    if split=='val':
        from multiprocessing import Pool
        from smiles_canon import _canonical_native
        from rdkit import RDLogger
        RDLogger.DisableLog('rdApp.*')
        with Pool(5) as p: lookup = dict(zip(pool,p.map(_canonical_native,pool,chunksize=128)))
    else:
        lookup = dict(zip(pool,canonicalize_many(pool,backend='wasm')))
    assert all(lookup[g] for g in gold)
    return np.array([next((k+1 for k,s in enumerate(row) if lookup[s]==lookup[g]),0)
                     for g,row in zip(gold,orders)])

def load(split):
    orders = json.loads((cache/(split+'.json')).read_text())
    with np.load(cache/(split+'.npz')) as a: arr = dict(a)
    assert all(np.isfinite(v).all() for v in arr.values())
    return orders,arr,np.array(list(map(len,orders)))

def contrast(v):
    return {k:[x['net'] for x in a] if k.startswith('paired_') else a['net'] for k,a in v['contrasts'].items()}

def validate():
    verify()
    if lock.exists(): raise FileExistsError(lock)
    orders,arr,n = load('val')
    y = truth('val',orders)
    dev = sorted(random.Random(2026).sample(range(5001),1000))
    hold = sorted(set(range(5001))-set(dev))
    with (root/'reports/center/validation.csv').open() as f:
        prev = list(csv.DictReader(f))
    assert [int(r['idx']) for r in prev]==hold and [int(r['joint_risk']) for r in prev]==y[hold].tolist()
    coef = {m:fit(dev,y,arr['base'],np.mean([arr[m+str(s)] for s in seeds],axis=0)).tolist()
            for m in ['site','control']}
    print('coef',coef)
    vals = corrections(arr,coef)
    grid = {}
    for t in [0.,.25,.5,.75,1.,1.5,2.]:
        detail = metrics(rerank(y,swap(vals['site'],n,t))[dev].tolist(),y[dev].tolist())['3']
        grid[t] = detail
    margin = max(grid,key=lambda t:(grid[t]['net'],-grid[t]['loss'],t))
    print('dev',grid,'margin',margin)
    codes = {k:swap(v,n,margin) for k,v in vals.items()}
    rr,stats = results(y,codes,hold)
    print('confirmation',contrast(stats),stats['scores']['site'])
    write_csv(logs/'validation.csv',hold,rr)
    paths = [*weights.glob('*'),*logs.glob('train*.json'),logs/'validation.csv',
             root/'reports/center/lock.json',root/'reports/center/test.json',root/'reports/center/test.csv',
             root/'predictions/center/heldout.json',root/'scripts/center_risk.py',root/'scripts/center_validate.py',
             *[root/f'scripts/site_{m}.py' for m in ['data','train','features','rank']]]
    cfg = dict(seeds=seeds,coef=coef,margin=margin,dev_grid=grid,confirmation=stats,
               files={f.relative_to(root).as_posix():sha(f) for f in paths},
               val_arrays=sha(cache/'val.npz'),val_orders=sha(cache/'val.json'))
    with lock.open('x') as f: json.dump(cfg,f,indent=2)

def predict():
    cfg = check()
    orders,arr,n = load('test')
    prev = json.loads((root/'predictions/center/heldout.json').read_text())['answer']
    assert [r['answer'] for r in prev]==orders
    codes = {k:swap(v,n,cfg['margin']).tolist() for k,v in corrections(arr,cfg['coef']).items()}
    out = root/'predictions/site'
    out.mkdir(exist_ok=True)
    with (out/'changes.json').open('x') as f:
        json.dump(dict(lock=sha(lock),codes=codes),f)
    with (out/'answers.json').open('x') as f:
        json.dump([dict(idx=i,answer=apply(a,codes['site'][i])) for i,a in enumerate(orders)],f)

if __name__=='__main__':
    {'validate':validate,'predict':predict}[sys.argv[1]]()
