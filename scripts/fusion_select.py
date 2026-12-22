"""Development grid, paired confirmation and experiment freeze. Validation only."""
import csv, json, random, hashlib
from pathlib import Path
from multiprocessing import Pool
from fusion_rank import fuse
from run_official_eval import canonicalize_many
from smiles_canon import _canonical_native
from safe_rank import reorder

root = Path(__file__).resolve().parents[1]
val = root/'data/upstream/ualign/drive/Data/USPTO-50K/canonicalized_raw_val.csv'
files = ['models/our_model/our_class_known.pth','models/our_model/our_tokenizer.pkl',
         'models/atom_adapter/adapter.pt','scripts/atom_adapter.py','scripts/gpu_decode.py',
         'scripts/fusion_decode.py','scripts/fusion_rank.py','scripts/fusion_select.py',
         'scripts/fusion_infer.py','scripts/run_official_eval.py','src/smiles_canon.py']
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(mode,rows):
    doc=json.loads((root/f'work/fusion_val_{mode}.json').read_text())
    assert doc['mode']==mode and doc['code']==sha(root/'scripts/fusion_decode.py')
    assert doc['data']==sha(val) and doc['adapter']==sha(root/files[2]) and doc['base']==sha(root/files[0])
    answers=doc['answer']
    assert len(answers)==len(rows)==5001
    for i,(r,a) in enumerate(zip(rows,answers)):
        assert a['idx']==i and a['rxn_class']==int(r['class'])
        assert a['query']=='>>'+r['reactants>reagents>production'].split('>>')[1]
    return answers

def metrics(ranks):
    return {**{str(k):sum(0<r<=k for r in ranks) for k in (1,3,5,10)},
            'mrr10':round(sum(1/r for r in ranks if r)/len(ranks),7)}

def main():
    with val.open(encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    a,b,c=[read(m,rows) for m in ('base','alt_adapter','alt')]
    dev=sorted(random.Random(2026).sample(range(5001),1000))
    hold=sorted(set(range(5001))-set(dev))
    old=json.loads((root/'models/atom_adapter/validation.json').read_text())
    assert [r['idx'] for r in old]==dev
    gold=[r['reactants>reagents>production'].split('>>')[0] for r in rows]
    strings=sorted(set(gold).union(s for group in (a,b,c,old) for r in group for s in r['answer']))
    with Pool(5) as pool:
        lookup=dict(zip(strings,pool.map(_canonical_native,strings,chunksize=100)))
    truth=[lookup[g] for g in gold]
    assert all(truth)
    def rank(i,row):
        return next((k for k,s in enumerate(row['answer'][:10],1) if lookup[s]==truth[i]),0)
    def combo(ids,branch,w,t,protect=True):
        return [rank(i,fuse(a[i],branch[i],w,t,protect)) for i in ids]
    grid=[]
    for w in (0,.2,.35,.5,.65):
        for t in (0,.1,.25,.5):
            grid.append(dict(weight=w,tail=t,**metrics(combo(dev,b,w,t))))
    # Independent blocks: prefer first-hit accuracy, then coverage, then MRR.
    chosen=max(grid,key=lambda r:(r['1'],r['10'],r['mrr10']))
    w,t=chosen['weight'],chosen['tail']
    development=dict(baseline=metrics([rank(i,a[i]) for i in dev]),
                     original_adapter=metrics([rank(i,r) for i,r in zip(dev,old)]),
                     previous_safe=metrics([rank(i,reorder(a[i],r)) for i,r in zip(dev,old)]),grid=grid)
    print('dev',chosen)
    scores=dict(baseline=[rank(i,a[i]) for i in hold],
                alternate_only=[rank(i,c[i]) for i in hold],
                alternate_adapter=[rank(i,b[i]) for i in hold],
                fusion_without_adapter=combo(hold,c,w,t),
                unprotected=combo(hold,b,w,t,False),
                protected=combo(hold,b,w,t))
    original,proposed=map(metrics,(scores['baseline'],scores['protected']))
    # Predeclared conservative fallback for first place and tail separately.
    if proposed['1']<=original['1']:
        w=0
    if proposed['10']<=original['10']:
        t=0
    scores['final']=combo(hold,b,w,t)
    assert all(not (0<x<=3) or 0<y<=3 for x,y in zip(scores['baseline'],scores['final']))
    result={k:metrics(v) for k,v in scores.items()}
    print('confirmation',result)
    with (root/'reports/fusion_validation.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['idx',*scores])
        writer.writerows(zip(hold,*scores.values()))
    lock=dict(weight=w,tail=t,development=development,dev_choice=chosen,confirm=result,
              validation_sha256=sha(val),dev_n=len(dev),confirm_n=len(hold),seed=2026,
              files={p:sha(root/p) for p in files})
    with (root/'reports/fusion_lock.json').open('x') as f:
        json.dump(lock,f,indent=2)

if __name__=='__main__':
    main()

