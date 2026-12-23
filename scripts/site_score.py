"""Replay all swaps and score after freezing; paired resampling uses reactions, not seeds."""
import csv,json
import numpy as np
from site_final import (choice,verify,output,logs,root,cache,sha,seeds,apply,codes,
                        summarize,write_csv,metrics,load)
from site_rank import truth,data
from smiles_canon import wasm_version

def paired(rr,m,indices):
    def hit(k):
        v = np.array(rr[k])[indices]
        return ((v>0)&(v<=3)).astype(float)
    deltas = np.array([hit('site'+str(s))-hit(m+str(s) if m=='control' else m) for s in seeds])
    # Leave together the five predictions for each row. Exact multinomial
    # sampling of the empirical distribution of seed-averaged row changes.
    u,f = np.unique(deltas.mean(axis=0),return_counts=True)
    rng = np.random.default_rng(202612)
    boot = rng.multinomial(len(indices),f/f.sum(),size=20000)@u
    diffs = deltas.sum(axis=1)
    return dict(mean_net=float(diffs.mean()),sd_net=float(diffs.std(ddof=1)),
                positive=int((diffs>0).sum()),zero=int((diffs==0).sum()),
                paired_row_bootstrap95_pp=(np.quantile(boot,[.025,.975])*100/len(indices)).tolist())

def main():
    cfg = verify()
    orders,arr,n = load('test')
    doc = json.loads((output/'swaps.json').read_text())
    final = json.loads((output/'final.json').read_text())
    assert doc['freeze']==sha(choice)
    prior = json.loads((root/'predictions/center/heldout.json').read_text())['answer']
    assert [r['answer'] for r in prior]==orders
    assert len(final)==len(orders)==5007
    for p,t in cfg['margins'].items():
        cc = codes(arr,n,cfg['alpha'],t)
        assert doc['variants'][p]=={m:v.tolist() for m,v in cc.items()}
        for i,v in enumerate(final):
            assert v['idx']==i
            assert v['answer' if p=='primary' else p]==apply(orders[i],cc['site'][i])
    # Gold labels first enter the test comparison here.
    y = truth('test',orders)
    with (root/'reports/center/test.csv').open() as f:
        prev = list(csv.DictReader(f))
    assert y.tolist()==[int(r['selected']) for r in prev]
    old = [int(r['old']) for r in prev]
    overlap = set(json.loads((root/'reports/split_overlap.json').read_text())['overlap_indices'])
    full = list(range(5007))
    kept = sorted(set(full)-overlap)
    assert len(kept)==4950
    results = {}
    for policy,variant in doc['variants'].items():
        rr,res = summarize(y,{k:np.array(v) for k,v in variant.items()},full)
        write_csv(logs/('test_'+policy+'.csv'),full,rr)
        res['vs_main'] = metrics(rr['site'],old)
        res['vs_previous'] = metrics(rr['site'],rr['previous'])
        res['seeds_vs_main'] = [metrics(rr['site'+str(s)],old)['3'] for s in seeds]
        for k in ['1','5','10']:
            assert res['vs_previous'][k]['gain']==res['vs_previous'][k]['loss']==0
        res['bootstrap'] = {m:paired(rr,m,full) for m in ('previous','control','rank_only')}
        res['without_overlap'] = {k:metrics([v[i] for i in kept],[rr['previous'][i] for i in kept])['3']
                                  for k,v in rr.items()}
        results[policy]=res
        print(policy,res['vs_previous'],res['bootstrap'])
        print({m:v['hits'] for m,v in res['scores'].items()})
    digest = {p.name:sha(p) for p in (choice,output/'final.json',output/'swaps.json',cache/'test.npz',
                                        cache/'test.json',data/'canonicalized_raw_test.csv')}
    (logs/'results.json').write_text(json.dumps(dict(results=results,sha=digest,wasm=wasm_version()),indent=2))

if __name__=='__main__':
    main()
