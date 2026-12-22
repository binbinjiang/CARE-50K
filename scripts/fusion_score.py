"""Windows WASM audit and paired evaluation of frozen fusion output."""
import csv, json, math
from fusion_select import root, sha
from fusion_rank import fuse
from run_official_eval import canonicalize_many
from smiles_canon import wasm_version

def main():
    path=root/'predictions/fusion/0-5007.json'
    reports=root/'reports'
    lock=reports/'fusion_lock.json'
    cfg=json.loads(lock.read_text())
    doc=json.loads(path.read_text())
    meta=doc['args']
    test=root/'data/upstream/ualign/drive/Data/USPTO-50K/canonicalized_raw_test.csv'
    assert sha(lock)==meta['lock'] and sha(test)==meta['data']
    assert all(sha(root/p)==v for p,v in cfg['files'].items())
    def read(mode):
        f=root/f'work/fusion_test_{mode}.json'
        assert sha(f)==meta['branches'][mode]
        return json.loads(f.read_text())['answer']
    a,b=read('base'),read('alt_adapter')
    final=doc['answer']
    with test.open(encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==len(final)==len(a)==len(b)==5007
    gold=[]
    for i,(row,item) in enumerate(zip(rows,final)):
        g,p=row['reactants>reagents>production'].split('>>')
        assert item['idx']==i and item['query']=='>>'+p and int(row['class'])==item['rxn_class']
        replay=fuse(a[i],b[i],cfg['weight'],cfg['tail'])
        assert replay['answer']==item['answer']
        gold.append(g)
    previous=root/'predictions/our_model/0-5007.json'
    assert sha(previous)==json.loads((reports/'our_model_diagnostics.json').read_text())['prediction_sha256']
    old=json.loads(previous.read_text())['answer']
    assert len(old)==len(final)
    branches={'previous':old,'fresh_base':a,'fusion':final}
    pool=sorted(set(gold).union(s for group in branches.values() for r in group for s in r['answer']))
    lookup=dict(zip(pool,canonicalize_many(pool,backend='wasm')))
    assert all(lookup[g] for g in gold)
    def rank(i,r,dedup=False):
        assert i==r['idx']
        candidates=[lookup[s] for s in r['answer'][:10]]
        if dedup:
            candidates=list(dict.fromkeys(s for s in candidates if s))
        return next((k for k,s in enumerate(candidates,1) if s==lookup[gold[i]]),0)
    ranks={k:[rank(i,r) for i,r in enumerate(group)] for k,group in branches.items()}
    def hit(v,k):
        return int(0<v<=k)
    def stats(v):
        return {**{str(k):sum(hit(r,k) for r in v) for k in (1,3,5,10)},
                'mrr10':sum(1/r for r in v if r)/len(v)}
    results={n:stats(v) for n,v in ranks.items()}
    changes={}
    for k in (1,3,5,10):
        d=[hit(y,k)-hit(x,k) for x,y in zip(ranks['previous'],ranks['fusion'])]
        g,l=d.count(1),d.count(-1)
        n=g+l
        p=min(1.,2*sum(math.comb(n,i) for i in range(min(g,l)+1))/2**n)
        changes[k]=dict(gained=g,lost=l,net=g-l,paired_exact_p=p)
    count=results['fusion']['3']
    relative={n:100*(count/5007/v-1) for n,v in [('MEGAN',.82),('GraphRetro',.815)]}
    overlap=set(json.loads((reports/'split_overlap.json').read_text())['overlap_indices'])
    summary=dict(n=5007,aligned=5007,metrics=results,vs_previous=changes,
                 no_top3_regression=count>=4365,top3_margin=count-4229,
                 relative_pct=relative,numerical_pass=count>=4229 and min(relative.values())>3,
                 top3_dedup=sum(hit(rank(i,r,True),3) for i,r in enumerate(final)),
                 outside_overlap=stats([r for i,r in enumerate(ranks['fusion']) if i not in overlap]),
                 rows_with_new_candidates=sum(bool(set(r['answer'])-set(x['answer'])) for r,x in zip(final,a)),
                 changed_first=sum(r['answer'][:1]!=x['answer'][:1] for r,x in zip(final,a)),
                 hash=sha(path),wasm=wasm_version(),midterm_split_verified=False,
                 score_sha256=sha(root/'scripts/fusion_score.py'))
    with (reports/'fusion_test.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['idx',*ranks])
        w.writerows(zip(range(len(rows)),*ranks.values()))
    (reports/'fusion_metrics.json').write_text(json.dumps(summary,indent=2))
    print(summary)

if __name__=='__main__':
    main()

