"""Dev-only fitting, confirmation ablations and a pre-test lock."""
import csv, json, random
from multiprocessing import Pool
from center_risk import root, reports, sha, features, fit, ranked, metrics, lock
from run_official_eval import canonicalize_many
from smiles_canon import _canonical_native

data = root/'data/upstream/ualign/drive/Data/USPTO-50K'
key = 'reactants>reagents>production'

def views(split,mode):
    src = data/f'canonicalized_raw_{split}.csv'
    expected = sha(src)
    groups = []
    for name in ['fusion_'+split+'_base','fusion_'+split+'_alt_adapter','center_'+split+'_'+mode]:
        doc = json.loads((root/f'work/{name}.json').read_text())
        assert doc['data']==expected
        if name.startswith('center'):
            assert doc['weights']==sha(root/f'models/center/{mode}.pt')
            assert doc['code']==sha(root/'scripts/center_decode.py')
        else:
            assert doc['base']==sha(root/'models/our_model/our_class_known.pth')
            assert doc['adapter']==sha(root/'models/atom_adapter/adapter.pt')
            assert doc['code']==sha(root/'scripts/fusion_decode.py')
        groups.append(doc['answer'])
    return list(zip(*groups,strict=True))

def evaluate(ids,groups,lookup,truth,oldranks):
    ranks = {}
    result = {}
    for name,lists in groups.items():
        assert len(ids)==len(lists)
        ranks[name] = [next((k for k,s in enumerate(row,1) if lookup[s]==truth[i]),0)
                       for i,row in zip(ids,lists)]
        assert all(len(set(row))==len(row)<=10 for row in lists)
        result[name] = metrics(ranks[name],oldranks)
        result[name]['changed_sets3'] = sum(set(u[:3])!=set(v[:3]) for u,v in zip(groups['old'],lists))
        print(name,[result[name][str(k)]['hits'] for k in (1,3,5,10)],result[name]['3'],flush=True)
    assert ranks['old']==oldranks
    return ranks,result

def write_csv(path,ids,ranks):
    with path.open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['idx',*ranks])
        w.writerows(zip(ids,*ranks.values()))

def main():
    if lock.exists(): raise FileExistsError(lock)
    prior = json.loads((root/'reports/fusion_lock.json').read_text())
    files = dict(prior['files'])
    assert all(sha(root/f)==h for f,h in files.items())
    with (data/'canonicalized_raw_val.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert sha(data/'canonicalized_raw_val.csv')==prior['validation_sha256']
    dev = sorted(random.Random(2026).sample(range(5001),1000))
    hold = sorted(set(range(5001))-set(dev))
    runs = {m:views('val',m) for m in ('joint','control')}
    runs['two'] = [v[:2] for v in runs['joint']]
    for group in runs.values():
        assert len(group)==len(rows)==5001
        for i,v in enumerate(group):
            for r in v:
                assert r['idx']==i and r['query']=='>>'+rows[i][key].split('>>')[1]
                assert r['rxn_class']==int(rows[i]['class'])
    gold = [r[key].split('>>')[0] for r in rows]
    strings = sorted(set(gold).union(s for g in runs.values() for v in g for a in v for s in a['answer']))
    with Pool(5) as pool:
        lookup = dict(zip(strings,pool.map(_canonical_native,strings,chunksize=128)))
    truth = [lookup[g] for g in gold]
    assert all(truth)
    groups = {'old':[ranked(runs['joint'][i],None,'old') for i in hold]}
    models = {}
    for name,g in runs.items():
        examples = [(x,int(lookup[s]==truth[i])) for i in dev for s,x in features(g[i]).items()]
        model = models[name] = fit(examples)
        if name!='two':
            groups[name+'_alone'] = [g[i][-1]['answer'] for i in hold]
        for policy in ['equal','free','strict','risk']:
            groups[name+'_'+policy] = [ranked(g[i],model,policy) for i in hold]
    for policy in ('risk','strict'):
        groups['swap_control_'+policy] = [ranked(runs['control'][i],models['joint'],policy) for i in hold]
    with (root/'reports/fusion_validation.csv').open() as f:
        previous = {int(r['idx']):int(r['final']) for r in csv.DictReader(f)}
    assert sorted(previous)==hold
    ranks,stats = evaluate(hold,groups,lookup,truth,[previous[i] for i in hold])
    write_csv(reports/'validation.csv',hold,ranks)
    # Fixed risk budget. Strict companion is always retained.
    risk = stats['joint_risk']['3']
    selected = 'risk' if risk['net']>0 and risk['loss']<=len(hold)*.01 else 'strict'
    for f in ['reports/fusion_lock.json','reports/fusion_metrics.json','reports/fusion_validation.csv',
              'scripts/center_model.py','scripts/center_decode.py','scripts/center_risk.py',
              'scripts/center_validate.py','scripts/center_test.py','reports/fusion_test.csv','reports/split_overlap.json','models/center/joint.pt','models/center/control.pt',
              'reports/center/control.json','reports/center/joint.json','reports/center/validation.csv',
              'predictions/fusion/0-5007.json','predictions/fusion_evidence.zip']:
        files[f]=sha(root/f)
    with lock.open('x') as f:
        json.dump(dict(selected=selected,dev=1000,confirmation=stats,models=models,
                       evidence={f.name:sha(f) for f in (root/'work').glob('*_val_*.json')},files=files,seed=2026,validation=prior['validation_sha256']),f,indent=2)
    print('Locked',selected)

if __name__=='__main__':
    main()

