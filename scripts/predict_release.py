"""CARE-50K release. Three fresh views, five site adapters, conservative boundary swap."""
import argparse, csv, json, math
from pathlib import Path
import numpy as np
from predict_center import (connected, alternate, standard, InferenceDataset, Chem,
                            build, decode, out, fix_seed, predict)
from center_risk import ranked, scores, root
from site_data import encode
from site_train import device
from site_features import matrices, extract
from site_final import seeds, sha, swap, apply
import time, torch
choice = root/"models/release.json"

def run(inputs):
    cfg = json.loads(choice.read_text())
    for rel,h in cfg['files'].items():
        if sha(root/rel)!=h: raise ValueError(rel)
    if list(seeds)!=cfg['seeds']: raise ValueError('seed mismatch')
    original = cfg
    def branch(weights,view):
        fix_seed(2026)
        model,tok = build(weights)
        InferenceDataset.get_augmented_products = view
        try:
            return decode(model,tok,inputs,list(range(len(inputs))),1)
        finally:
            InferenceDataset.get_augmented_products = standard
    a = branch(None,standard)
    b = branch(out/'adapter.pt',alternate)
    ids = [i for i,(q,_) in enumerate(inputs) if connected(q)]
    result = []
    for i,(q,c) in enumerate(inputs):
        old = ranked((a[i],b[i]),None,'old')
        result.append(dict(idx=i,query=q,rxn_class=c,answer=old,fallback='disconnected'))
    if not ids: return result
    third = predict([inputs[i] for i in ids],'joint')
    rows,orders,base = [],[],[]
    for i,row in zip(ids,third,strict=True):
        v = a[i],b[i],dict(row,idx=i)
        order = ranked(v,original['models']['joint'],'risk')
        vals = scores(v,original['models']['joint'])
        orders.append(order)
        base.append([math.log(vals[s]/(1-vals[s])) for s in order[:5]]+[0.]*(5-len(order)))
        rows.append((inputs[i][0][2:],inputs[i][1],None))
    model,_ = build()
    d = device(encode(rows,model,workers=0)[0])
    del model
    mats = matrices(rows,orders,workers=0)
    base = np.asarray(base)
    all_scores = []
    for seed in seeds:
        features,_ = extract(d,mats,'site'+str(seed))
        all_scores.append(base + cfg['alpha']*np.log(.05+features[:,:,7].astype(float)))
    values = np.mean(all_scores,axis=0)
    sizes = np.array(list(map(len,orders)))
    decisions = swap(values,sizes,cfg['margin'])
    for j,i in enumerate(ids):
        result[i] = dict(idx=i,query=inputs[i][0],rxn_class=inputs[i][1],answer=apply(orders[j],decisions[j]))
    return result

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('products',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    items = []
    with args.products.open(encoding='utf-8-sig') as f:
        for i,row in enumerate(csv.DictReader(f),2):
            p,c = row['product'].strip(),int(row['class'])
            if not p or '>' in p or not 1<=c<=10 or Chem.MolFromSmiles(p) is None:
                raise ValueError(f'Invalid product or class at line {i}')
            items.append(('>>'+p,c))
    if not items: raise ValueError('Empty product list')
    start = time.perf_counter()
    answer = run(items)
    with args.output.open('x',encoding='utf8') as f:
        json.dump(dict(lock=sha(choice),input_sha=sha(args.products),gpu=torch.cuda.get_device_name(),seconds=time.perf_counter()-start,answer=answer),f)
