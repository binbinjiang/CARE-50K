"""Unlabeled inference. Emit frozen experimental predictions and strict companion."""
import argparse, csv, json
from pathlib import Path
from fusion_decode import alternate, standard, InferenceDataset, Chem, build, decode, out, fix_seed
from center_decode import predict
from center_risk import ranked, verify, sha, lock

def connected(query):
    return len(Chem.GetMolFrags(Chem.MolFromSmiles(query.split(">>")[1])))==1

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('products',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    cfg = verify()
    if args.output.exists(): raise FileExistsError(args.output)
    inputs = []
    with args.products.open(encoding='utf-8-sig') as f:
        for i,row in enumerate(csv.DictReader(f),2):
            product = row['product'].strip()
            cls = int(row['class'])
            if not product or '>' in product or not 1<=cls<=10 or Chem.MolFromSmiles(product) is None:
                raise ValueError(f'Invalid product or class at line {i}')
            inputs.append(('>>'+product,cls))
    if not inputs: raise ValueError('Empty product list')
    def run(weights,view):
        fix_seed(2026)
        model,tok = build(weights)
        InferenceDataset.get_augmented_products = view
        try:
            return decode(model,tok,inputs,list(range(len(inputs))),1)
        finally:
            InferenceDataset.get_augmented_products = standard
    a = run(None,standard)
    b = run(out/'adapter.pt',alternate)
    # The frozen third-view benchmark handles connected products only.
    # For multi-fragment products keep the validated two-view ranking.
    ids = [i for i,(q,_) in enumerate(inputs) if connected(q)]
    c = {}
    if ids:
        for i,row in zip(ids,predict([inputs[i] for i in ids],"joint"),strict=True):
            c[i] = dict(row,idx=i)
    rows = []
    for i in range(len(inputs)):
        if i not in c:
            order = ranked([a[i],b[i]],None,"old")
            rows.append(dict(idx=i,query=a[i]["query"],rxn_class=a[i]["rxn_class"],
                             answer=order,strict=order,fallback="disconnected"))
            continue
        row = c[i]
        v = a[i],b[i],row
        rows.append(dict(idx=i,query=row['query'],rxn_class=row['rxn_class'],
                         answer=ranked(v,cfg['models']['joint'],cfg['selected']),
                         strict=ranked(v,cfg['models']['joint'],'strict')))
    with args.output.open('x',encoding='utf8') as f:
        json.dump(dict(lock=sha(lock),selected=cfg['selected'],answer=rows),f)

if __name__=='__main__':
    main()

