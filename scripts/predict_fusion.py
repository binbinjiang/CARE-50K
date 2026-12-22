"""Predict unlabeled products with the frozen two-branch architecture."""
import argparse, csv, json
from pathlib import Path
from fusion_decode import alternate, standard, InferenceDataset, Chem, build, decode, root, out, fix_seed, sha
from fusion_rank import fuse

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("products",type=Path,help="CSV with product,class headers")
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    lock=root/'reports/fusion_lock.json'
    cfg=json.loads(lock.read_text())
    for file,expected in cfg['files'].items():
        if sha(root/file)!=expected:
            raise ValueError(f'File differs from validated version: {file}')
    with args.products.open(encoding='utf-8-sig') as f:
        inputs=[]
        for i,row in enumerate(csv.DictReader(f),2):
            product=row['product'].strip()
            cls=int(row['class'])
            if not product or '>' in product or not 1<=cls<=10 or Chem.MolFromSmiles(product) is None:
                raise ValueError(f'Invalid product or class at line {i}')
            inputs.append(('>>'+product,cls))
    if not inputs:
        raise ValueError('Empty product list')
    ids=list(range(len(inputs)))
    def run(weights,view):
        fix_seed(2026)
        model,tok=build(weights)
        InferenceDataset.get_augmented_products=view
        try:
            return decode(model,tok,inputs,ids,1)
        finally:
            InferenceDataset.get_augmented_products=standard
    a=run(None,standard)
    b=run(out/'adapter.pt',alternate)
    rows=[fuse(a[i],b[i],cfg['weight'],cfg['tail']) for i in ids]
    with args.output.open('x',encoding='utf8') as f:
        json.dump(dict(lock_sha256=sha(lock),answer=rows),f)

if __name__=='__main__':
    main()

