"""Export only product,class for the frozen evaluation, without reference reactants."""
import csv,json
from pathlib import Path
from center_risk import root,sha

def main():
    source=root/'data/upstream/ualign/drive/Data/USPTO-50K/canonicalized_raw_test.csv'
    if sha(source)!=json.loads((root/'reports/release/metrics.json').read_bytes())['test']:
        raise ValueError('Unexpected test set')
    with source.open(encoding='utf8') as f:
        rows=[(r['reactants>reagents>production'].split('>>')[1],r['class']) for r in csv.DictReader(f)]
    if len(rows)!=5007: raise ValueError(len(rows))
    dst=root/'work/products_release.csv'
    dst.parent.mkdir(exist_ok=True)
    with dst.open('x',encoding='utf8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['product','class'])
        writer.writerows(rows)

if __name__=='__main__':
    main()
