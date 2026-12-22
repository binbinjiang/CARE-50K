"""Run both branches afresh using the frozen validation decision."""
import json
from fusion_decode import branch, root, sha, data, rdBase, torch

from fusion_rank import fuse

def main():
    lockfile=root/'reports/fusion_lock.json'
    cfg=json.loads(lockfile.read_text())
    for path,expected in cfg['files'].items():
        if sha(root/path)!=expected:
            raise ValueError(f'Frozen file changed: {path}')
    target=root/'predictions/fusion/0-5007.json'
    if target.exists():
        raise FileExistsError(target)
    # No earlier predictions and no ground-truth scoring in this process.
    a=branch('test','base')
    b=branch('test','alt_adapter')
    assert len(a)==len(b)==5007
    rows=[fuse(a[i],b[i],cfg['weight'],cfg['tail']) for i in range(5007)]
    meta=dict(lock=sha(lockfile),data=sha(data/'canonicalized_raw_test.csv'),
              branches={m:sha(root/f'work/fusion_test_{m}.json') for m in ('base','alt_adapter')},
              command='python scripts/fusion_infer.py',torch=torch.__version__,rdkit=rdBase.rdkitVersion,
              seed=2026,beams=10,max_len=400,weight=cfg['weight'],tail=cfg['tail'])
    target.parent.mkdir(exist_ok=True)
    with target.open('x') as f:
        json.dump(dict(args=meta,answer=rows),f)
    print(meta)

if __name__=='__main__':
    main()

