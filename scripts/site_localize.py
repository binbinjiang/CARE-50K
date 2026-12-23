"""Validation-only site localization diagnostic. Does not tune scoring."""
import numpy as np
import json
from center_model import atom_changes
from site_rank import data,key,cache,logs,csv,seeds
from site_final import verify

if __name__=='__main__':
    verify()
    with (data/'canonicalized_raw_val.csv').open() as f:
        labels=[atom_changes(*r[key].split('>>')) for r in csv.DictReader(f)]
    d = np.load(cache/'val.npz')
    assert all(1 in r for r in labels)
    out = {'n':len(labels)}
    for name in ('site','control'):
        out[name] = [sum(int(y[int(i)]==1) for y,i in zip(labels,d[name+str(s)+'_index'],strict=True))
                     for s in seeds]
    print(out)
    (logs/'localization.json').write_text(json.dumps(out,indent=2))
