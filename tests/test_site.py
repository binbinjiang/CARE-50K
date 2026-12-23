import json,sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from site_final import apply,swap,verify,logs,output,seeds,root,choice,sha
from site_rank import rerank

class SiteTests(unittest.TestCase):
    def test_changes(self):
        rng = np.random.default_rng(2026)
        length = np.arange(1000)%11
        vals = rng.normal(size=(1000,5))
        for margin in (0.,.75):
            c = swap(vals,length,margin)
            for n,s,code in zip(length,vals,c):
                order = list(range(1,n+1))
                r = apply(order,code)
                self.assertLessEqual(len(set(r[:3])-set(order[:3])),1)
                if code:
                    low,high = divmod(int(code),10)
                    self.assertGreater(s[high-1]-s[low-1],margin)
                ranks = rerank(np.arange(n+1),code).tolist()
                self.assertEqual(ranks,[0]+[r.index(k)+1 for k in order])

    def test_locked(self):
        cfg = verify()
        self.assertEqual(cfg['seeds'],seeds)
        self.assertEqual(json.loads((output/'swaps.json').read_text())['freeze'],sha(choice))
        for s in seeds:
            a,b = json.loads((logs/f'train{s}.json').read_text())['pair']
            for k in ('n','params','batch','init','order','epochs','seed','data'):
                self.assertEqual(a[k],b[k])
            self.assertNotEqual(a['weights'],b['weights'])
            self.assertGreater(a['coef'],b['coef'])

    def test_top_sets(self):
        old = json.loads((root/'predictions/center/heldout.json').read_text())['answer']
        new = json.loads((output/'final.json').read_text())
        self.assertEqual(len(new),5007)
        for x,y in zip(old,new,strict=True):
            for key in ('answer','conservative'):
                self.assertEqual(x['idx'],y['idx'])
                self.assertEqual(x['answer'][:1],y[key][:1])
                self.assertEqual(set(x['answer'][:5]),set(y[key][:5]))
                self.assertEqual(x['answer'][5:],y[key][5:])
                self.assertLessEqual(len(set(x['answer'][:3])-set(y[key][:3])),1)

if __name__=='__main__':
    unittest.main()
