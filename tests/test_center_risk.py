import random
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from center_risk import ranked, scores, metrics, features

def row(s):
    return dict(idx=0,query='>>C',rxn_class=1,answer=list(s),prob=[-i for i in range(len(s))])

class Tests(unittest.TestCase):
    def test_protection(self):
        rng = random.Random(10)
        for i in range(1000):
            views = [row(rng.sample(range(16),rng.randrange(1,11))) for _ in range(3)]
            model = {'w':[rng.uniform(-1,1) for _ in range(24)],'bias':0}
            old = ranked(views,None,'old')
            for policy in ['strict','risk']:
                r = ranked(views,model,policy)
                self.assertTrue(len(set(r))==len(r)<=10)
                self.assertLessEqual(len(set(old[:3])-set(r[:3])),int(policy=='risk'))

    def test_gate(self):
        a,b,c = row('abc'),row('da'),row('da')
        values = dict(a=.65,b=.18,c=.01,d=.15)
        with patch('center_risk.scores',return_value=values):
            self.assertEqual(ranked([a,b,c],{},'risk')[:3],list('abd'))
            self.assertEqual(ranked([a,b,c],{},'strict')[:3],list('abc'))
            self.assertEqual(ranked([a,b,a],{},'risk')[:3],list('abc'))
            values['c'] = .09
            self.assertEqual(ranked([a,b,c],{},'risk')[:3],list('abc'))
            values.update(c=.03,d=.04)
            self.assertEqual(ranked([a,b,c],{},'risk')[:3],list('abc'))

    def test_alignment(self):
        with self.assertRaises(AssertionError):
            features([row('ac'),dict(row('ca'),idx=2)])
        with self.assertRaises(AssertionError):
            features([row('aa'),row('bb')])

    def test_paired(self):
        m = metrics([0,2,3,4],[1,0,10,4])['3']
        self.assertEqual((m['gain'],m['loss'],m['net']),(2,1,1))

if __name__=='__main__':
    unittest.main()
