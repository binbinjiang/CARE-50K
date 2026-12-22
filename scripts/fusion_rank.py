"""Protected fusion of two beam lists. Scores are relative log support, not probabilities."""
import math

def fuse(a,b,weight,tail,protect=True):
    if any(a[k]!=b[k] for k in ('idx','query','rxn_class')):
        raise ValueError('Mismatched product, class or index')
    x,y = a['answer'], b['answer']
    def support(row):
        p = row['prob']
        return {s:math.exp(v-p[0]) for s,v in zip(row['answer'],p)}
    u,v = support(a),support(b)
    items = list(dict.fromkeys(x+y))
    def score(s,w):
        return (1-w)*u.get(s,0.)+w*v.get(s,0.)
    def rank(pool,w):
        return sorted(pool,key=lambda s:-score(s,w))
    if protect:
        # Sort within each protected block, then diversify remaining slots.
        first = rank(x[:3],weight)
        middle = rank(x[3:5],weight)
        order = first+middle+rank([s for s in items if s not in x[:5]],tail)
        assert set(x[:3])<=set(order[:3]) and set(x[:5])<=set(order[:5])
    else:
        order = rank(items,weight)
    order = order[:10]
    return dict(idx=a['idx'],query=a['query'],rxn_class=a['rxn_class'],answer=order,
                prob=[math.log(max(1e-30,score(s,weight if i<5 else tail)))
                      for i,s in enumerate(order)])

