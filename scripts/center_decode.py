"""Generate a third complementary view without reactants or mapping features."""
import csv, json, sys
from center_model import make, out, data, reports, root, key, sha, torch, Chem
from gpu_decode import InferenceDataset, col_fn_inference, beam_search_batch, rerank_predictions
from utils.chemistry_parse import clear_map_number
from tqdm import tqdm

def third_view(query):
    mol = Chem.MolFromSmiles(clear_map_number(query.split('>>')[1]))
    if len(Chem.GetMolFrags(mol))>1:
        return InferenceDataset.get_augmented_products(None,query)
    dist = Chem.GetDistanceMatrix(mol)
    far = int(dist[0].argmax())
    start = int(dist[[0,far]].min(axis=0).argmax())
    return [Chem.MolToSmiles(mol,rootedAtAtom=start)]

class Third(InferenceDataset):
    def get_augmented_products(self,query):
        return third_view(query)

@torch.inference_mode()
def run_batch(model,tok,inputs,ids):
    ds = Third([inputs[i][0] for i in ids],ids,[inputs[i][1] for i in ids],aug_time=1)
    g,begin,*_ = col_fn_inference([ds[k] for k in range(len(ds))])
    pred,prob = beam_search_batch(model,tok,g.cuda(),torch.device('cuda'),begin,400,size=10)
    result = []
    for k,i in enumerate(ids):
        ans,logp = rerank_predictions(pred[k:k+1],prob[k:k+1])
        result.append(dict(idx=i,query=inputs[i][0],rxn_class=inputs[i][1],answer=ans,prob=logp))
    return result

def predict(inputs,mode):
    model,tok = make(mode)
    ids = sorted(range(len(inputs)),key=lambda i:len(inputs[i][0]))
    result = []
    for j in tqdm(range(0,len(ids),64)):
        keys = ids[j:j+64]
        try:
            result.extend(run_batch(model,tok,inputs,keys))
            continue
        except torch.cuda.OutOfMemoryError:
            pass
        torch.cuda.empty_cache()
        for k in range(0,len(keys),16):
            result.extend(run_batch(model,tok,inputs,keys[k:k+16]))
    return sorted(result,key=lambda r:r['idx'])

def main(split,mode):
    assert split in ('test','val') and mode in ('joint','control')
    if split=='test':
        from center_risk import verify
        verify()
        assert mode=='joint'
    dst = root/f'work/center_{split}_{mode}.json'
    if dst.exists(): raise FileExistsError(dst)
    src = data/f'canonicalized_raw_{split}.csv'
    with src.open() as f:
        inputs = [('>>'+r[key].split('>>')[1],int(r['class'])) for r in csv.DictReader(f)]
    weights = sha(out/(mode+'.pt'))
    assert weights==json.loads((reports/(mode+'.json')).read_text())['weights']
    result = predict(inputs,mode)
    with dst.open('x') as f:
        json.dump(dict(weights=weights,code=sha(__file__),data=sha(src),mode=mode,answer=result),f)

if __name__=='__main__':
    main(*sys.argv[1:])
