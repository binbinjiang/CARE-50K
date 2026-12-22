"""Independent inference. Only product strings and reaction classes enter the model."""
import csv, hashlib, json, pickle, random, sys
from pathlib import Path
import torch
from rdkit import RDLogger, rdBase
from tqdm import tqdm

root = Path(__file__).resolve().parents[1]
repo = root / "data/upstream/ualign/repo"
sys.path.insert(0, str(repo))
from models import PretrainModel, load_model_arch
from utils.Dataset import InferenceDataset, col_fn_inference
from utils.data_utils import fix_seed
from utils.inference_tools import beam_search_batch
from utils.rerank import rerank_predictions

def grouped(batch_size, beam, scores, belong, *payload):
    # Each owner has >= beam candidates, including retained finished beams.
    # Stable lexicographic sort by owner then descending score.
    order = torch.argsort(scores, descending=True, stable=True)
    order = order[torch.argsort(belong[order], stable=True)]
    owners = belong[order].contiguous()
    start = torch.searchsorted(owners, torch.arange(batch_size,device=scores.device))
    ix = order[(start[:,None]+torch.arange(beam,device=scores.device)).flatten()]
    return [x[ix] for x in (scores,*payload)]

def sha(file):
    with open(file,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

@torch.inference_mode()
def decode(model, tok, inputs, ids, views):
    result = {}
    ids = sorted(ids,key=lambda i:len(inputs[i][0]))
    bs = 24 // views
    for j in tqdm(range(0,len(ids),bs)):
        keys = ids[j:j+bs]
        ds = InferenceDataset([inputs[i][0] for i in keys],keys,
                              [inputs[i][1] for i in keys],aug_time=views)
        graphs, begin, *_ = col_fn_inference([ds[k] for k in range(len(ds))])
        pred, prob = beam_search_batch(model,tok,graphs.to("cuda"),torch.device("cuda"),
                                       begin,400,size=10)
        for k,i in enumerate(keys):
            sl = slice(k*views,(k+1)*views)
            ans, scores = rerank_predictions(pred[sl],prob[sl])
            result[i] = dict(idx=i,query=inputs[i][0],rxn_class=inputs[i][1],
                             answer=ans,prob=scores,views=views)
    return result

def run(mode):
    fix_seed(2026)
    RDLogger.DisableLog("rdApp.warning")
    RDLogger.DisableLog("rdApp.error")
    drive = repo.parent/"drive"
    ours = root/"models/our_model"
    official = drive/"checkpoints/USPTO-50K"
    test = mode=="test"
    split = "test" if test else "val"
    data = drive/f"Data/USPTO-50K/canonicalized_raw_{split}.csv"
    ck = official/"class_known.pth" if mode=="base" else ours/"our_class_known.pth"
    token = official/"class_known.pkl" if mode=="base" else ours/"our_tokenizer.pkl"
    with token.open("rb") as f:
        tok = pickle.load(f)
    model = PretrainModel.from_arch(token_size=tok.get_token_size(),
             model_arch=load_model_arch(repo/"model_arch/uspto_50k.json"),use_class=True)
    model.load_state_dict(torch.load(ck,map_location="cpu"),strict=True)
    model.cuda().eval()
    model._select_topk_per_batch = grouped
    with data.open() as f:
        inputs = [(">>"+r["reactants>reagents>production"].split(">>")[1],int(r["class"]))
                  for r in csv.DictReader(f)]
    ids = list(range(len(inputs))) if test else sorted(random.Random(2026).sample(range(len(inputs)),1000))
    meta = dict(checkpoint_sha256=sha(ck),data_sha256=sha(data),seed=2026,
                beams=10,max_len=400,rdkit=rdBase.rdkitVersion,torch=torch.__version__,
                script_sha256=sha(__file__),command=f"python scripts/gpu_decode.py {mode}")
    if test:
        lock = json.loads((root/"reports/validation_choice.json").read_text())
        assert all(meta[k]==lock[k] for k in ("checkpoint_sha256","script_sha256"))
        assert len(ids)==5007
    one = decode(model,tok,inputs,ids,1)
    def save(path,rows):
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_text(json.dumps(dict(args=meta,answer=[rows[i] for i in ids])))
    if not test:
        save(root/f"work/{mode}_one.json",one)
    if mode=="base":
        return
    gap = lock["gap"] if test else 1.5
    uncertain = [i for i in ids if gap and (len(one[i]["prob"])<4 or
                  one[i]["prob"][2]-one[i]["prob"][3]<gap)]
    meta.update(gap=gap,extra_view_rows=len(uncertain))
    print(meta)
    one.update(decode(model,tok,inputs,uncertain,3))
    save(root/("predictions/our_model/0-5007.json" if test else "work/ft_extra.json"),one)

if __name__=="__main__":
    assert sys.argv[1] in ("base","ft","test")
    run(sys.argv[1])
