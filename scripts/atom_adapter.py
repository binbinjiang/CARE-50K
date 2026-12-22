"""Class-conditioned residual correction for decoder cross-attention memory."""
import json
import pickle
import random
import csv
import torch
from torch import nn
from torch.utils.data import DataLoader
from gpu_decode import root, repo, grouped, decode, sha, PretrainModel, load_model_arch, fix_seed
from utils.Dataset import RetroDataset, col_fn_retro
from utils.data_utils import load_data
from utils.mask_utils import generate_tgt_mask
from rdkit import RDLogger
from tqdm import tqdm

base = root / 'models/our_model'
data = repo.parent / 'drive/Data/USPTO-50K'
out = root / 'models/atom_adapter'
key = 'reactants>reagents>production'

class AtomAdapter(nn.Module):
    def __init__(self, dim=512, rank=32):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.down = nn.Linear(dim, rank)
        self.context = nn.Linear(rank, rank)
        self.cls = nn.Embedding(11, rank)
        self.up = nn.Linear(rank, dim, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, memory, pad, classes):
        valid = (~pad).unsqueeze(-1)
        z = self.down(self.norm(memory))
        center = (z * valid).sum(1, keepdim=True) / valid.sum(1, keepdim=True)
        gate = torch.sigmoid(self.context(z - center) + self.cls(classes)[:, None])
        delta = self.up(torch.nn.functional.silu(z) * gate)
        return memory + delta * valid

class Adapted(PretrainModel):
    def encode(self, graphs):
        memory, pad = super().encode(graphs)
        classes = graphs.node_rxn[graphs.ptr[:-1]]
        return self.adapter(memory, pad, classes), pad

def build(weights=None):
    with (base/'our_tokenizer.pkl').open('rb') as f:
        tok = pickle.load(f)
    model = Adapted.from_arch(tok.get_token_size(), load_model_arch(repo/'model_arch/uspto_50k.json'), use_class=True)
    model.load_state_dict(torch.load(base/'our_class_known.pth', map_location='cpu'))
    model.requires_grad_(False)
    model.adapter = AtomAdapter()
    if weights:
        model.adapter.load_state_dict(torch.load(weights, map_location='cpu'))
    model._select_topk_per_batch = grouped
    return model.cuda().eval(), tok

def train(model, tok):
    react, prod, cls = load_data(str(data), 'train')
    ds = RetroDataset(prod, react, rxn_cls=cls, aug_prob=0.5)
    loader = DataLoader(ds, batch_size=48, shuffle=True, num_workers=4, collate_fn=col_fn_retro)
    opt = torch.optim.AdamW(model.adapter.parameters(), lr=0.0003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(loader))
    pad = tok.token2idx['<PAD>']
    losses = []
    for graphs, seq in tqdm(loader):
        y = torch.tensor(tok.encode2d(seq, pad_token='<PAD>'), device='cuda', dtype=torch.long)
        x = y[:,:-1]
        pm, mask = generate_tgt_mask(x, tok, device='cuda')
        opt.zero_grad(set_to_none=True)
        logits = model(graphs.cuda(), x, mask, pm)
        loss = nn.functional.cross_entropy(logits.transpose(1,2), y[:,1:], ignore_index=pad)
        loss.backward()
        nn.utils.clip_grad_norm_(model.adapter.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        sched.step()
        losses.append(loss.item())
    torch.save(model.adapter.state_dict(), out/'adapter.pt')
    return dict(n_train=len(ds), steps=len(loader), mean_token_loss=sum(losses)/len(losses),
                parameters=sum(p.numel() for p in model.adapter.parameters()),
                seed=2026, batch_size=48, lr=0.0003, epochs=1, rank=32, augmentation=0.5,
                train_sha256=sha(data/'canonicalized_raw_train.csv'),
                adapter_sha256=sha(out/'adapter.pt'), base_sha256=sha(base/'our_class_known.pth'),
                script_sha256=sha(__file__))

if __name__ == '__main__':
    fix_seed(2026)
    RDLogger.DisableLog('rdApp.*')
    out.mkdir(exist_ok=False)
    model, tok = build()
    stats = train(model, tok)
    print(stats)
    (out/'training.json').write_text(json.dumps(stats,indent=2))
    del model
    model,tok = build(out/'adapter.pt')
    with (data/'canonicalized_raw_val.csv').open() as f:
        inputs = [('>>'+r[key].split('>>')[1], int(r['class'])) for r in csv.DictReader(f)]
    ids = sorted(random.Random(2026).sample(range(len(inputs)),1000))
    answers = decode(model,tok,inputs,ids,1)
    (out/'validation.json').write_text(json.dumps([answers[i] for i in ids]))

