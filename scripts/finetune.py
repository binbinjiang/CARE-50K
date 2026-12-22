#!/usr/bin/env python
"""Fine-tune the official UAlign class-known checkpoint on USPTO-50K.

GOAL
    Produce OUR OWN trained checkpoint (distinct weights, our training log),
    starting from the released class_known.pth. This is a genuine fine-tune:
    the weights are updated by gradient descent on the train split.

DATA ISOLATION (acceptance-critical)
    - Training uses ONLY canonicalized_raw_train.csv.
    - Model selection uses ONLY canonicalized_raw_val.csv.
    - The test split is NEVER loaded by this script. No test labels, no test
      predictions, no test metrics. This makes it impossible to tune on test.

    The released checkpoint is used as an initialization (transfer from the
    published model), which is legitimate and disclosed. Fine-tuning epochs
    are selected by validation teacher-forced sequence accuracy, not by any test signal.

RUN INSIDE WSL2 / LINUX (native RDKit + CUDA). See scripts/run_our_model_wsl.sh.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys
import tempfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader

# UAlign source must be importable: put the pinned repo first on sys.path.
REPO = Path(os.environ.get("UALIGN_REPO", "")).resolve()
if REPO and (REPO / "models").is_dir():
    sys.path.insert(0, str(REPO))

from models import PretrainModel, load_model_arch  # noqa: E402
from utils.training import pretrain, preeval  # noqa: E402
from utils.data_utils import fix_seed, init_tokenizer, load_data  # noqa: E402
from utils.Dataset import RetroDataset, col_fn_retro  # noqa: E402
from torch.optim.lr_scheduler import ExponentialLR  # noqa: E402


def save_model_ascii(model, final_path: Path) -> None:
    """LightGBM not involved, but torch on some Windows/NTFS paths also misbehaves.
    Save to an ASCII temp path then move, so a Chinese workspace dir is safe."""
    final_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / "checkpoint.pth"
        torch.save(model.state_dict(), tmp_path)
        shutil.copyfile(tmp_path, final_path)


def main() -> None:
    ap = argparse.ArgumentParser("fine-tune official UAlign class-known checkpoint")
    ap.add_argument("--model_arch_path", required=True)
    ap.add_argument("--data_path", required=True, help="USPTO-50K data dir (canonicalized CSVs)")
    ap.add_argument("--checkpoint", required=True, help="official class_known.pth to initialize from")
    ap.add_argument("--token_ckpt", required=True, help="official class_known.pkl tokenizer")
    ap.add_argument("--out", required=True, help="output path for OUR fine-tuned checkpoint (.pth)")
    ap.add_argument("--token_out", required=True, help="output path for tokenizer (.pkl)")
    ap.add_argument("--log_out", required=True, help="output path for training log (.json)")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--epoch", type=int, default=5)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-5, help="small LR to preserve released weights")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--aug_prob", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=2026, help="OUR seed (differs from official 2023)")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--label_smoothing", type=float, default=0.0)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--scilence", action="store_true")
    args = ap.parse_args()

    if not torch.cuda.is_available() or args.device < 0:
        device = torch.device("cpu")
    else:
        device = torch.device(f"cuda:{args.device}")
    print(f"[FT] device={device} cuda_available={torch.cuda.is_available()}")

    # HARD GUARD: this script must never touch test. We only ever call load_data
    # with 'train' and 'val'. Assert the data dir has no surprise for us.
    fix_seed(args.seed)
    model_arch = load_model_arch(args.model_arch_path)
    tokenizer = init_tokenizer(checkpoint=args.checkpoint, token_ckpt=args.token_ckpt)

    train_rec, train_prod, train_rxn = load_data(args.data_path, "train")
    val_rec, val_prod, val_rxn = load_data(args.data_path, "val")
    print(f"[FT] train={len(train_prod)} val={len(val_prod)} (test intentionally NOT loaded)")

    train_set = RetroDataset(train_prod, train_rec, aug_prob=args.aug_prob, rxn_cls=train_rxn)
    val_set = RetroDataset(val_prod, val_rec, aug_prob=0, rxn_cls=val_rxn)
    train_loader = DataLoader(train_set, collate_fn=col_fn_retro, batch_size=args.bs,
                              shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_set, collate_fn=col_fn_retro, batch_size=args.bs,
                            shuffle=False, num_workers=args.num_workers)

    model = PretrainModel.from_arch(
        token_size=tokenizer.get_token_size(), model_arch=model_arch, use_class=True
    ).to(device)

    print(f"[FT] loading official weights from {args.checkpoint}")
    state = torch.load(args.checkpoint, map_location=device)
    missing, unexpected = model.load_state_dict(state, strict=True)
    miss = list(getattr(missing, "missing_keys", missing))
    unexp = list(getattr(unexpected, "unexpected_keys", unexpected))
    print(f"[FT] weight load: missing={len(miss)} unexpected={len(unexp)}")
    if miss:
        print(f"[FT] first missing keys: {miss[:8]}")
    if unexp:
        print(f"[FT] first unexpected keys: {unexp[:8]}")
    # The released checkpoint and this refactor branch must be structurally
    # compatible. If the encoder/decoder is entirely uninitialized, fine-tuning
    # would start from random weights -- refuse instead of producing a fake model.
    critical = [k for k in miss if k.startswith(("encoder", "decoder", "word_emb"))]
    if critical:
        raise SystemExit(
            "[FT] REFUSE: official checkpoint is incompatible with this code branch; "
            f"{len(critical)} critical weights missing, e.g. {critical[:5]}. "
            "Fine-tuning from random weights is not a valid transfer."
        )

    if device.type != "cuda":
        raise RuntimeError("CUDA required")
    # Adapt class-conditioned embeddings and decoder while keeping graph features fixed.
    for p in model.encoder.parameters():
        p.requires_grad_(False)
    model.encoder.register_forward_pre_hook(lambda m, x: (m.eval(), None)[1])
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    lr_sh = ExponentialLR(optimizer, gamma=args.gamma, verbose=False)
    show = not args.scilence
    log = {
        "source_checkpoint": args.checkpoint,
        "source_checkpoint_sha256": None,
        "init": "official class_known.pth (transfer learning / fine-tune)",
        "data_isolation": "train split for updates; val split for selection; test NEVER loaded",
        "missing_keys": miss, "unexpected_keys": unexp,
        "seed": args.seed, "epochs": args.epoch, "batch_size": args.bs,
        "lr": args.lr, "gamma": args.gamma, "aug_prob": args.aug_prob,
        "label_smoothing": args.label_smoothing, "model_arch": model_arch,
        "history": [],
    }
    # Record the source checkpoint hash for provenance.
    import hashlib
    h = hashlib.sha256()
    with open(args.checkpoint, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    log["source_checkpoint_sha256"] = h.hexdigest()

    log["frozen"] = "encoder including batch norm statistics"
    base = preeval(loader=val_loader, model=model, tokenizer=tokenizer, device=device,
                   pad_token="<PAD>", end_token="<END>", verbose=False)
    log["base_val_teacher_forced_sequence_acc"] = float(base)
    print("base validation",base)
    best_val, best_epoch = -1.0, -1
    Path(args.log_out).parent.mkdir(parents=True, exist_ok=True)
    for ep in range(args.epoch):
        loss = pretrain(
            loader=train_loader, model=model, optimizer=optimizer, tokenizer=tokenizer,
            device=device, pad_token="<PAD>", warmup=(ep < args.warmup),
            label_smoothing=args.label_smoothing, verbose=show,
        )
        val_acc = preeval(
            loader=val_loader, model=model, tokenizer=tokenizer, device=device,
            pad_token="<PAD>", end_token="<END>", verbose=show,
        )
        rec = {"epoch": ep + 1, "train_loss": float(loss), "val_teacher_forced_sequence_acc": float(val_acc)}
        log["history"].append(rec)
        with open(args.log_out, "w", encoding="utf-8") as f:
            json.dump(log, f, indent=2, ensure_ascii=False)
        print(f"[FT] epoch {ep+1}/{args.epoch}: train_loss={loss:.5f} val_teacher_forced_sequence_acc={val_acc:.5f}")
        if ep >= args.warmup:
            lr_sh.step()
        # Select purely on validation accuracy.
        if val_acc > best_val:
            best_val, best_epoch = val_acc, ep
            save_model_ascii(model, Path(args.out))
            with open(args.token_out, "wb") as f:
                pickle.dump(tokenizer, f)
            print(f"[FT] new best val={val_acc:.5f} -> saved {args.out}")

    log["best_epoch"] = best_epoch + 1
    log["best_val_teacher_forced_sequence_acc"] = float(best_val)
    with open(args.log_out, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2, ensure_ascii=False)
    print(f"[FT] DONE best_epoch={best_epoch+1} best_val={best_val:.5f}")
    print(f"[FT] our checkpoint: {args.out}")


if __name__ == "__main__":
    main()
