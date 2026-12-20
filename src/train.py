"""
Train an EfficientNet to tell clean JPEGs from 3 steganography methods, and
score it the way the task is actually used: hidden-vs-clean AUC, using
1 - P(clean) as the detector's score (regardless of which hiding method it
guesses), reported overall and broken out per JPEG quality.

    python train.py --data_root data/alaska2 --epochs 10

    # correctness check with synthetic cover/stego pairs, no Kaggle download:
    python train.py --synthetic --epochs 10
"""
from __future__ import annotations

import argparse

import numpy as np
import timm
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from dataset import (Alaska2Dataset, CLASSES, InMemoryAlaska2Dataset,
                      make_synthetic_dataset, split_by_id)


def build_model(pretrained: bool, remove_first_stride: bool) -> nn.Module:
    model = timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=len(CLASSES))
    if remove_first_stride:
        # the ALASKA Breakers II trick: keep the fine pixel detail in the first
        # layer, where the steganographic traces actually live, instead of
        # throwing half of it away with a stride-2 conv immediately.
        conv_stem = model.conv_stem
        model.conv_stem = nn.Conv2d(conv_stem.in_channels, conv_stem.out_channels,
                                     kernel_size=conv_stem.kernel_size, stride=1,
                                     padding=conv_stem.padding, bias=False)
    return model


@torch.no_grad()
def evaluate(model, loader, device, quality_lookup=None):
    model.eval()
    all_scores, all_hidden, all_quality = [], [], []
    for x, cls_idx, img_ids in loader:
        x = x.to(device)
        probs = model(x).softmax(-1)
        clean_prob = probs[:, CLASSES.index("Cover")].cpu().numpy()
        hidden_score = 1.0 - clean_prob
        cls_idx_np = cls_idx.numpy() if torch.is_tensor(cls_idx) else np.array(cls_idx)
        hidden_label = (cls_idx_np != CLASSES.index("Cover")).astype(int)
        all_scores.append(hidden_score)
        all_hidden.append(hidden_label)
        if quality_lookup is not None:
            all_quality.extend(quality_lookup(img_id) for img_id in img_ids)
    scores = np.concatenate(all_scores)
    hidden = np.concatenate(all_hidden)
    auc = roc_auc_score(hidden, scores)
    print(f"  overall hidden-vs-clean AUC: {auc:.4f}  (n={len(scores)})")
    if all_quality:
        quality = np.array(all_quality)
        for q in sorted(set(quality)):
            mask = quality == q
            if mask.sum() > 1 and len(set(hidden[mask])) > 1:
                q_auc = roc_auc_score(hidden[mask], scores[mask])
                print(f"    quality {q}: AUC={q_auc:.4f}  (n={mask.sum()})")
    return auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--no_pretrained", action="store_true",
                     help="skip downloading ImageNet weights (used automatically for --synthetic)")
    ap.add_argument("--remove_first_stride", action="store_true", default=True)
    ap.add_argument("--out", default="stego_classifier.pt")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.synthetic:
        images, ids, qualities = make_synthetic_dataset(n_ids=200, size=64)
        train_ids, test_ids = split_by_id(ids, test_fraction=0.25)
        train_ds = InMemoryAlaska2Dataset(images, ids, train_ids, train=True)
        test_ds = InMemoryAlaska2Dataset(images, ids, test_ids, train=False)
        id_to_quality = {img_id: int(q) for img_id, q in zip(ids, qualities)}
        quality_lookup = lambda img_id: id_to_quality[img_id]
        pretrained = False
    else:
        assert args.data_root, "--data_root is required unless --synthetic"
        from pathlib import Path
        root = Path(args.data_root)
        image_ids = sorted(p.name for p in (root / "Cover").glob("*.jpg"))
        train_ids, test_ids = split_by_id(image_ids, test_fraction=0.1)
        train_ds = Alaska2Dataset(root, train_ids, train=True)
        test_ds = Alaska2Dataset(root, test_ids, train=False)
        quality_lookup = None  # plug in your own id->quality map if you track it
        pretrained = not args.no_pretrained

    print(f"train images (all 4 classes): {len(train_ds)}  test images: {len(test_ds)}")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model = build_model(pretrained, args.remove_first_stride).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"epoch {epoch:3d}  loss={total/len(train_loader):.3f}")
        if epoch % max(1, args.epochs // 5) == 0 or epoch == args.epochs:
            evaluate(model, test_loader, device, quality_lookup)

    torch.save(model.state_dict(), args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
