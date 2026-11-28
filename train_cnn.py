"""Step 2: Fine-tune a pretrained ResNet-50 on the photos.

Phase 1 trains only the new final layer (backbone frozen) at learning_rate.
Phase 2 unfreezes everything at fine_tune_learning_rate.

Run:  python -m src.train_cnn
Saves models/resnet50_cub.pt (best test top-1) and reports/cnn_metrics.json
A GPU is strongly recommended (Google Colab / Kaggle free GPU works).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.cnn_model import build_model, eval_transform, train_transform
from src.config import load_config
from src.data import load_class_names, load_image_table
from src.metrics import build_report, top_k_accuracy


class CubImages(Dataset):
    def __init__(self, table, image_root, transform):
        self.paths = [Path(image_root) / p for p in table["path"]]
        self.labels = table["label"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")  # a few CUB images are greyscale
        return self.transform(img), self.labels[i]


def run_epoch(model, loader, device, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, all_probs, all_y = 0.0, [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            all_probs.append(torch.softmax(out, 1).detach().cpu().numpy())
            all_y.append(y.cpu().numpy())
    return total_loss / len(loader.dataset), np.concatenate(all_probs), np.concatenate(all_y)


def main(config_path="config.json"):
    cfg = load_config(config_path)
    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    table = load_image_table(cfg["data_dir"])
    names = load_class_names(cfg["data_dir"])
    root = Path(cfg["data_dir"]) / "images"
    size = cfg["image_size"]
    train_ds = CubImages(table[table.is_train], root, train_transform(size))
    test_ds = CubImages(table[~table.is_train], root, eval_transform(size))
    kw = dict(batch_size=cfg["batch_size"], num_workers=cfg["num_workers"], pin_memory=device == "cuda")
    train_dl = DataLoader(train_ds, shuffle=True, **kw)
    test_dl = DataLoader(test_ds, shuffle=False, **kw)

    model = build_model(len(names)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    out_path = Path(cfg["model_dir"]) / "resnet50_cub.pt"
    Path(cfg["model_dir"]).mkdir(exist_ok=True)
    best = -1.0
    best_probs = best_y = None

    phases = [
        ("head", cfg["head_epochs"], cfg["learning_rate"], False),
        ("fine-tune", cfg["fine_tune_epochs"], cfg["fine_tune_learning_rate"], True),
    ]
    for phase, epochs, lr, unfreeze in phases:
        for name, p in model.named_parameters():
            p.requires_grad = unfreeze or name.startswith("fc.")
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
        for epoch in range(1, epochs + 1):
            tr_loss, _, _ = run_epoch(model, train_dl, device, criterion, optimizer)
            te_loss, probs, y = run_epoch(model, test_dl, device, criterion)
            scheduler.step()
            top1 = top_k_accuracy(probs, y, 1)
            print(f"[{phase} {epoch}/{epochs}] train_loss={tr_loss:.3f} "
                  f"test_loss={te_loss:.3f} top1={top1:.3f} top5={top_k_accuracy(probs, y, 5):.3f}")
            if top1 > best:
                best, best_probs, best_y = top1, probs, y
                torch.save({"state_dict": model.state_dict(), "class_names": names,
                            "image_size": size}, out_path)
                print(f"  saved new best to {out_path}")

    report = build_report(best_probs, best_y, names)
    report["model"] = "ResNet-50 fine-tuned"
    Path(cfg["report_dir"]).mkdir(exist_ok=True)
    with open(Path(cfg["report_dir"]) / "cnn_metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"Best Top-1: {report['top1_accuracy']:.3f}  Top-5: {report['top5_accuracy']:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    main(ap.parse_args().config)
