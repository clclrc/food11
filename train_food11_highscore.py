import argparse
import csv
import json
import math
import os
import random
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image, ImageFilter
from torch.cuda.amp import GradScaler
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision.models import resnet50
from tqdm.auto import tqdm


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
NORMALIZE_MEAN = (0.485, 0.456, 0.406)
NORMALIZE_STD = (0.229, 0.224, 0.225)
METRICS_FIELDS = [
    "stage",
    "round",
    "epoch",
    "train_loss",
    "train_acc",
    "val_loss",
    "val_acc",
    "lr",
    "best_val_acc",
    "pseudo_count",
    "pseudo_mean_conf",
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {"1", "true", "yes", "y"}:
        return True
    if value in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"invalid boolean value: {value}")


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def append_metrics_csv(path, row_dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    row = {field: row_dict.get(field, "") for field in METRICS_FIELDS}
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def build_class_mapping(data_root):
    labeled_dir = Path(data_root) / "training" / "labeled"
    classes = sorted(
        [path.name for path in labeled_dir.iterdir() if path.is_dir()]
    )
    if not classes:
        raise FileNotFoundError(f"no class folders found under {labeled_dir}")
    return {name: idx for idx, name in enumerate(classes)}


def is_image_file(path):
    return path.suffix.lower() in IMAGE_EXTENSIONS


def image_sort_key(path):
    stem = path.stem
    try:
        return (0, int(stem))
    except ValueError:
        return (1, stem)


def collect_images(root, recursive=True):
    root = Path(root)
    if recursive:
        files = [path for path in root.rglob("*") if path.is_file() and is_image_file(path)]
    else:
        files = [path for path in root.iterdir() if path.is_file() and is_image_file(path)]
    return sorted(files, key=image_sort_key)


def pil_loader(path):
    with Image.open(path) as img:
        return img.convert("RGB")


class GaussianBlurTransform:
    def __init__(self, sigma=(0.1, 2.0)):
        self.sigma = sigma

    def __call__(self, img):
        radius = random.uniform(self.sigma[0], self.sigma[1])
        return img.filter(ImageFilter.GaussianBlur(radius=radius))


class DualViewFoodDataset(Dataset):
    def __init__(self, data_root, transform):
        data_root = Path(data_root)
        labeled_images = collect_images(data_root / "training" / "labeled")
        unlabeled_images = collect_images(data_root / "training" / "unlabeled")
        self.paths = labeled_images + unlabeled_images
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        image = pil_loader(self.paths[idx])
        view1 = self.transform(image)
        view2 = self.transform(image)
        return view1, view2


class FoodLabeledDataset(Dataset):
    def __init__(self, root, class_to_idx, transform):
        self.root = Path(root)
        self.class_to_idx = class_to_idx
        self.transform = transform
        self.samples = []
        for class_name in sorted(class_to_idx):
            class_dir = self.root / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(f"missing class directory: {class_dir}")
            for path in collect_images(class_dir, recursive=False):
                self.samples.append((path, class_to_idx[class_name]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = pil_loader(path)
        image = self.transform(image)
        return image, label, False, 1.0


class FoodUnlabeledDataset(Dataset):
    def __init__(self, root, transform):
        self.root = Path(root)
        self.transform = transform
        self.paths = collect_images(self.root)
        if not self.paths:
            raise FileNotFoundError(f"no images found under {self.root}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        image = pil_loader(path)
        image = self.transform(image)
        return image, str(path)


class PseudoLabeledDataset(Dataset):
    def __init__(self, entries, transform):
        self.entries = entries
        self.transform = transform

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]
        image = pil_loader(entry["path"])
        image = self.transform(image)
        return image, entry["label"], True, entry["confidence"]


class SSLResNet50(nn.Module):
    def __init__(self, projection_dim):
        super().__init__()
        self.backbone = resnet50(weights=None)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.projection_head = nn.Sequential(
            nn.Linear(in_features, in_features),
            nn.ReLU(inplace=True),
            nn.Linear(in_features, projection_dim),
        )

    def forward(self, x):
        features = self.backbone(x)
        projections = self.projection_head(features)
        projections = F.normalize(projections, dim=1)
        return projections


def build_ssl_model(projection_dim):
    return SSLResNet50(projection_dim=projection_dim)


def build_classifier(num_classes=11):
    model = resnet50(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes),
    )
    return model


def load_backbone_from_ssl(ssl_ckpt, classifier_model):
    checkpoint = torch.load(ssl_ckpt, map_location="cpu")
    state_dict = checkpoint["model_state_dict"]
    backbone_state = {}
    for key, value in state_dict.items():
        if key.startswith("backbone."):
            stripped = key[len("backbone.") :]
            if not stripped.startswith("fc."):
                backbone_state[stripped] = value
    missing, unexpected = classifier_model.load_state_dict(backbone_state, strict=False)
    unexpected = [key for key in unexpected if not key.startswith("fc")]
    missing = [key for key in missing if not key.startswith("fc.")]
    if unexpected:
        raise RuntimeError(f"unexpected backbone keys: {unexpected}")
    if missing:
        raise RuntimeError(f"missing backbone keys when loading SSL weights: {missing}")
    return checkpoint


def nt_xent_loss(z1, z2, temperature):
    batch_size = z1.size(0)
    z = torch.cat([z1, z2], dim=0)
    logits = torch.matmul(z, z.t()) / temperature
    mask = torch.eye(2 * batch_size, device=logits.device, dtype=torch.bool)
    logits = logits.masked_fill(mask, float("-inf"))
    targets = (torch.arange(2 * batch_size, device=logits.device) + batch_size) % (2 * batch_size)
    return F.cross_entropy(logits, targets)


def get_amp_context(device, enabled):
    if enabled and device.type == "cuda":
        return torch.cuda.amp.autocast()
    return nullcontext()


def build_ssl_transform(img_size):
    blur_size = max(3, img_size // 10)
    if blur_size % 2 == 0:
        blur_size += 1
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.4, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply(
                [transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)],
                p=0.8,
            ),
            transforms.RandomGrayscale(p=0.2),
            transforms.RandomApply([GaussianBlurTransform()], p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
        ]
    )


def build_train_transform(img_size):
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.02,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
        ]
    )


def build_eval_transform(img_size):
    resize_size = int(round(img_size / 224 * 256))
    return transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
        ]
    )


def create_loader(dataset, batch_size, num_workers, shuffle, pin_memory):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_metric, config):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "epoch": epoch,
            "best_metric": best_metric,
            "config": config,
        },
        path,
    )


def load_classifier_checkpoint(path, model, optimizer=None, scheduler=None):
    checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    return checkpoint


def train_ssl_one_epoch(model, loader, optimizer, scaler, device, temperature, grad_clip):
    model.train()
    running_loss = 0.0
    sample_count = 0
    progress = tqdm(loader, desc="SSL train", leave=False)
    for view1, view2 in progress:
        view1 = view1.to(device, non_blocking=True)
        view2 = view2.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with get_amp_context(device, scaler.is_enabled()):
            z1 = model(view1)
            z2 = model(view2)
            loss = nt_xent_loss(z1, z2, temperature)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        scaler.step(optimizer)
        scaler.update()
        batch_size = view1.size(0)
        running_loss += loss.item() * batch_size
        sample_count += batch_size
        progress.set_postfix(loss=f"{running_loss / max(sample_count, 1):.4f}")
    return running_loss / max(sample_count, 1)


def train_cls_one_epoch(model, loader, optimizer, scaler, device, criterion, pseudo_weight, grad_clip):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    progress = tqdm(loader, desc="CLS train", leave=False)
    for images, labels, is_pseudo, _confidence in progress:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        is_pseudo = is_pseudo.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with get_amp_context(device, scaler.is_enabled()):
            logits = model(images)
            losses = criterion(logits, labels)
            weights = torch.where(
                is_pseudo,
                torch.full_like(losses, pseudo_weight),
                torch.ones_like(losses),
            )
            loss = (losses * weights).sum() / weights.sum().clamp_min(1.0)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        scaler.step(optimizer)
        scaler.update()

        predictions = logits.argmax(dim=1)
        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (predictions == labels).sum().item()
        total_samples += batch_size
        progress.set_postfix(
            loss=f"{total_loss / max(total_samples, 1):.4f}",
            acc=f"{total_correct / max(total_samples, 1):.4f}",
        )
    return total_loss / max(total_samples, 1), total_correct / max(total_samples, 1)


@torch.no_grad()
def evaluate_classifier(model, loader, device, criterion):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    progress = tqdm(loader, desc="CLS eval", leave=False)
    for images, labels, _is_pseudo, _confidence in progress:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)
        predictions = logits.argmax(dim=1)
        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (predictions == labels).sum().item()
        total_samples += batch_size
    return total_loss / max(total_samples, 1), total_correct / max(total_samples, 1)


@torch.no_grad()
def generate_pseudo_labels(model, loader, device, threshold, round_id):
    model.eval()
    softmax = nn.Softmax(dim=1)
    entries = []
    class_counter = Counter()
    conf_total = 0.0
    progress = tqdm(loader, desc=f"Pseudo round {round_id}", leave=False)
    for images, paths in progress:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs = softmax(logits)
        confidences, labels = probs.max(dim=1)
        for path, label, confidence in zip(paths, labels.tolist(), confidences.tolist()):
            if confidence >= threshold:
                entries.append(
                    {
                        "path": path,
                        "label": label,
                        "confidence": confidence,
                        "round": round_id,
                    }
                )
                class_counter[label] += 1
                conf_total += confidence
    mean_conf = conf_total / len(entries) if entries else 0.0
    return entries, class_counter, mean_conf


@torch.no_grad()
def predict_test(model, loader, device, output_csv, tta):
    if tta not in {1, 2}:
        raise ValueError("tta must be 1 or 2")
    model.eval()
    predictions = []
    progress = tqdm(loader, desc="Predict", leave=False)
    for images, _paths in progress:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        if tta == 2:
            flipped_logits = model(torch.flip(images, dims=[3]))
            logits = (logits + flipped_logits) / 2.0
        predictions.extend(logits.argmax(dim=1).cpu().tolist())

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Id", "Category"])
        for idx, pred in enumerate(predictions):
            writer.writerow([idx, pred])

    with output_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if rows[0] != ["Id", "Category"]:
        raise RuntimeError("predict.csv header mismatch")
    if len(rows) != len(predictions) + 1:
        raise RuntimeError("predict.csv row count mismatch")
    if len(predictions) != 3347:
        raise RuntimeError(f"expected 3347 test predictions, got {len(predictions)}")
    for idx, row in enumerate(rows[1:]):
        if int(row[0]) != idx:
            raise RuntimeError("predict.csv Id values are not continuous")
        if not (0 <= int(row[1]) <= 10):
            raise RuntimeError("predict.csv category is out of range 0..10")
    return output_csv, len(predictions)


def freeze_backbone(model):
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("fc.")


def unfreeze_all(model):
    for param in model.parameters():
        param.requires_grad = True


def run_linear_probe(
    model,
    train_loader,
    valid_loader,
    device,
    args,
    output_dir,
    config,
    metrics_path,
    logger,
):
    freeze_backbone(model)
    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=1e-3, weight_decay=args.weight_decay)
    criterion_train = nn.CrossEntropyLoss(reduction="none", label_smoothing=args.label_smoothing)
    criterion_eval = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scaler = GradScaler(enabled=device.type == "cuda")
    history = []

    for epoch in range(1, args.linear_probe_epochs + 1):
        train_loss, train_acc = train_cls_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            criterion=criterion_train,
            pseudo_weight=args.pseudo_weight,
            grad_clip=5.0,
        )
        val_loss, val_acc = evaluate_classifier(
            model=model,
            loader=valid_loader,
            device=device,
            criterion=criterion_eval,
        )
        row = {
            "stage": "stage1_linear_probe",
            "round": 0,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": optimizer.param_groups[0]["lr"],
            "best_val_acc": "",
            "pseudo_count": "",
            "pseudo_mean_conf": "",
        }
        append_metrics_csv(metrics_path, row)
        history.append(row)
        logger(
            f"[Stage1-LinearProbe] epoch={epoch}/{args.linear_probe_epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )
    save_json(output_dir / "history_stage1_linear_probe.json", history)


def run_supervised_finetune(
    model,
    train_loader,
    valid_loader,
    device,
    args,
    output_dir,
    config,
    metrics_path,
    logger,
):
    unfreeze_all(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs_supervised, 1))
    criterion_train = nn.CrossEntropyLoss(reduction="none", label_smoothing=args.label_smoothing)
    criterion_eval = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scaler = GradScaler(enabled=device.type == "cuda")
    history = []
    best_val_acc = -1.0
    best_epoch = 0
    patience = 0
    best_path = output_dir / "stage1_supervised_best.pt"
    last_path = output_dir / "stage1_supervised_last.pt"

    for epoch in range(1, args.epochs_supervised + 1):
        train_loss, train_acc = train_cls_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            criterion=criterion_train,
            pseudo_weight=args.pseudo_weight,
            grad_clip=5.0,
        )
        val_loss, val_acc = evaluate_classifier(
            model=model,
            loader=valid_loader,
            device=device,
            criterion=criterion_eval,
        )
        scheduler.step()
        row = {
            "stage": "stage1_supervised",
            "round": 0,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": optimizer.param_groups[0]["lr"],
            "best_val_acc": max(best_val_acc, val_acc),
            "pseudo_count": "",
            "pseudo_mean_conf": "",
        }
        append_metrics_csv(metrics_path, row)
        history.append(row)
        logger(
            f"[Stage1-Supervised] epoch={epoch}/{args.epochs_supervised} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
            f"best_val_acc={max(best_val_acc, val_acc):.4f}"
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            patience = 0
            save_checkpoint(best_path, model, optimizer, scheduler, epoch, best_val_acc, config)
        else:
            patience += 1
        if patience >= 8:
            logger("[Stage1-Supervised] early stopping triggered")
            break
    save_checkpoint(last_path, model, optimizer, scheduler, epoch, best_val_acc, config)
    save_json(output_dir / "history_stage1_supervised.json", history)
    return {
        "best_path": best_path,
        "last_path": last_path,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "history": history,
    }


def run_semi_round(
    round_id,
    threshold,
    model,
    train_loader,
    valid_loader,
    device,
    args,
    output_dir,
    config,
    metrics_path,
    logger,
    pseudo_count,
    pseudo_mean_conf,
):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs_pseudo, 1))
    criterion_train = nn.CrossEntropyLoss(reduction="none", label_smoothing=args.label_smoothing)
    criterion_eval = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scaler = GradScaler(enabled=device.type == "cuda")
    history = []
    best_val_acc = -1.0
    best_epoch = 0
    patience = 0
    best_path = output_dir / f"stage2_round{round_id}_best.pt"
    last_path = output_dir / f"stage2_round{round_id}_last.pt"

    for epoch in range(1, args.epochs_pseudo + 1):
        train_loss, train_acc = train_cls_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            criterion=criterion_train,
            pseudo_weight=args.pseudo_weight,
            grad_clip=5.0,
        )
        val_loss, val_acc = evaluate_classifier(
            model=model,
            loader=valid_loader,
            device=device,
            criterion=criterion_eval,
        )
        scheduler.step()
        row = {
            "stage": "stage2_semi",
            "round": round_id,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": optimizer.param_groups[0]["lr"],
            "best_val_acc": max(best_val_acc, val_acc),
            "pseudo_count": pseudo_count,
            "pseudo_mean_conf": pseudo_mean_conf,
        }
        append_metrics_csv(metrics_path, row)
        history.append(row)
        logger(
            f"[Stage2-Round{round_id}] epoch={epoch}/{args.epochs_pseudo} "
            f"threshold={threshold:.2f} train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
            f"pseudo_count={pseudo_count} pseudo_mean_conf={pseudo_mean_conf:.4f}"
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            patience = 0
            save_checkpoint(best_path, model, optimizer, scheduler, epoch, best_val_acc, config)
        else:
            patience += 1
        if patience >= 8:
            logger(f"[Stage2-Round{round_id}] early stopping triggered")
            break
    save_checkpoint(last_path, model, optimizer, scheduler, epoch, best_val_acc, config)
    save_json(output_dir / f"history_stage2_round{round_id}.json", history)
    return {
        "best_path": best_path,
        "last_path": last_path,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "history": history,
    }


def log_factory(log_path):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def logger(message):
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{timestamp}] {message}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    return logger


def write_pseudo_csv(path, entries):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "confidence", "round"])
        for entry in entries:
            writer.writerow([entry["path"], entry["label"], entry["confidence"], entry["round"]])


def update_stage_summary(output_dir, summary):
    save_json(Path(output_dir) / "stage_summary.json", summary)


def build_runtime_config(args, class_to_idx):
    return {
        "data_root": args.data_root,
        "output_dir": args.output_dir,
        "mode": args.mode,
        "img_size": args.img_size,
        "ssl_batch_size": args.ssl_batch_size,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "ssl_epochs": args.ssl_epochs,
        "linear_probe_epochs": args.linear_probe_epochs,
        "epochs_supervised": args.epochs_supervised,
        "epochs_pseudo": args.epochs_pseudo,
        "pseudo_rounds": args.pseudo_rounds,
        "pseudo_thresholds": args.pseudo_thresholds,
        "ssl_lr": args.ssl_lr,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "temperature": args.temperature,
        "projection_dim": args.projection_dim,
        "label_smoothing": args.label_smoothing,
        "pseudo_weight": args.pseudo_weight,
        "tta": args.tta,
        "final_fit": args.final_fit,
        "class_to_idx": class_to_idx,
    }


def run_stage0_ssl(args, device, config, metrics_path, logger, output_dir, summary):
    ssl_transform = build_ssl_transform(args.img_size)
    ssl_dataset = DualViewFoodDataset(args.data_root, ssl_transform)
    loader = create_loader(
        ssl_dataset,
        batch_size=args.ssl_batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        pin_memory=device.type == "cuda",
    )
    model = build_ssl_model(args.projection_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.ssl_lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.ssl_epochs, 1))
    scaler = GradScaler(enabled=device.type == "cuda")
    history = []
    best_loss = math.inf
    best_path = output_dir / "stage0_ssl_best.pt"
    last_path = output_dir / "stage0_ssl_last.pt"

    for epoch in range(1, args.ssl_epochs + 1):
        train_loss = train_ssl_one_epoch(
            model=model,
            loader=loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            temperature=args.temperature,
            grad_clip=5.0,
        )
        scheduler.step()
        row = {
            "stage": "stage0_ssl",
            "round": 0,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": "",
            "val_loss": "",
            "val_acc": "",
            "lr": optimizer.param_groups[0]["lr"],
            "best_val_acc": "",
            "pseudo_count": "",
            "pseudo_mean_conf": "",
        }
        append_metrics_csv(metrics_path, row)
        history.append(row)
        logger(
            f"[Stage0-SSL] epoch={epoch}/{args.ssl_epochs} train_loss={train_loss:.4f}"
        )
        if train_loss < best_loss:
            best_loss = train_loss
            save_checkpoint(best_path, model, optimizer, scheduler, epoch, best_loss, config)
        save_checkpoint(last_path, model, optimizer, scheduler, epoch, best_loss, config)

    save_json(output_dir / "history_stage0_ssl.json", history)
    summary["ssl_best_loss"] = best_loss
    update_stage_summary(output_dir, summary)
    return {
        "best_path": best_path,
        "last_path": last_path,
        "best_loss": best_loss,
        "history": history,
    }


def build_supervised_loaders(args, class_to_idx, device, train_root=None, valid_root=None):
    train_root = train_root or (Path(args.data_root) / "training" / "labeled")
    valid_root = valid_root or (Path(args.data_root) / "validation")
    train_dataset = FoodLabeledDataset(train_root, class_to_idx, build_train_transform(args.img_size))
    valid_dataset = FoodLabeledDataset(valid_root, class_to_idx, build_eval_transform(args.img_size))
    train_loader = create_loader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        pin_memory=device.type == "cuda",
    )
    valid_loader = create_loader(
        valid_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )
    return train_loader, valid_loader


def run_stage1_supervised(args, device, config, metrics_path, logger, output_dir, summary, class_to_idx, ssl_ckpt):
    train_loader, valid_loader = build_supervised_loaders(args, class_to_idx, device)
    model = build_classifier(num_classes=len(class_to_idx)).to(device)
    if not Path(ssl_ckpt).exists():
        raise FileNotFoundError(f"SSL checkpoint not found: {ssl_ckpt}")
    load_backbone_from_ssl(ssl_ckpt, model)
    run_linear_probe(
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        device=device,
        args=args,
        output_dir=output_dir,
        config=config,
        metrics_path=metrics_path,
        logger=logger,
    )
    result = run_supervised_finetune(
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        device=device,
        args=args,
        output_dir=output_dir,
        config=config,
        metrics_path=metrics_path,
        logger=logger,
    )
    summary["supervised_best_epoch"] = result["best_epoch"]
    summary["supervised_best_val_acc"] = result["best_val_acc"]
    update_stage_summary(output_dir, summary)
    return result


def run_stage2_semi(args, device, config, metrics_path, logger, output_dir, summary, class_to_idx, cls_ckpt):
    if not Path(cls_ckpt).exists():
        raise FileNotFoundError(f"classifier checkpoint not found: {cls_ckpt}")

    valid_dataset = FoodLabeledDataset(
        Path(args.data_root) / "validation",
        class_to_idx,
        build_eval_transform(args.img_size),
    )
    valid_loader = create_loader(
        valid_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )
    labeled_dataset = FoodLabeledDataset(
        Path(args.data_root) / "training" / "labeled",
        class_to_idx,
        build_train_transform(args.img_size),
    )
    unlabeled_dataset = FoodUnlabeledDataset(
        Path(args.data_root) / "training" / "unlabeled",
        build_eval_transform(args.img_size),
    )
    unlabeled_loader = create_loader(
        unlabeled_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )

    current_ckpt = Path(cls_ckpt)
    last_result = None
    for round_id in range(1, args.pseudo_rounds + 1):
        threshold = args.pseudo_thresholds[round_id - 1]
        model = build_classifier(num_classes=len(class_to_idx)).to(device)
        load_classifier_checkpoint(current_ckpt, model)
        entries, class_counter, mean_conf = generate_pseudo_labels(
            model=model,
            loader=unlabeled_loader,
            device=device,
            threshold=threshold,
            round_id=round_id,
        )
        pseudo_csv = output_dir / f"pseudo_round{round_id}.csv"
        write_pseudo_csv(pseudo_csv, entries)
        logger(
            f"[Stage2-Round{round_id}] threshold={threshold:.2f} "
            f"pseudo_count={len(entries)} mean_conf={mean_conf:.4f} "
            f"class_dist={dict(sorted(class_counter.items()))}"
        )

        if not entries:
            row = {
                "stage": "stage2_semi",
                "round": round_id,
                "epoch": 0,
                "train_loss": "",
                "train_acc": "",
                "val_loss": "",
                "val_acc": "",
                "lr": "",
                "best_val_acc": "",
                "pseudo_count": 0,
                "pseudo_mean_conf": 0.0,
            }
            append_metrics_csv(metrics_path, row)
            save_json(output_dir / f"history_stage2_round{round_id}.json", [row])
            summary[f"semi_round{round_id}_best_epoch"] = 0
            summary[f"semi_round{round_id}_best_val_acc"] = None
            summary[f"semi_round{round_id}_pseudo_count"] = 0
            update_stage_summary(output_dir, summary)
            continue

        pseudo_dataset = PseudoLabeledDataset(entries, build_train_transform(args.img_size))
        combined_dataset = ConcatDataset([labeled_dataset, pseudo_dataset])
        train_loader = create_loader(
            combined_dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=True,
            pin_memory=device.type == "cuda",
        )

        model = build_classifier(num_classes=len(class_to_idx)).to(device)
        load_classifier_checkpoint(current_ckpt, model)
        result = run_semi_round(
            round_id=round_id,
            threshold=threshold,
            model=model,
            train_loader=train_loader,
            valid_loader=valid_loader,
            device=device,
            args=args,
            output_dir=output_dir,
            config=config,
            metrics_path=metrics_path,
            logger=logger,
            pseudo_count=len(entries),
            pseudo_mean_conf=mean_conf,
        )
        current_ckpt = result["best_path"]
        last_result = result
        summary[f"semi_round{round_id}_best_epoch"] = result["best_epoch"]
        summary[f"semi_round{round_id}_best_val_acc"] = result["best_val_acc"]
        summary[f"semi_round{round_id}_pseudo_count"] = len(entries)
        update_stage_summary(output_dir, summary)

    return {
        "best_path": current_ckpt,
        "last_result": last_result,
    }


def run_training_without_validation(
    model,
    train_loader,
    device,
    epochs,
    optimizer,
    scheduler,
    criterion,
    pseudo_weight,
    stage_name,
    round_id,
    metrics_path,
    logger,
):
    scaler = GradScaler(enabled=device.type == "cuda")
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_cls_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            criterion=criterion,
            pseudo_weight=pseudo_weight,
            grad_clip=5.0,
        )
        if scheduler is not None:
            scheduler.step()
        row = {
            "stage": stage_name,
            "round": round_id,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": "",
            "val_acc": "",
            "lr": optimizer.param_groups[0]["lr"],
            "best_val_acc": "",
            "pseudo_count": "",
            "pseudo_mean_conf": "",
        }
        append_metrics_csv(metrics_path, row)
        logger(
            f"[{stage_name}] epoch={epoch}/{epochs} train_loss={train_loss:.4f} train_acc={train_acc:.4f}"
        )


def run_final_fit(args, device, config, metrics_path, logger, output_dir, summary, class_to_idx):
    final_dir = output_dir / "final_fit"
    final_dir.mkdir(parents=True, exist_ok=True)
    ssl_ckpt = output_dir / "stage0_ssl_best.pt"
    if not ssl_ckpt.exists():
        raise FileNotFoundError(f"missing SSL checkpoint for final fit: {ssl_ckpt}")

    train_dataset = FoodLabeledDataset(
        Path(args.data_root) / "training" / "labeled",
        class_to_idx,
        build_train_transform(args.img_size),
    )
    valid_as_train_dataset = FoodLabeledDataset(
        Path(args.data_root) / "validation",
        class_to_idx,
        build_train_transform(args.img_size),
    )
    full_supervised_dataset = ConcatDataset([train_dataset, valid_as_train_dataset])
    supervised_loader = create_loader(
        full_supervised_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        pin_memory=device.type == "cuda",
    )

    model = build_classifier(num_classes=len(class_to_idx)).to(device)
    load_backbone_from_ssl(ssl_ckpt, model)

    freeze_backbone(model)
    lp_optimizer = torch.optim.AdamW(model.fc.parameters(), lr=1e-3, weight_decay=args.weight_decay)
    lp_criterion = nn.CrossEntropyLoss(reduction="none", label_smoothing=args.label_smoothing)
    run_training_without_validation(
        model=model,
        train_loader=supervised_loader,
        device=device,
        epochs=args.linear_probe_epochs,
        optimizer=lp_optimizer,
        scheduler=None,
        criterion=lp_criterion,
        pseudo_weight=args.pseudo_weight,
        stage_name="final_fit_linear_probe",
        round_id=0,
        metrics_path=metrics_path,
        logger=logger,
    )

    unfreeze_all(model)
    best_epoch_stage1 = int(summary.get("supervised_best_epoch") or 0)
    if best_epoch_stage1 <= 0:
        raise RuntimeError("final_fit requires supervised_best_epoch from development run")
    ft_optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    ft_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(ft_optimizer, T_max=max(best_epoch_stage1, 1))
    ft_criterion = nn.CrossEntropyLoss(reduction="none", label_smoothing=args.label_smoothing)
    run_training_without_validation(
        model=model,
        train_loader=supervised_loader,
        device=device,
        epochs=best_epoch_stage1,
        optimizer=ft_optimizer,
        scheduler=ft_scheduler,
        criterion=ft_criterion,
        pseudo_weight=args.pseudo_weight,
        stage_name="final_fit_supervised",
        round_id=0,
        metrics_path=metrics_path,
        logger=logger,
    )

    unlabeled_dataset = FoodUnlabeledDataset(
        Path(args.data_root) / "training" / "unlabeled",
        build_eval_transform(args.img_size),
    )
    unlabeled_loader = create_loader(
        unlabeled_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )

    for round_id in range(1, args.pseudo_rounds + 1):
        best_epoch = int(summary.get(f"semi_round{round_id}_best_epoch") or 0)
        if best_epoch <= 0:
            logger(f"[FinalFit-Round{round_id}] skipped because development best epoch is 0")
            continue
        threshold = args.pseudo_thresholds[round_id - 1]
        entries, class_counter, mean_conf = generate_pseudo_labels(
            model=model,
            loader=unlabeled_loader,
            device=device,
            threshold=threshold,
            round_id=round_id,
        )
        logger(
            f"[FinalFit-Round{round_id}] threshold={threshold:.2f} "
            f"pseudo_count={len(entries)} mean_conf={mean_conf:.4f} "
            f"class_dist={dict(sorted(class_counter.items()))}"
        )
        if not entries:
            continue
        pseudo_dataset = PseudoLabeledDataset(entries, build_train_transform(args.img_size))
        combined_dataset = ConcatDataset([full_supervised_dataset, pseudo_dataset])
        combined_loader = create_loader(
            combined_dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=True,
            pin_memory=device.type == "cuda",
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(best_epoch, 1))
        criterion = nn.CrossEntropyLoss(reduction="none", label_smoothing=args.label_smoothing)
        run_training_without_validation(
            model=model,
            train_loader=combined_loader,
            device=device,
            epochs=best_epoch,
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=criterion,
            pseudo_weight=args.pseudo_weight,
            stage_name="final_fit_semi",
            round_id=round_id,
            metrics_path=metrics_path,
            logger=logger,
        )

    final_model_path = final_dir / "final_model.pt"
    save_checkpoint(final_model_path, model, None, None, 0, 0.0, config)
    test_loader = create_loader(
        FoodUnlabeledDataset(Path(args.data_root) / "testing", build_eval_transform(args.img_size)),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )
    final_submission, pred_count = predict_test(
        model=model,
        loader=test_loader,
        device=device,
        output_csv=final_dir / "predict.csv",
        tta=args.tta,
    )
    summary["final_submission"] = str(final_submission)
    update_stage_summary(output_dir, summary)
    logger(f"[FinalFit] saved final model to {final_model_path} with {pred_count} predictions")
    return {"model_path": final_model_path, "submission": final_submission}


def resolve_default_ssl_ckpt(args, output_dir):
    return Path(args.ssl_ckpt) if args.ssl_ckpt else output_dir / "stage0_ssl_best.pt"


def resolve_default_cls_ckpt(args, output_dir):
    if args.cls_ckpt:
        return Path(args.cls_ckpt)
    for round_id in range(args.pseudo_rounds, 0, -1):
        candidate = output_dir / f"stage2_round{round_id}_best.pt"
        if candidate.exists():
            return candidate
    return output_dir / "stage1_supervised_best.pt"


def validate_args(args):
    if args.tta not in {1, 2}:
        raise ValueError("--tta must be 1 or 2")
    if len(args.pseudo_thresholds) != args.pseudo_rounds:
        raise ValueError("--pseudo-thresholds length must equal --pseudo-rounds")
    if args.mode not in {"full", "ssl_only", "supervised_only", "semi_only", "infer_only"}:
        raise ValueError(f"invalid mode: {args.mode}")


def main():
    parser = argparse.ArgumentParser(description="Food11 three-stage high-score training script")
    parser.add_argument("--data-root", type=str, default="food11")
    parser.add_argument("--output-dir", type=str, default="runs/resnet50_simclr_ssl")
    parser.add_argument("--mode", type=str, default="full")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--ssl-batch-size", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--ssl-epochs", type=int, default=100)
    parser.add_argument("--linear-probe-epochs", type=int, default=5)
    parser.add_argument("--epochs-supervised", type=int, default=35)
    parser.add_argument("--epochs-pseudo", type=int, default=20)
    parser.add_argument("--pseudo-rounds", type=int, default=2)
    parser.add_argument("--pseudo-thresholds", type=float, nargs="+", default=[0.95, 0.92])
    parser.add_argument("--ssl-lr", type=float, default=1e-3)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--projection-dim", type=int, default=128)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--pseudo-weight", type=float, default=0.4)
    parser.add_argument("--tta", type=int, default=2)
    parser.add_argument("--final-fit", type=str2bool, default=False)
    parser.add_argument("--ssl-ckpt", type=str, default="")
    parser.add_argument("--cls-ckpt", type=str, default="")
    args = parser.parse_args()

    validate_args(args)
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = log_factory(output_dir / "train.log")
    logger(f"starting run with mode={args.mode}")

    class_to_idx = build_class_mapping(args.data_root)
    save_json(output_dir / "class_to_idx.json", class_to_idx)
    config = build_runtime_config(args, class_to_idx)
    save_json(output_dir / "config.json", config)
    summary = {}
    update_stage_summary(output_dir, summary)

    metrics_path = output_dir / "metrics.csv"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger(f"device={device}")

    stage0 = None
    stage1 = None
    stage2 = None

    if args.mode in {"full", "ssl_only"}:
        stage0 = run_stage0_ssl(args, device, config, metrics_path, logger, output_dir, summary)
        if args.mode == "ssl_only":
            return

    if args.mode in {"full", "supervised_only"}:
        ssl_ckpt = resolve_default_ssl_ckpt(args, output_dir)
        stage1 = run_stage1_supervised(
            args=args,
            device=device,
            config=config,
            metrics_path=metrics_path,
            logger=logger,
            output_dir=output_dir,
            summary=summary,
            class_to_idx=class_to_idx,
            ssl_ckpt=ssl_ckpt,
        )
        if args.mode == "supervised_only":
            return

    if args.mode in {"full", "semi_only"}:
        cls_ckpt = Path(args.cls_ckpt) if args.cls_ckpt else output_dir / "stage1_supervised_best.pt"
        stage2 = run_stage2_semi(
            args=args,
            device=device,
            config=config,
            metrics_path=metrics_path,
            logger=logger,
            output_dir=output_dir,
            summary=summary,
            class_to_idx=class_to_idx,
            cls_ckpt=cls_ckpt,
        )
        if args.mode == "semi_only":
            return

    if args.mode in {"full", "infer_only"}:
        cls_ckpt = resolve_default_cls_ckpt(args, output_dir)
        test_loader = create_loader(
            FoodUnlabeledDataset(Path(args.data_root) / "testing", build_eval_transform(args.img_size)),
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=False,
            pin_memory=device.type == "cuda",
        )
        model = build_classifier(num_classes=len(class_to_idx)).to(device)
        load_classifier_checkpoint(cls_ckpt, model)
        submission_path, pred_count = predict_test(
            model=model,
            loader=test_loader,
            device=device,
            output_csv=output_dir / "predict.csv",
            tta=args.tta,
        )
        summary["final_submission"] = str(submission_path)
        update_stage_summary(output_dir, summary)
        logger(f"[Inference] wrote {pred_count} predictions to {submission_path}")
        if args.mode == "infer_only":
            return

    if args.final_fit:
        run_final_fit(
            args=args,
            device=device,
            config=config,
            metrics_path=metrics_path,
            logger=logger,
            output_dir=output_dir,
            summary=summary,
            class_to_idx=class_to_idx,
        )


if __name__ == "__main__":
    main()
