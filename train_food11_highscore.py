import argparse
import csv
import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image, ImageFilter
from torch.cuda.amp import GradScaler
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision.models import resnet50, resnet101
from tqdm.auto import tqdm


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
NORMALIZE_MEAN = (0.485, 0.456, 0.406)
NORMALIZE_STD = (0.229, 0.224, 0.225)
BACKBONE_BUILDERS = {
    "resnet50": resnet50,
    "resnet101": resnet101,
}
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


def load_json(path, default):
    path = Path(path)
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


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


def expand_round_values(values, rounds, default_value, name):
    if values is None:
        return [default_value] * rounds
    if len(values) != rounds:
        raise ValueError(f"{name} length must equal --pseudo-rounds")
    return list(values)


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


def build_backbone_model(backbone_name):
    builder = BACKBONE_BUILDERS[backbone_name]
    return builder(weights=None)


class SSLResNet(nn.Module):
    def __init__(self, backbone_name, projection_dim):
        super().__init__()
        self.backbone = build_backbone_model(backbone_name)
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


def build_ssl_model(backbone_name, projection_dim):
    return SSLResNet(backbone_name=backbone_name, projection_dim=projection_dim)


def build_classifier(backbone_name, num_classes=11):
    model = build_backbone_model(backbone_name)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes),
    )
    return model


class ModelEMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.module = deepcopy(model).eval()
        for param in self.module.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        model_state = model.state_dict()
        ema_state = self.module.state_dict()
        for key, ema_value in ema_state.items():
            model_value = model_state[key].detach()
            if torch.is_floating_point(ema_value):
                ema_value.mul_(self.decay).add_(model_value, alpha=1.0 - self.decay)
            else:
                ema_value.copy_(model_value)


def maybe_build_ema(model, decay):
    if decay <= 0.0:
        return None
    return ModelEMA(model, decay=decay)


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
            transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.RandomPerspective(distortion_scale=0.15, p=0.2),
            transforms.RandomApply(
                [
                    transforms.ColorJitter(
                        brightness=0.3,
                        contrast=0.3,
                        saturation=0.3,
                        hue=0.03,
                    )
                ],
                p=0.8,
            ),
            transforms.RandomApply([GaussianBlurTransform((0.1, 1.2))], p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
            transforms.RandomErasing(p=0.35, scale=(0.02, 0.18)),
        ]
    )


def build_pseudo_train_transform(img_size):
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply(
                [
                    transforms.ColorJitter(
                        brightness=0.15,
                        contrast=0.15,
                        saturation=0.15,
                        hue=0.015,
                    )
                ],
                p=0.5,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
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


def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    epoch,
    best_metric,
    config,
    ema_model=None,
    extra_state=None,
    include_training_state=True,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "ema_state_dict": ema_model.module.state_dict() if ema_model is not None else None,
        "optimizer_state_dict": optimizer.state_dict() if optimizer and include_training_state else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler and include_training_state else None,
        "epoch": epoch,
        "best_metric": best_metric,
        "config": config,
        "extra_state": extra_state or {},
    }
    try:
        torch.save(checkpoint, tmp_path)
        tmp_path.replace(path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def load_classifier_checkpoint(path, model, optimizer=None, scheduler=None, ema_model=None, use_ema_weights=False):
    checkpoint = torch.load(path, map_location="cpu")
    state_key = "ema_state_dict" if use_ema_weights and checkpoint.get("ema_state_dict") is not None else "model_state_dict"
    model.load_state_dict(checkpoint[state_key])
    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    if ema_model is not None:
        ema_state_dict = checkpoint.get("ema_state_dict")
        if ema_state_dict is not None:
            ema_model.module.load_state_dict(ema_state_dict)
        else:
            ema_model.module.load_state_dict(model.state_dict())
    return checkpoint


def archive_existing_artifacts(output_dir, resume):
    output_dir = Path(output_dir)
    if resume:
        return
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    archive_targets = [
        output_dir / "metrics.csv",
        output_dir / "train.log",
        output_dir / "config.json",
        output_dir / "stage_summary.json",
    ]
    archive_targets.extend(sorted(output_dir.glob("history_*.json")))
    for path in archive_targets:
        if not path.exists():
            continue
        archived = path.with_name(f"{path.stem}_{timestamp}{path.suffix}")
        path.rename(archived)


def build_smoothed_targets(labels, num_classes, label_smoothing):
    targets = F.one_hot(labels, num_classes=num_classes).float()
    if label_smoothing > 0.0:
        targets = targets * (1.0 - label_smoothing) + (label_smoothing / num_classes)
    return targets


def soft_target_cross_entropy(logits, target_probs):
    log_probs = F.log_softmax(logits, dim=1)
    return -(target_probs * log_probs).sum(dim=1)


def rand_bbox(size, lam):
    height, width = size[-2:]
    cut_ratio = math.sqrt(max(0.0, 1.0 - lam))
    cut_width = int(width * cut_ratio)
    cut_height = int(height * cut_ratio)

    center_x = random.randint(0, width - 1)
    center_y = random.randint(0, height - 1)

    x1 = max(center_x - cut_width // 2, 0)
    x2 = min(center_x + cut_width // 2, width)
    y1 = max(center_y - cut_height // 2, 0)
    y2 = min(center_y + cut_height // 2, height)
    return x1, y1, x2, y2


def apply_batch_mix(images, target_probs, sample_weights, mixup_alpha, cutmix_alpha, mix_prob, switch_prob):
    if images.size(0) < 2 or random.random() >= mix_prob:
        return images, target_probs, sample_weights

    use_cutmix = cutmix_alpha > 0.0 and (mixup_alpha <= 0.0 or random.random() < switch_prob)
    permutation = torch.randperm(images.size(0), device=images.device)
    lam = 1.0

    if use_cutmix:
        lam = np.random.beta(cutmix_alpha, cutmix_alpha)
        x1, y1, x2, y2 = rand_bbox(images.size(), lam)
        if x2 > x1 and y2 > y1:
            images = images.clone()
            images[:, :, y1:y2, x1:x2] = images[permutation, :, y1:y2, x1:x2]
            lam = 1.0 - (((x2 - x1) * (y2 - y1)) / (images.size(-1) * images.size(-2)))
        else:
            use_cutmix = False

    if not use_cutmix:
        if mixup_alpha <= 0.0:
            return images, target_probs, sample_weights
        lam = np.random.beta(mixup_alpha, mixup_alpha)
        images = images * lam + images[permutation] * (1.0 - lam)

    mixed_targets = target_probs * lam + target_probs[permutation] * (1.0 - lam)
    mixed_weights = sample_weights * lam + sample_weights[permutation] * (1.0 - lam)
    return images, mixed_targets, mixed_weights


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


def train_cls_one_epoch(
    model,
    loader,
    optimizer,
    scaler,
    device,
    num_classes,
    label_smoothing,
    pseudo_weight,
    pseudo_conf_power,
    mixup_alpha,
    cutmix_alpha,
    mix_prob,
    mix_switch_prob,
    grad_clip,
    ema_model=None,
):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    progress = tqdm(loader, desc="CLS train", leave=False)
    for images, labels, is_pseudo, confidence in progress:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        is_pseudo = is_pseudo.to(device, non_blocking=True)
        confidence = confidence.to(device, non_blocking=True).float()
        metric_labels = labels
        optimizer.zero_grad(set_to_none=True)
        base_weights = torch.where(
            is_pseudo,
            torch.clamp(confidence, min=0.0, max=1.0).pow(pseudo_conf_power) * pseudo_weight,
            torch.ones_like(confidence),
        )
        target_probs = build_smoothed_targets(labels, num_classes=num_classes, label_smoothing=label_smoothing)
        images, target_probs, sample_weights = apply_batch_mix(
            images=images,
            target_probs=target_probs,
            sample_weights=base_weights,
            mixup_alpha=mixup_alpha,
            cutmix_alpha=cutmix_alpha,
            mix_prob=mix_prob,
            switch_prob=mix_switch_prob,
        )
        with get_amp_context(device, scaler.is_enabled()):
            logits = model(images)
            losses = soft_target_cross_entropy(logits, target_probs)
            loss = (losses * sample_weights).sum() / sample_weights.sum().clamp_min(1.0)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        scaler.step(optimizer)
        scaler.update()
        if ema_model is not None:
            ema_model.update(model)

        predictions = logits.argmax(dim=1)
        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (predictions == metric_labels).sum().item()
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


def predict_probabilities(model, images, tta):
    if tta not in {1, 2}:
        raise ValueError("tta must be 1 or 2")
    probabilities = [F.softmax(model(images), dim=1)]
    if tta == 2:
        probabilities.append(F.softmax(model(torch.flip(images, dims=[3])), dim=1))
    return probabilities


@torch.no_grad()
def generate_pseudo_labels(
    model,
    loader,
    device,
    threshold,
    round_id,
    num_classes,
    max_per_class,
    tta,
    require_agreement,
    min_margin,
):
    model.eval()
    thresholded_entries = []
    progress = tqdm(loader, desc=f"Pseudo round {round_id}", leave=False)
    for images, paths in progress:
        images = images.to(device, non_blocking=True)
        probability_views = predict_probabilities(model, images, tta=tta)
        mean_probs = torch.stack(probability_views, dim=0).mean(dim=0)
        confidences, labels = mean_probs.max(dim=1)
        top2 = mean_probs.topk(k=2, dim=1).values
        margins = top2[:, 0] - top2[:, 1]
        predicted_views = [probs.argmax(dim=1) for probs in probability_views]
        if require_agreement:
            agreement_mask = torch.ones_like(labels, dtype=torch.bool)
            for predicted in predicted_views[1:]:
                agreement_mask &= predicted.eq(labels)
        else:
            agreement_mask = torch.ones_like(labels, dtype=torch.bool)

        for path, label, confidence, margin, agreed in zip(
            paths,
            labels.tolist(),
            confidences.tolist(),
            margins.tolist(),
            agreement_mask.tolist(),
        ):
            if agreed and confidence >= threshold and margin >= min_margin:
                thresholded_entries.append(
                    {
                        "path": path,
                        "label": label,
                        "confidence": confidence,
                        "margin": margin,
                        "round": round_id,
                    }
                )
    class_counter_before = Counter(entry["label"] for entry in thresholded_entries)

    if max_per_class > 0:
        by_class = defaultdict(list)
        for entry in thresholded_entries:
            by_class[entry["label"]].append(entry)
        selected_entries = []
        for class_idx in range(num_classes):
            class_entries = sorted(
                by_class.get(class_idx, []),
                key=lambda item: (item["confidence"], item.get("margin", 0.0)),
                reverse=True,
            )
            selected_entries.extend(class_entries[:max_per_class])
        selected_entries.sort(key=lambda item: item["path"])
    else:
        selected_entries = thresholded_entries

    class_counter_after = Counter(entry["label"] for entry in selected_entries)
    conf_total = sum(entry["confidence"] for entry in selected_entries)
    mean_conf = conf_total / len(selected_entries) if selected_entries else 0.0
    return selected_entries, class_counter_before, class_counter_after, mean_conf


@torch.no_grad()
def predict_test(model, loader, device, output_csv, tta):
    model.eval()
    predictions = []
    progress = tqdm(loader, desc="Predict", leave=False)
    for images, _paths in progress:
        images = images.to(device, non_blocking=True)
        probability_views = predict_probabilities(model, images, tta=tta)
        mean_probs = torch.stack(probability_views, dim=0).mean(dim=0)
        predictions.extend(mean_probs.argmax(dim=1).cpu().tolist())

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
    criterion_eval = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scaler = GradScaler(enabled=device.type == "cuda")
    history_path = output_dir / "history_stage1_linear_probe.json"
    history = load_json(history_path, []) if args.resume else []
    last_path = output_dir / "stage1_linear_probe_last.pt"
    ema_model = maybe_build_ema(model, decay=args.ema_decay)
    start_epoch = 1

    if args.resume and last_path.exists():
        checkpoint = load_classifier_checkpoint(
            last_path,
            model,
            optimizer=optimizer,
            scheduler=None,
            ema_model=ema_model,
        )
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        logger(f"[Stage1-LinearProbe] resuming from epoch {start_epoch}")
        if start_epoch > args.linear_probe_epochs:
            return

    for epoch in range(start_epoch, args.linear_probe_epochs + 1):
        train_loss, train_acc = train_cls_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            num_classes=len(config["class_to_idx"]),
            label_smoothing=args.label_smoothing,
            pseudo_weight=args.pseudo_weight,
            pseudo_conf_power=args.pseudo_conf_power,
            mixup_alpha=args.mixup_alpha,
            cutmix_alpha=args.cutmix_alpha,
            mix_prob=0.0,
            mix_switch_prob=args.mix_switch_prob,
            grad_clip=5.0,
            ema_model=ema_model,
        )
        val_loss, val_acc = evaluate_classifier(
            model=ema_model.module if args.use_ema_eval and ema_model is not None else model,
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
        if args.save_last_checkpoints:
            save_checkpoint(last_path, model, optimizer, None, epoch, val_acc, config, ema_model=ema_model)
        logger(
            f"[Stage1-LinearProbe] epoch={epoch}/{args.linear_probe_epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )
    save_json(history_path, history)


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
    criterion_eval = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scaler = GradScaler(enabled=device.type == "cuda")
    history_path = output_dir / "history_stage1_supervised.json"
    history = load_json(history_path, []) if args.resume else []
    best_val_acc = -1.0
    best_epoch = 0
    patience = 0
    best_path = output_dir / "stage1_supervised_best.pt"
    last_path = output_dir / "stage1_supervised_last.pt"
    ema_model = maybe_build_ema(model, decay=args.ema_decay)
    start_epoch = 1

    if args.resume and last_path.exists():
        checkpoint = load_classifier_checkpoint(
            last_path,
            model,
            optimizer=optimizer,
            scheduler=scheduler,
            ema_model=ema_model,
        )
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        best_val_acc = float(checkpoint.get("best_metric", -1.0))
        extra_state = checkpoint.get("extra_state", {})
        best_epoch = int(extra_state.get("best_epoch", 0))
        patience = int(extra_state.get("patience", 0))
        logger(f"[Stage1-Supervised] resuming from epoch {start_epoch}")
        if start_epoch > args.epochs_supervised:
            return {
                "best_path": best_path if best_path.exists() else last_path,
                "last_path": last_path,
                "best_epoch": best_epoch,
                "best_val_acc": best_val_acc,
                "history": history,
            }

    for epoch in range(start_epoch, args.epochs_supervised + 1):
        train_loss, train_acc = train_cls_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            num_classes=len(config["class_to_idx"]),
            label_smoothing=args.label_smoothing,
            pseudo_weight=args.pseudo_weight,
            pseudo_conf_power=args.pseudo_conf_power,
            mixup_alpha=args.mixup_alpha,
            cutmix_alpha=args.cutmix_alpha,
            mix_prob=args.mix_prob,
            mix_switch_prob=args.mix_switch_prob,
            grad_clip=5.0,
            ema_model=ema_model,
        )
        eval_model = ema_model.module if args.use_ema_eval and ema_model is not None else model
        val_loss, val_acc = evaluate_classifier(
            model=eval_model,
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
            save_checkpoint(
                best_path,
                model,
                optimizer,
                scheduler,
                epoch,
                best_val_acc,
                config,
                ema_model=ema_model,
                extra_state={"best_epoch": best_epoch, "patience": patience},
                include_training_state=False,
            )
        else:
            patience += 1
        if patience >= 8:
            logger("[Stage1-Supervised] early stopping triggered")
            break
        if args.save_last_checkpoints:
            save_checkpoint(
                last_path,
                model,
                optimizer,
                scheduler,
                epoch,
                best_val_acc,
                config,
                ema_model=ema_model,
                extra_state={"best_epoch": best_epoch, "patience": patience},
            )
    if args.save_last_checkpoints:
        save_checkpoint(
            last_path,
            model,
            optimizer,
            scheduler,
            epoch,
            best_val_acc,
            config,
            ema_model=ema_model,
            extra_state={"best_epoch": best_epoch, "patience": patience},
        )
    save_json(history_path, history)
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
    epochs,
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
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    criterion_eval = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scaler = GradScaler(enabled=device.type == "cuda")
    history_path = output_dir / f"history_stage2_round{round_id}.json"
    history = load_json(history_path, []) if args.resume else []
    best_val_acc = -1.0
    best_epoch = 0
    patience = 0
    best_path = output_dir / f"stage2_round{round_id}_best.pt"
    last_path = output_dir / f"stage2_round{round_id}_last.pt"
    ema_model = maybe_build_ema(model, decay=args.ema_decay)
    start_epoch = 1

    if args.resume and last_path.exists():
        checkpoint = load_classifier_checkpoint(
            last_path,
            model,
            optimizer=optimizer,
            scheduler=scheduler,
            ema_model=ema_model,
        )
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        best_val_acc = float(checkpoint.get("best_metric", -1.0))
        extra_state = checkpoint.get("extra_state", {})
        best_epoch = int(extra_state.get("best_epoch", 0))
        patience = int(extra_state.get("patience", 0))
        logger(f"[Stage2-Round{round_id}] resuming from epoch {start_epoch}")
        if start_epoch > epochs:
            return {
                "best_path": best_path if best_path.exists() else last_path,
                "last_path": last_path,
                "best_epoch": best_epoch,
                "best_val_acc": best_val_acc,
                "history": history,
            }

    for epoch in range(start_epoch, epochs + 1):
        train_loss, train_acc = train_cls_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            num_classes=len(config["class_to_idx"]),
            label_smoothing=args.label_smoothing,
            pseudo_weight=args.pseudo_weight,
            pseudo_conf_power=args.pseudo_conf_power,
            mixup_alpha=args.mixup_alpha,
            cutmix_alpha=args.cutmix_alpha,
            mix_prob=args.mix_prob,
            mix_switch_prob=args.mix_switch_prob,
            grad_clip=5.0,
            ema_model=ema_model,
        )
        eval_model = ema_model.module if args.use_ema_eval and ema_model is not None else model
        val_loss, val_acc = evaluate_classifier(
            model=eval_model,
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
            f"[Stage2-Round{round_id}] epoch={epoch}/{epochs} "
            f"threshold={threshold:.2f} train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
            f"pseudo_count={pseudo_count} pseudo_mean_conf={pseudo_mean_conf:.4f}"
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            patience = 0
            save_checkpoint(
                best_path,
                model,
                optimizer,
                scheduler,
                epoch,
                best_val_acc,
                config,
                ema_model=ema_model,
                extra_state={"best_epoch": best_epoch, "patience": patience},
                include_training_state=False,
            )
        else:
            patience += 1
        if patience >= 8:
            logger(f"[Stage2-Round{round_id}] early stopping triggered")
            break
        if args.save_last_checkpoints:
            save_checkpoint(
                last_path,
                model,
                optimizer,
                scheduler,
                epoch,
                best_val_acc,
                config,
                ema_model=ema_model,
                extra_state={"best_epoch": best_epoch, "patience": patience},
            )
    if args.save_last_checkpoints:
        save_checkpoint(
            last_path,
            model,
            optimizer,
            scheduler,
            epoch,
            best_val_acc,
            config,
            ema_model=ema_model,
            extra_state={"best_epoch": best_epoch, "patience": patience},
        )
    save_json(history_path, history)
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
        writer.writerow(["path", "label", "confidence", "margin", "round"])
        for entry in entries:
            writer.writerow(
                [
                    entry["path"],
                    entry["label"],
                    entry["confidence"],
                    entry.get("margin", 0.0),
                    entry["round"],
                ]
            )


def load_pseudo_csv(path):
    entries = []
    with Path(path).open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            entries.append(
                {
                    "path": row["path"],
                    "label": int(row["label"]),
                    "confidence": float(row["confidence"]),
                    "margin": float(row.get("margin", 0.0) or 0.0),
                    "round": int(row["round"]),
                }
            )
    return entries


def update_stage_summary(output_dir, summary):
    save_json(Path(output_dir) / "stage_summary.json", summary)


def build_runtime_config(args, class_to_idx):
    return {
        "data_root": args.data_root,
        "output_dir": args.output_dir,
        "mode": args.mode,
        "backbone": args.backbone,
        "img_size": args.img_size,
        "ssl_batch_size": args.ssl_batch_size,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "ssl_epochs": args.ssl_epochs,
        "linear_probe_epochs": args.linear_probe_epochs,
        "epochs_supervised": args.epochs_supervised,
        "epochs_pseudo": args.epochs_pseudo,
        "epochs_pseudo_rounds": args.epochs_pseudo_rounds,
        "pseudo_rounds": args.pseudo_rounds,
        "pseudo_thresholds": args.pseudo_thresholds,
        "ssl_lr": args.ssl_lr,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "temperature": args.temperature,
        "projection_dim": args.projection_dim,
        "label_smoothing": args.label_smoothing,
        "mixup_alpha": args.mixup_alpha,
        "cutmix_alpha": args.cutmix_alpha,
        "mix_prob": args.mix_prob,
        "mix_switch_prob": args.mix_switch_prob,
        "ema_decay": args.ema_decay,
        "use_ema_eval": args.use_ema_eval,
        "pseudo_weight": args.pseudo_weight,
        "pseudo_conf_power": args.pseudo_conf_power,
        "pseudo_max_per_class": args.pseudo_max_per_class,
        "pseudo_max_per_class_rounds": args.pseudo_max_per_class_rounds,
        "pseudo_tta": args.pseudo_tta,
        "pseudo_require_agreement": args.pseudo_require_agreement,
        "pseudo_min_margin": args.pseudo_min_margin,
        "pseudo_min_margin_rounds": args.pseudo_min_margin_rounds,
        "tta": args.tta,
        "final_fit": args.final_fit,
        "resume": args.resume,
        "save_last_checkpoints": args.save_last_checkpoints,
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
    model = build_ssl_model(args.backbone, args.projection_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.ssl_lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.ssl_epochs, 1))
    scaler = GradScaler(enabled=device.type == "cuda")
    history_path = output_dir / "history_stage0_ssl.json"
    history = load_json(history_path, []) if args.resume else []
    best_loss = math.inf
    best_path = output_dir / "stage0_ssl_best.pt"
    last_path = output_dir / "stage0_ssl_last.pt"
    start_epoch = 1

    if args.resume and last_path.exists():
        checkpoint = load_classifier_checkpoint(last_path, model, optimizer=optimizer, scheduler=scheduler)
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        best_loss = float(checkpoint.get("best_metric", math.inf))
        logger(f"[Stage0-SSL] resuming from epoch {start_epoch}")
        if start_epoch > args.ssl_epochs:
            summary["ssl_best_loss"] = best_loss
            update_stage_summary(output_dir, summary)
            return {
                "best_path": best_path if best_path.exists() else last_path,
                "last_path": last_path,
                "best_loss": best_loss,
                "history": history,
            }

    for epoch in range(start_epoch, args.ssl_epochs + 1):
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
            save_checkpoint(
                best_path,
                model,
                optimizer,
                scheduler,
                epoch,
                best_loss,
                config,
                include_training_state=False,
            )
        if args.save_last_checkpoints:
            save_checkpoint(last_path, model, optimizer, scheduler, epoch, best_loss, config)

    save_json(history_path, history)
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
    model = build_classifier(args.backbone, num_classes=len(class_to_idx)).to(device)
    supervised_last = output_dir / "stage1_supervised_last.pt"
    if args.resume and supervised_last.exists():
        logger("[Stage1] resuming directly from supervised last checkpoint")
    else:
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
        round_idx = round_id - 1
        epochs_pseudo = args.epochs_pseudo_rounds[round_idx]
        threshold = args.pseudo_thresholds[round_id - 1]
        max_per_class = args.pseudo_max_per_class_rounds[round_idx]
        min_margin = args.pseudo_min_margin_rounds[round_idx]
        pseudo_csv = output_dir / f"pseudo_round{round_id}.csv"
        round_last = output_dir / f"stage2_round{round_id}_last.pt"
        if args.resume and round_last.exists() and pseudo_csv.exists():
            entries = load_pseudo_csv(pseudo_csv)
            class_counter_before = Counter(entry["label"] for entry in entries)
            class_counter_after = class_counter_before.copy()
            mean_conf = sum(entry["confidence"] for entry in entries) / len(entries) if entries else 0.0
            logger(f"[Stage2-Round{round_id}] reusing {len(entries)} pseudo labels from {pseudo_csv}")
        else:
            model = build_classifier(args.backbone, num_classes=len(class_to_idx)).to(device)
            load_classifier_checkpoint(current_ckpt, model, use_ema_weights=args.use_ema_eval)
            entries, class_counter_before, class_counter_after, mean_conf = generate_pseudo_labels(
                model=model,
                loader=unlabeled_loader,
                device=device,
                threshold=threshold,
                round_id=round_id,
                num_classes=len(class_to_idx),
                max_per_class=max_per_class,
                tta=args.pseudo_tta,
                require_agreement=args.pseudo_require_agreement,
                min_margin=min_margin,
            )
            write_pseudo_csv(pseudo_csv, entries)
        logger(
            f"[Stage2-Round{round_id}] threshold={threshold:.2f} epochs={epochs_pseudo} "
            f"max_per_class={max_per_class} min_margin={min_margin:.2f} "
            f"pseudo_count_before_cap={sum(class_counter_before.values())} "
            f"pseudo_count_after_cap={len(entries)} mean_conf={mean_conf:.4f} "
            f"class_dist_before={dict(sorted(class_counter_before.items()))} "
            f"class_dist_after={dict(sorted(class_counter_after.items()))}"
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

        pseudo_dataset = PseudoLabeledDataset(entries, build_pseudo_train_transform(args.img_size))
        combined_dataset = ConcatDataset([labeled_dataset, pseudo_dataset])
        train_loader = create_loader(
            combined_dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=True,
            pin_memory=device.type == "cuda",
        )

        model = build_classifier(args.backbone, num_classes=len(class_to_idx)).to(device)
        load_classifier_checkpoint(current_ckpt, model, use_ema_weights=args.use_ema_eval)
        result = run_semi_round(
            round_id=round_id,
            threshold=threshold,
            epochs=epochs_pseudo,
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
    pseudo_weight,
    pseudo_conf_power,
    label_smoothing,
    mixup_alpha,
    cutmix_alpha,
    mix_prob,
    mix_switch_prob,
    ema_decay,
    num_classes,
    stage_name,
    round_id,
    metrics_path,
    logger,
):
    scaler = GradScaler(enabled=device.type == "cuda")
    ema_model = maybe_build_ema(model, decay=ema_decay)
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_cls_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            num_classes=num_classes,
            label_smoothing=label_smoothing,
            pseudo_weight=pseudo_weight,
            pseudo_conf_power=pseudo_conf_power,
            mixup_alpha=mixup_alpha,
            cutmix_alpha=cutmix_alpha,
            mix_prob=mix_prob,
            mix_switch_prob=mix_switch_prob,
            grad_clip=5.0,
            ema_model=ema_model,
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
    if ema_model is not None:
        model.load_state_dict(ema_model.module.state_dict())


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

    model = build_classifier(args.backbone, num_classes=len(class_to_idx)).to(device)
    load_backbone_from_ssl(ssl_ckpt, model)

    freeze_backbone(model)
    lp_optimizer = torch.optim.AdamW(model.fc.parameters(), lr=1e-3, weight_decay=args.weight_decay)
    run_training_without_validation(
        model=model,
        train_loader=supervised_loader,
        device=device,
        epochs=args.linear_probe_epochs,
        optimizer=lp_optimizer,
        scheduler=None,
        pseudo_weight=args.pseudo_weight,
        pseudo_conf_power=args.pseudo_conf_power,
        label_smoothing=args.label_smoothing,
        mixup_alpha=args.mixup_alpha,
        cutmix_alpha=args.cutmix_alpha,
        mix_prob=0.0,
        mix_switch_prob=args.mix_switch_prob,
        ema_decay=args.ema_decay,
        num_classes=len(class_to_idx),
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
    run_training_without_validation(
        model=model,
        train_loader=supervised_loader,
        device=device,
        epochs=best_epoch_stage1,
        optimizer=ft_optimizer,
        scheduler=ft_scheduler,
        pseudo_weight=args.pseudo_weight,
        pseudo_conf_power=args.pseudo_conf_power,
        label_smoothing=args.label_smoothing,
        mixup_alpha=args.mixup_alpha,
        cutmix_alpha=args.cutmix_alpha,
        mix_prob=args.mix_prob,
        mix_switch_prob=args.mix_switch_prob,
        ema_decay=args.ema_decay,
        num_classes=len(class_to_idx),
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
        round_idx = round_id - 1
        best_epoch = int(summary.get(f"semi_round{round_id}_best_epoch") or 0)
        if best_epoch <= 0:
            logger(f"[FinalFit-Round{round_id}] skipped because development best epoch is 0")
            continue
        threshold = args.pseudo_thresholds[round_id - 1]
        max_per_class = args.pseudo_max_per_class_rounds[round_idx]
        min_margin = args.pseudo_min_margin_rounds[round_idx]
        entries, class_counter_before, class_counter_after, mean_conf = generate_pseudo_labels(
            model=model,
            loader=unlabeled_loader,
            device=device,
            threshold=threshold,
            round_id=round_id,
            num_classes=len(class_to_idx),
            max_per_class=max_per_class,
            tta=args.pseudo_tta,
            require_agreement=args.pseudo_require_agreement,
            min_margin=min_margin,
        )
        logger(
            f"[FinalFit-Round{round_id}] threshold={threshold:.2f} best_epoch={best_epoch} "
            f"max_per_class={max_per_class} min_margin={min_margin:.2f} "
            f"pseudo_count_before_cap={sum(class_counter_before.values())} "
            f"pseudo_count_after_cap={len(entries)} mean_conf={mean_conf:.4f} "
            f"class_dist_before={dict(sorted(class_counter_before.items()))} "
            f"class_dist_after={dict(sorted(class_counter_after.items()))}"
        )
        if not entries:
            continue
        pseudo_dataset = PseudoLabeledDataset(entries, build_pseudo_train_transform(args.img_size))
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
        run_training_without_validation(
            model=model,
            train_loader=combined_loader,
            device=device,
            epochs=best_epoch,
            optimizer=optimizer,
            scheduler=scheduler,
            pseudo_weight=args.pseudo_weight,
            pseudo_conf_power=args.pseudo_conf_power,
            label_smoothing=args.label_smoothing,
            mixup_alpha=args.mixup_alpha,
            cutmix_alpha=args.cutmix_alpha,
            mix_prob=args.mix_prob,
            mix_switch_prob=args.mix_switch_prob,
            ema_decay=args.ema_decay,
            num_classes=len(class_to_idx),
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
    if args.backbone not in BACKBONE_BUILDERS:
        raise ValueError(f"unsupported backbone: {args.backbone}")
    if args.tta not in {1, 2}:
        raise ValueError("--tta must be 1 or 2")
    if args.pseudo_tta not in {1, 2}:
        raise ValueError("--pseudo-tta must be 1 or 2")
    if len(args.pseudo_thresholds) != args.pseudo_rounds:
        raise ValueError("--pseudo-thresholds length must equal --pseudo-rounds")
    if args.pseudo_max_per_class < 0:
        raise ValueError("--pseudo-max-per-class must be >= 0")
    if args.pseudo_conf_power <= 0:
        raise ValueError("--pseudo-conf-power must be > 0")
    if args.mixup_alpha < 0 or args.cutmix_alpha < 0:
        raise ValueError("--mixup-alpha and --cutmix-alpha must be >= 0")
    for name, value in {
        "--mix-prob": args.mix_prob,
        "--mix-switch-prob": args.mix_switch_prob,
    }.items():
        if not (0.0 <= value <= 1.0):
            raise ValueError(f"{name} must be in [0, 1]")
    if not (0.0 <= args.ema_decay < 1.0):
        raise ValueError("--ema-decay must be in [0, 1)")
    if args.pseudo_min_margin < 0.0 or args.pseudo_min_margin > 1.0:
        raise ValueError("--pseudo-min-margin must be in [0, 1]")
    if args.mode not in {"full", "ssl_only", "supervised_only", "semi_only", "infer_only"}:
        raise ValueError(f"invalid mode: {args.mode}")
    if args.epochs_pseudo_rounds is not None and len(args.epochs_pseudo_rounds) != args.pseudo_rounds:
        raise ValueError("--epochs-pseudo-rounds length must equal --pseudo-rounds")
    if args.pseudo_max_per_class_rounds is not None and len(args.pseudo_max_per_class_rounds) != args.pseudo_rounds:
        raise ValueError("--pseudo-max-per-class-rounds length must equal --pseudo-rounds")
    if args.pseudo_min_margin_rounds is not None and len(args.pseudo_min_margin_rounds) != args.pseudo_rounds:
        raise ValueError("--pseudo-min-margin-rounds length must equal --pseudo-rounds")
    if args.epochs_pseudo_rounds is not None and any(value <= 0 for value in args.epochs_pseudo_rounds):
        raise ValueError("--epochs-pseudo-rounds values must be > 0")
    if args.pseudo_max_per_class_rounds is not None and any(value < 0 for value in args.pseudo_max_per_class_rounds):
        raise ValueError("--pseudo-max-per-class-rounds values must be >= 0")
    if args.pseudo_min_margin_rounds is not None and any(value < 0.0 or value > 1.0 for value in args.pseudo_min_margin_rounds):
        raise ValueError("--pseudo-min-margin-rounds values must be in [0, 1]")


def resolve_round_specific_args(args):
    args.epochs_pseudo_rounds = expand_round_values(
        args.epochs_pseudo_rounds,
        rounds=args.pseudo_rounds,
        default_value=args.epochs_pseudo,
        name="--epochs-pseudo-rounds",
    )
    args.pseudo_max_per_class_rounds = expand_round_values(
        args.pseudo_max_per_class_rounds,
        rounds=args.pseudo_rounds,
        default_value=args.pseudo_max_per_class,
        name="--pseudo-max-per-class-rounds",
    )
    args.pseudo_min_margin_rounds = expand_round_values(
        args.pseudo_min_margin_rounds,
        rounds=args.pseudo_rounds,
        default_value=args.pseudo_min_margin,
        name="--pseudo-min-margin-rounds",
    )


def main():
    parser = argparse.ArgumentParser(description="Food11 three-stage high-score training script")
    parser.add_argument("--data-root", type=str, default="food11")
    parser.add_argument("--output-dir", type=str, default="runs/resnet50_simclr_ssl")
    parser.add_argument("--mode", type=str, default="full")
    parser.add_argument("--backbone", type=str, default="resnet50", choices=sorted(BACKBONE_BUILDERS))
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--ssl-batch-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--ssl-epochs", type=int, default=100)
    parser.add_argument("--linear-probe-epochs", type=int, default=5)
    parser.add_argument("--epochs-supervised", type=int, default=60)
    parser.add_argument("--epochs-pseudo", type=int, default=16)
    parser.add_argument("--epochs-pseudo-rounds", type=int, nargs="+", default=None)
    parser.add_argument("--pseudo-rounds", type=int, default=2)
    parser.add_argument("--pseudo-thresholds", type=float, nargs="+", default=[0.92, 0.91])
    parser.add_argument("--ssl-lr", type=float, default=1e-3)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--projection-dim", type=int, default=128)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--mixup-alpha", type=float, default=0.4)
    parser.add_argument("--cutmix-alpha", type=float, default=1.0)
    parser.add_argument("--mix-prob", type=float, default=0.5)
    parser.add_argument("--mix-switch-prob", type=float, default=0.5)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--use-ema-eval", type=str2bool, default=True)
    parser.add_argument("--pseudo-weight", type=float, default=0.4)
    parser.add_argument("--pseudo-conf-power", type=float, default=1.0)
    parser.add_argument("--pseudo-max-per-class", type=int, default=160)
    parser.add_argument("--pseudo-max-per-class-rounds", type=int, nargs="+", default=None)
    parser.add_argument("--pseudo-tta", type=int, default=2)
    parser.add_argument("--pseudo-require-agreement", type=str2bool, default=True)
    parser.add_argument("--pseudo-min-margin", type=float, default=0.10)
    parser.add_argument("--pseudo-min-margin-rounds", type=float, nargs="+", default=None)
    parser.add_argument("--tta", type=int, default=2)
    parser.add_argument("--final-fit", type=str2bool, default=False)
    parser.add_argument("--resume", type=str2bool, default=False)
    parser.add_argument("--save-last-checkpoints", type=str2bool, default=False)
    parser.add_argument("--ssl-ckpt", type=str, default="")
    parser.add_argument("--cls-ckpt", type=str, default="")
    args = parser.parse_args()

    validate_args(args)
    resolve_round_specific_args(args)
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_existing_artifacts(output_dir, resume=args.resume)
    logger = log_factory(output_dir / "train.log")
    logger(f"starting run with mode={args.mode}")

    class_to_idx = build_class_mapping(args.data_root)
    save_json(output_dir / "class_to_idx.json", class_to_idx)
    config = build_runtime_config(args, class_to_idx)
    save_json(output_dir / "config.json", config)
    summary = load_json(output_dir / "stage_summary.json", {}) if args.resume else {}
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
        model = build_classifier(args.backbone, num_classes=len(class_to_idx)).to(device)
        load_classifier_checkpoint(cls_ckpt, model, use_ema_weights=args.use_ema_eval)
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
