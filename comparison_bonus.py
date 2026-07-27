import os
import json
import math
import argparse
import random
from pathlib import Path

import sys
import types
from enum import Enum

def _install_torchvision_stub():
    if "torchvision" in sys.modules:
        return

    torchvision = types.ModuleType("torchvision")
    torchvision.__path__ = []

    io_mod = types.ModuleType("torchvision.io")

    class ImageReadMode(Enum):
        UNCHANGED = 0
        GRAY = 1
        GRAY_ALPHA = 2
        RGB = 3
        RGBA = 4

    def decode_image(*args, **kwargs):
        raise NotImplementedError("torchvision.decode_image is stubbed out for this script")

    io_mod.ImageReadMode = ImageReadMode
    io_mod.decode_image = decode_image

    transforms_mod = types.ModuleType("torchvision.transforms")

    class InterpolationMode(Enum):
        NEAREST = 0
        NEAREST_EXACT = 1
        BILINEAR = 2
        BICUBIC = 3
        BOX = 4
        HAMMING = 5
        LANCZOS = 6

    class _Identity:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, x):
            return x

    transforms_mod.InterpolationMode = InterpolationMode
    transforms_mod.Compose = lambda items=None: _Identity()
    transforms_mod.Resize = _Identity
    transforms_mod.CenterCrop = _Identity
    transforms_mod.ToTensor = _Identity
    transforms_mod.Normalize = _Identity

    torchvision.io = io_mod
    torchvision.transforms = transforms_mod

    sys.modules["torchvision"] = torchvision
    sys.modules["torchvision.io"] = io_mod
    sys.modules["torchvision.transforms"] = transforms_mod
    sys.modules["torchvision.transforms.functional"] = types.ModuleType("torchvision.transforms.functional")
    sys.modules["torchvision._meta_registrations"] = types.ModuleType("torchvision._meta_registrations")
    sys.modules["torchvision.datasets"] = types.ModuleType("torchvision.datasets")
    sys.modules["torchvision.models"] = types.ModuleType("torchvision.models")
    sys.modules["torchvision.ops"] = types.ModuleType("torchvision.ops")
    sys.modules["torchvision.utils"] = types.ModuleType("torchvision.utils")

_install_torchvision_stub()
import torch
import torch.nn as nn
from PIL import Image, ImageOps, ImageEnhance
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import Dataset, DataLoader
import pandas as pd

try:
    from transformers import ChineseCLIPProcessor, ChineseCLIPModel
except ImportError:
    ChineseCLIPProcessor = None
    ChineseCLIPModel = None

CLASS_FILE = "class_names.txt"
TRAIN_ROOT = "train"
TEST_ROOT = "test"
OUTPUT_DIR = "eval_out"
BATCH_SIZE = 32
TOPK = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DEFAULT_MODEL_ID = "OFA-Sys/chinese-clip-vit-base-patch16"
DEFAULT_MODES = ["zero_shot", "few_shot", "few_shot_aug", "lora"]
SUPPORT_SHOTS = 5
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
LORA_EPOCHS = 3
LORA_LR = 2e-4

PINYIN_TO_CN = {
    "baizhanji": "白斩鸡",
    "chashao": "叉烧",
    "congbaoyangrou": "葱爆羊肉",
    "gongbaojiding": "宫保鸡丁",
    "haoyouxilanhua": "蚝油西兰花",
    "hongshaoniuroumian": "红烧牛肉面",
    "hongshaorou": "红烧肉",
    "huiguorou": "回锅肉",
    "jiaozi": "饺子",
    "kaoyashaoe": "烤鸭烧鹅",
    "mapodoufu": "麻婆豆腐",
    "qingzhengluyu": "清蒸鲈鱼",
    "roujiamo": "肉夹馍",
    "shousibaocai": "手撕包菜",
    "shuijingxiajiao": "水晶虾饺",
    "songshuguiyu": "松鼠桂鱼",
    "suancaiyu": "酸菜鱼",
    "suanlatudousi": "酸辣土豆丝",
    "tangculiyu": "糖醋鲤鱼",
    "tangcupaigu": "糖醋排骨",
    "xiaolongtangbao": "小笼汤包",
    "xihongshichaojidan": "西红柿炒鸡蛋",
    "yangzhouchaofan": "扬州炒饭",
    "youmendaxia": "油焖大虾",
    "yuxiangqiezi": "鱼香茄子",
    "yuxiangrousi": "鱼香肉丝",
}

TEMPLATES = [
    "一张{}的照片",
    "一盘{}",
    "这是一道{}",
    "美味的{}",
    "餐桌上的{}",
    "中式菜肴{}",
    "{}，食物照片",
    "{}，中餐",
]

ALIASES = {
    "gongbaojiding": ["宫保鸡丁", "宫保鸡丁炒菜"],
    "roujiamo": ["肉夹馍", "腊汁肉夹馍"],
    "kaoyashaoe": ["烤鸭烧鹅", "烧鹅", "烤鸭"],
}

def load_classes(path):
    with open(path, "r", encoding="utf-8") as f:
        return [x.strip() for x in f if x.strip()]

def build_prompts(cls):
    cn = PINYIN_TO_CN.get(cls, cls)
    names = [cn] + ALIASES.get(cls, [])
    prompts = []
    for name in names:
        for tpl in TEMPLATES:
            prompts.append(tpl.format(name))
    return prompts

def get_image_paths(root, classes):
    items = []
    for cls in classes:
        d = Path(root) / cls
        if not d.exists():
            continue
        for p in d.rglob("*"):
            if p.suffix.lower() in IMG_EXTS:
                items.append((str(p), cls))
    return items

def load_image(p):
    return Image.open(p).convert("RGB")

def l2norm(x):
    if not torch.is_tensor(x):
        raise TypeError(f"l2norm expects tensor, got {type(x)}")
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)

def load_chinese_clip(model_id):
    if ChineseCLIPModel is None or ChineseCLIPProcessor is None:
        raise RuntimeError(
            "当前 transformers 版本不包含 ChineseCLIPModel / ChineseCLIPProcessor。"
            "请先升级 transformers。"
        )
    model = ChineseCLIPModel.from_pretrained(model_id)
    processor = ChineseCLIPProcessor.from_pretrained(model_id)
    return model, processor

def _maybe_project(feature, projection):
    if not torch.is_tensor(feature):
        return feature
    if projection is None or not isinstance(projection, nn.Linear):
        return feature

    dim = feature.shape[-1]
    if dim == projection.out_features:
        return feature
    if dim == projection.in_features:
        return projection(feature)
    return feature

def get_image_features(model, pixel_values):
    if hasattr(model, "get_image_features"):
        out = model.get_image_features(pixel_values=pixel_values)
        if torch.is_tensor(out):
            return out
        if hasattr(out, "image_embeds") and out.image_embeds is not None:
            return out.image_embeds
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            return _maybe_project(out.pooler_output, getattr(model, "visual_projection", None))
        if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
            feat = out.last_hidden_state[:, 0, :]
            return _maybe_project(feat, getattr(model, "visual_projection", None))

    vision_outputs = model.vision_model(pixel_values=pixel_values, return_dict=True)
    pooled = (
        vision_outputs.pooler_output
        if hasattr(vision_outputs, "pooler_output") and vision_outputs.pooler_output is not None
        else vision_outputs.last_hidden_state[:, 0, :]
    )
    return _maybe_project(pooled, getattr(model, "visual_projection", None))

def get_text_features_from_inputs(model, input_ids, attention_mask=None):
    if hasattr(model, "get_text_features"):
        out = model.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
        if torch.is_tensor(out):
            return out
        if hasattr(out, "text_embeds") and out.text_embeds is not None:
            return out.text_embeds
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            return _maybe_project(out.pooler_output, getattr(model, "text_projection", None))
        if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
            feat = out.last_hidden_state[:, 0, :]
            return _maybe_project(feat, getattr(model, "text_projection", None))

    text_outputs = model.text_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        return_dict=True,
    )
    pooled = (
        text_outputs.pooler_output
        if hasattr(text_outputs, "pooler_output") and text_outputs.pooler_output is not None
        else text_outputs.last_hidden_state[:, 0, :]
    )
    return _maybe_project(pooled, getattr(model, "text_projection", None))

class ImageLabelDataset(Dataset):
    def __init__(self, items, class_to_idx, augment=False):
        self.items = list(items)
        self.class_to_idx = class_to_idx
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def _augment(self, image):
        if random.random() < 0.5:
            image = ImageOps.mirror(image)
        if random.random() < 0.7:
            image = image.rotate(random.uniform(-15, 15))
        if random.random() < 0.7:
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.8, 1.2))
        if random.random() < 0.7:
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.8, 1.2))
        if random.random() < 0.7:
            image = ImageEnhance.Color(image).enhance(random.uniform(0.8, 1.2))
        return image

    def __getitem__(self, idx):
        img_path, gt_cls = self.items[idx]
        image = load_image(img_path)
        if self.augment:
            image = self._augment(image)
        return image, self.class_to_idx[gt_cls], img_path, gt_cls

class LoRALinear(nn.Module):
    def __init__(self, base_layer, r=8, alpha=16, dropout=0.05):
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError("LoRALinear only supports nn.Linear")
        self.base = base_layer
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r if r > 0 else 1.0
        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.Linear(base_layer.in_features, r, bias=False)
        self.lora_B = nn.Linear(r, base_layer.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x):
        return self.base(x) + self.lora_B(self.lora_A(self.dropout(x))) * self.scaling

def inject_lora_into_vision(model, r=8, alpha=16, dropout=0.05):
    replaced = 0
    if not hasattr(model, "vision_model"):
        raise RuntimeError("当前模型没有 vision_model，无法注入 LoRA。")

    def replace_module(parent, name):
        nonlocal replaced
        module = getattr(parent, name)
        if isinstance(module, nn.Linear):
            setattr(parent, name, LoRALinear(module, r=r, alpha=alpha, dropout=dropout))
            replaced += 1

    for layer in model.vision_model.encoder.layers:
        attn = layer.self_attn
        replace_module(attn, "q_proj")
        replace_module(attn, "v_proj")

    return replaced

def get_text_features(model, processor, classes):
    model.eval()
    feats = []
    with torch.no_grad():
        for cls in classes:
            prompts = build_prompts(cls)
            inputs = processor(text=prompts, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
            text_feat = get_text_features_from_inputs(
                model,
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
            )
            if not torch.is_tensor(text_feat):
                raise RuntimeError(f"text feature is not tensor: {type(text_feat)}")
            text_feat = l2norm(text_feat)
            text_feat = text_feat.mean(dim=0, keepdim=True)
            text_feat = l2norm(text_feat)
            feats.append(text_feat)
    return torch.cat(feats, dim=0)

@torch.no_grad()
def encode_images(model, processor, items, batch_size=BATCH_SIZE):
    model.eval()
    feats = []
    meta = []
    for i in range(0, len(items), batch_size):
        batch = items[i:i + batch_size]
        images = [load_image(p) for p, _ in batch]
        inputs = processor(images=images, return_tensors="pt").to(DEVICE)
        img_feat = get_image_features(model, inputs["pixel_values"])
        img_feat = l2norm(img_feat)
        feats.append(img_feat.detach().cpu())
        meta.extend(batch)
    return torch.cat(feats, dim=0), meta

def build_support_set(train_items, classes, shots=5, seed=42):
    rng = random.Random(seed)
    by_class = {c: [] for c in classes}
    for item in train_items:
        by_class[item[1]].append(item)
    support = []
    for cls in classes:
        pool = by_class.get(cls, [])
        if not pool:
            continue
        pool = pool[:]
        rng.shuffle(pool)
        support.extend(pool[:shots])
    return support

def get_feat_dim(model):
    if hasattr(model, "visual_projection") and hasattr(model.visual_projection, "out_features"):
        return model.visual_projection.out_features
    if hasattr(model, "config") and hasattr(model.config, "projection_dim"):
        return model.config.projection_dim
    raise RuntimeError("无法推断特征维度。")

def identity_collate(batch):
    return batch

def build_few_shot_prototypes(model, processor, support_items, classes, augment=False):
    class_to_idx = {c: i for i, c in enumerate(classes)}
    dataset = ImageLabelDataset(support_items, class_to_idx, augment=augment)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=identity_collate,
    )

    feat_dim = get_feat_dim(model)
    sums = torch.zeros(len(classes), feat_dim, device=DEVICE)
    counts = torch.zeros(len(classes), device=DEVICE)

    model.eval()
    with torch.no_grad():
        for batch in loader:
            images = [item[0] for item in batch]
            labels = torch.tensor([item[1] for item in batch], device=DEVICE, dtype=torch.long)

            inputs = processor(images=images, return_tensors="pt").to(DEVICE)
            img_feat = get_image_features(model, inputs["pixel_values"])
            img_feat = l2norm(img_feat)

            for feat, label in zip(img_feat, labels):
                idx = int(label.item())
                sums[idx] += feat
                counts[idx] += 1

    counts = counts.clamp_min(1.0).unsqueeze(1)
    prototypes = sums / counts
    prototypes = l2norm(prototypes)
    return prototypes

@torch.no_grad()
def eval_with_text_logits(model, processor, items, classes, text_features, model_name):
    rows = []
    for img_path, gt_cls in tqdm(items, desc=model_name):
        image = load_image(img_path)
        inputs = processor(images=image, return_tensors="pt").to(DEVICE)
        img_feat = get_image_features(model, inputs["pixel_values"])
        img_feat = l2norm(img_feat)

        logits = (img_feat @ text_features.T).squeeze(0)
        probs = logits.softmax(dim=-1)
        topk = torch.topk(probs, k=min(TOPK, len(classes)))
        pred = classes[topk.indices[0].item()]
        topk_classes = [classes[i] for i in topk.indices.tolist()]

        rows.append({
            "model": model_name,
            "image": img_path,
            "gt": gt_cls,
            "pred": pred,
            "top5": "|".join(topk_classes),
            "score": float(topk.values[0].item()),
            "correct": int(pred == gt_cls),
            "top5_correct": int(gt_cls in topk_classes),
        })
    return rows

@torch.no_grad()
def eval_with_prototypes(model, processor, items, classes, prototypes, model_name):
    rows = []
    for img_path, gt_cls in tqdm(items, desc=model_name):
        image = load_image(img_path)
        inputs = processor(images=image, return_tensors="pt").to(DEVICE)
        img_feat = get_image_features(model, inputs["pixel_values"])
        img_feat = l2norm(img_feat)

        logits = (img_feat @ prototypes.T).squeeze(0)
        probs = logits.softmax(dim=-1)
        topk = torch.topk(probs, k=min(TOPK, len(classes)))
        pred = classes[topk.indices[0].item()]
        topk_classes = [classes[i] for i in topk.indices.tolist()]

        rows.append({
            "model": model_name,
            "image": img_path,
            "gt": gt_cls,
            "pred": pred,
            "top5": "|".join(topk_classes),
            "score": float(topk.values[0].item()),
            "correct": int(pred == gt_cls),
            "top5_correct": int(gt_cls in topk_classes),
        })
    return rows

def summarize(df, classes):
    y_true = df["gt"].tolist()
    y_pred = df["pred"].tolist()
    top5_acc = float(df["top5_correct"].mean()) if "top5_correct" in df.columns else None
    return {
        "top1": float(accuracy_score(y_true, y_pred)),
        "top5": top5_acc,
        "report": classification_report(y_true, y_pred, labels=classes, zero_division=0, output_dict=True),
        "cm": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
    }

def train_lora(model, processor, train_items, classes):
    class_to_idx = {c: i for i, c in enumerate(classes)}
    dataset = ImageLabelDataset(train_items, class_to_idx, augment=True)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        drop_last=False,
        collate_fn=identity_collate,
    )

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LORA_LR)
    criterion = nn.CrossEntropyLoss()
    text_features = get_text_features(model, processor, classes).to(DEVICE)

    model.train()
    for _ in range(LORA_EPOCHS):
        pbar = tqdm(loader, desc="LoRA train")
        for batch in pbar:
            images = [item[0] for item in batch]
            labels = torch.tensor([item[1] for item in batch], device=DEVICE, dtype=torch.long)

            inputs = processor(images=images, return_tensors="pt").to(DEVICE)
            img_feat = get_image_features(model, inputs["pixel_values"])
            img_feat = l2norm(img_feat)

            logits = img_feat @ text_features.T
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            pbar.set_postfix(loss=float(loss.item()))

    return model

def run_zero_shot(model, processor, classes, test_items):
    text_features = get_text_features(model, processor, classes)
    return eval_with_text_logits(model, processor, test_items, classes, text_features, "zero_shot")

def run_few_shot(model, processor, classes, train_items, test_items, augment=False, support_shots=5):
    support_items = build_support_set(train_items, classes, shots=support_shots, seed=42)
    prototypes = build_few_shot_prototypes(model, processor, support_items, classes, augment=augment)
    name = "few_shot_aug" if augment else "few_shot"
    return eval_with_prototypes(model, processor, test_items, classes, prototypes, name)

def run_lora(model_id, classes, train_items, test_items):
    model, processor = load_chinese_clip(model_id)
    model = model.to(DEVICE)

    replaced = inject_lora_into_vision(model, r=LORA_R, alpha=LORA_ALPHA, dropout=LORA_DROPOUT)

    for p in model.parameters():
        p.requires_grad = False

    for layer in model.vision_model.encoder.layers:
        attn = layer.self_attn
        for name in ["q_proj", "v_proj"]:
            mod = getattr(attn, name)
            if isinstance(mod, LoRALinear):
                for p in mod.lora_A.parameters():
                    p.requires_grad = True
                for p in mod.lora_B.parameters():
                    p.requires_grad = True

    if hasattr(model, "visual_projection"):
        for p in model.visual_projection.parameters():
            p.requires_grad = True

    if replaced == 0:
        raise RuntimeError("LoRA 注入失败：没有找到可替换的线性层。")

    model = train_lora(model, processor, train_items, classes)
    text_features = get_text_features(model, processor, classes)
    rows = eval_with_text_logits(model, processor, test_items, classes, text_features, "lora")
    return rows

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="*", default=DEFAULT_MODES)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--support-shots", type=int, default=SUPPORT_SHOTS)
    parser.add_argument("--train-root", default=TRAIN_ROOT)
    parser.add_argument("--test-root", default=TEST_ROOT)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    classes = load_classes(CLASS_FILE)
    train_items = get_image_paths(args.train_root, classes)
    test_items = get_image_paths(args.test_root, classes)

    print(f"classes={len(classes)} train={len(train_items)} test={len(test_items)} device={DEVICE}")
    if len(test_items) == 0:
        raise RuntimeError(f"No images found under {args.test_root}")

    model, processor = load_chinese_clip(args.model_id)
    model = model.to(DEVICE)

    all_rows = []
    summary = {}

    if "zero_shot" in args.modes:
        rows = run_zero_shot(model, processor, classes, test_items)
        all_rows.extend(rows)
        summary["zero_shot"] = summarize(pd.DataFrame(rows), classes)
        print(f"zero_shot: top1={summary['zero_shot']['top1']:.4f}, top5={summary['zero_shot']['top5']:.4f}")

    if "few_shot" in args.modes:
        rows = run_few_shot(
            model, processor, classes, train_items, test_items,
            augment=False, support_shots=args.support_shots
        )
        all_rows.extend(rows)
        summary["few_shot"] = summarize(pd.DataFrame(rows), classes)
        print(f"few_shot: top1={summary['few_shot']['top1']:.4f}, top5={summary['few_shot']['top5']:.4f}")

    if "few_shot_aug" in args.modes:
        rows = run_few_shot(
            model, processor, classes, train_items, test_items,
            augment=True, support_shots=args.support_shots
        )
        all_rows.extend(rows)
        summary["few_shot_aug"] = summarize(pd.DataFrame(rows), classes)
        print(f"few_shot_aug: top1={summary['few_shot_aug']['top1']:.4f}, top5={summary['few_shot_aug']['top5']:.4f}")

    if "lora" in args.modes:
        rows = run_lora(args.model_id, classes, train_items, test_items)
        all_rows.extend(rows)
        summary["lora"] = summarize(pd.DataFrame(rows), classes)
        print(f"lora: top1={summary['lora']['top1']:.4f}, top5={summary['lora']['top5']:.4f}")

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(args.output_dir, "predictions.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(args.output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"saved: {os.path.join(args.output_dir, 'predictions.csv')}")
    print(f"saved: {os.path.join(args.output_dir, 'metrics.json')}")

if __name__ == "__main__":
    main()