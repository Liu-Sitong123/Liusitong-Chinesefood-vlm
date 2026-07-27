# comparison_bonus2.py (修复版3)
# 修复 KeyError: 统一使用 class_names 作为标签

import os
import json
import math
import argparse
import random
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image, ImageOps, ImageEnhance
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np

from transformers import ChineseCLIPProcessor, ChineseCLIPModel

# ==================== 配置 ====================
CLASS_FILE = "category.txt"
CLASS_CN_FILE = "category_cn.txt"
TRAIN_ROOT = "train"
TEST_ROOT = "test"
OUTPUT_DIR = "eval_out_lora"
BATCH_SIZE = 32
TOPK = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DEFAULT_MODEL_ID = "OFA-Sys/chinese-clip-vit-base-patch16"
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
LORA_EPOCHS = 3
LORA_LR = 2e-4

# ==================== 加载类别映射 ====================
def load_class_mapping(cn_path):
    df = pd.read_csv(cn_path, sep='\t')
    return dict(zip(df['id'], df['name_zh']))

def load_classes_with_ids(path):
    df = pd.read_csv(path, sep='\t')
    return list(zip(df['id'].tolist(), df['name'].tolist()))

def get_chinese_names(class_ids, id_to_cn):
    return [id_to_cn.get(idx, str(idx)) for idx in class_ids]

# ==================== Prompt模板（优化版） ====================
CATEGORY_SPECIFIC_TEMPLATES = {
    "rice": ["一份{}米饭", "一碗{}", "{}，主食", "蒸熟的{}", "热气腾腾的{}", "盛在碗里的{}", "食堂里的{}", "家常{}"],
    "sushi": ["一份{}寿司", "{}寿司拼盘", "日式{}", "精致的{}"],
    "noodle": ["一碗{}面条", "{}，面食", "一碗热腾腾的{}", "日式{}", "中式{}", "劲道的{}", "汤面{}"],
    "soup": ["一碗{}汤", "{}，汤品", "热汤{}", "清淡的{}", "暖胃的{}"],
    "bread": ["一片{}", "一份{}面包", "烤制的{}", "西式{}", "香软的{}"],
    "meat": ["一份{}肉类菜肴", "{}，荤菜", "烹制的{}", "香嫩的{}", "红烧的{}"],
    "fish": ["一份{}鱼类料理", "{}，海鲜", "煎制的{}", "清蒸的{}", "鲜美的{}"],
    "vegetable": ["一份{}蔬菜", "{}，素菜", "清炒的{}", "清脆的{}", "绿色的{}"],
    "dessert": ["一份{}甜品", "{}，甜点", "精致的{}", "甜美的{}", "诱人的{}"],
    "default": ["一份{}", "一道{}", "{}，料理", "美味的{}", "{}，食物照片", "一盘{}", "可口的{}", "特色{}"],
}

def get_category_type(cls_id, cls_name):
    if cls_id in [1,2,3,4,5,6,8,9,10,11,92,94,99]:
        return "rice"
    if cls_id in [20,21,22,23,24,25,26,27,72,96]:
        return "noodle"
    if cls_id in [36,37,89,90,91]:
        return "soup"
    if cls_id in [12,13,14,15,97]:
        return "bread"
    if cls_id in [42,43,50,51,55,59,60,61,63,64,65,66,73,74,75,80,81,82,83]:
        return "meat"
    if cls_id in [44,45,46,47,48,49,52,57,58,62,76,77,78]:
        return "fish"
    if cls_id in [31,33,34,35,70,86,87,88,93,100]:
        return "vegetable"
    if cls_id in [28,29,30,37,78,95]:
        return "dessert"
    return "default"

def build_optimized_prompts(cls_id, cls_name, cn_name):
    category_type = get_category_type(cls_id, cls_name)
    templates = CATEGORY_SPECIFIC_TEMPLATES.get(category_type, CATEGORY_SPECIFIC_TEMPLATES["default"])
    prompts = []
    for tpl in templates:
        prompts.append(tpl.format(cn_name))
        if cn_name != cls_name:
            prompts.append(tpl.format(cls_name))
    return list(set(prompts))

# ==================== 工具函数 ====================
def get_image_paths(root, class_ids):
    """返回 (图片路径, class_id) 的列表，class_id 为整数"""
    items = []
    for cls_id in class_ids:
        d = Path(root) / str(cls_id)
        if not d.exists():
            continue
        for p in d.rglob("*"):
            if p.suffix.lower() in IMG_EXTS:
                items.append((str(p), cls_id))  # gt 是数字ID
    return items

def load_image(p):
    return Image.open(p).convert("RGB")

def l2norm(x):
    if not torch.is_tensor(x):
        raise TypeError(f"l2norm expects tensor, got {type(x)}")
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)

def load_chinese_clip(model_id):
    if ChineseCLIPModel is None or ChineseCLIPProcessor is None:
        raise RuntimeError("ChineseCLIP not available")
    model = ChineseCLIPModel.from_pretrained(model_id)
    processor = ChineseCLIPProcessor.from_pretrained(model_id)
    return model, processor

def get_multi_view_images(image, num_views=3):
    views = [image]
    w, h = image.size
    crop_size = min(w, h) - 20
    left = (w - crop_size) // 2
    top = (h - crop_size) // 2
    views.append(image.crop((left, top, left + crop_size, top + crop_size)).resize((w, h)))
    views.append(ImageOps.mirror(image))
    return views[:num_views]

# ==================== LoRA 模块 ====================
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

# ==================== 数据集 ====================
class ImageLabelDataset(Dataset):
    def __init__(self, items, class_to_idx, augment=False):
        """
        items: list of (img_path, gt_cls) 其中 gt_cls 是数字ID
        class_to_idx: {class_name: index} 用于训练时的标签
        """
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
        img_path, gt_cls = self.items[idx]  # gt_cls 是数字ID
        image = load_image(img_path)
        if self.augment:
            image = self._augment(image)
        # class_to_idx 的键是数字ID
        return image, self.class_to_idx[gt_cls], img_path, gt_cls

def identity_collate(batch):
    return batch

# ==================== 获取文本特征 ====================
def get_text_features(model, processor, class_ids, cn_names, class_id_name_pairs):
    """构建优化prompt的文本特征"""
    model.eval()
    
    all_prompts_by_class = []
    for idx, (cls_id, cls_name) in enumerate(class_id_name_pairs):
        cn_name = cn_names[idx]
        prompts = build_optimized_prompts(cls_id, cls_name, cn_name)
        all_prompts_by_class.append(prompts)
    
    text_features = []
    with torch.no_grad():
        for prompts in tqdm(all_prompts_by_class, desc="Building text features"):
            class_feats = []
            for prompt in prompts:
                inputs = processor(text=[prompt], return_tensors="pt", padding=True, truncation=True).to(DEVICE)
                text_outputs = model.text_model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask"),
                    return_dict=True
                )
                text_feat = text_outputs.last_hidden_state[:, 0, :]
                text_feat = model.text_projection(text_feat)
                text_feat = l2norm(text_feat)
                class_feats.append(text_feat)
            class_feat = torch.cat(class_feats, dim=0).mean(dim=0, keepdim=True)
            class_feat = l2norm(class_feat)
            text_features.append(class_feat)
    
    return torch.cat(text_features, dim=0)

# ==================== LoRA 训练 ====================
def train_lora(model, processor, train_items, class_ids, class_names):
    """训练 LoRA"""
    # class_to_idx: 数字ID -> 训练标签索引 (0~99)
    class_to_idx = {cls_id: i for i, cls_id in enumerate(class_ids)}
    dataset = ImageLabelDataset(train_items, class_to_idx, augment=True)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        drop_last=False,
        collate_fn=identity_collate,
    )

    # 只优化需要梯度的参数（LoRA参数）
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LORA_LR)
    criterion = nn.CrossEntropyLoss()
    
    # 固定文本特征
    print("Pre-computing text features...")
    id_to_cn = load_class_mapping(CLASS_CN_FILE)
    class_names_cn = [id_to_cn.get(cls_id, str(cls_id)) for cls_id in class_ids]
    class_id_name_pairs = list(zip(class_ids, class_names))
    text_features = get_text_features(model, processor, class_ids, class_names_cn, class_id_name_pairs)
    text_features = text_features.to(DEVICE)

    model.train()
    for epoch in range(LORA_EPOCHS):
        pbar = tqdm(loader, desc=f"LoRA train epoch {epoch+1}/{LORA_EPOCHS}")
        for batch in pbar:
            images = [item[0] for item in batch]
            labels = torch.tensor([item[1] for item in batch], device=DEVICE, dtype=torch.long)

            inputs = processor(images=images, return_tensors="pt").to(DEVICE)
            vision_outputs = model.vision_model(
                pixel_values=inputs["pixel_values"],
                return_dict=True
            )
            img_feat = vision_outputs.last_hidden_state[:, 0, :]
            img_feat = model.visual_projection(img_feat)
            img_feat = l2norm(img_feat)

            logits = img_feat @ text_features.T
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            pbar.set_postfix(loss=float(loss.item()))

    return model

# ==================== 评估 ====================
@torch.no_grad()
def evaluate_lora(model, processor, test_items, class_ids, class_names, class_names_cn, class_id_name_pairs):
    """评估 LoRA 模型"""
    model.eval()
    
    # 构建文本特征
    text_features = get_text_features(model, processor, class_ids, class_names_cn, class_id_name_pairs)
    text_features = text_features.to(DEVICE)
    
    rows = []
    for img_path, gt_cls in tqdm(test_items, desc="Evaluating LoRA"):
        image = load_image(img_path)
        views = get_multi_view_images(image, num_views=3)
        
        view_logits = []
        for view in views:
            inputs = processor(images=view, return_tensors="pt").to(DEVICE)
            vision_outputs = model.vision_model(
                pixel_values=inputs["pixel_values"],
                return_dict=True
            )
            img_feat = vision_outputs.last_hidden_state[:, 0, :]
            img_feat = model.visual_projection(img_feat)
            img_feat = l2norm(img_feat)
            logits = (img_feat @ text_features.T).squeeze(0)
            view_logits.append(logits)
        
        avg_logits = torch.stack(view_logits, dim=0).mean(dim=0)
        probs = avg_logits.softmax(dim=-1)
        topk = torch.topk(probs, k=min(TOPK, len(class_ids)))
        pred_cls = class_names[topk.indices[0].item()]
        topk_classes = [class_names[i] for i in topk.indices.tolist()]
        
        rows.append({
            "model": "lora",
            "image": img_path,
            "gt": gt_cls,
            "pred": pred_cls,
            "top5": "|".join(map(str, topk_classes)),
            "score": float(topk.values[0].item()),
            "correct": int(pred_cls == gt_cls),
            "top5_correct": int(gt_cls in topk_classes),
        })
    
    return rows

def summarize(df, class_names, class_ids):
    y_true = df["gt"].tolist()
    y_pred = df["pred"].tolist()
    
    # 将 y_pred 从英文名转为数字ID
    name_to_id = {name: cid for cid, name in enumerate(class_names)}
    y_pred_ids = [name_to_id.get(p, -1) for p in y_pred]
    
    # 过滤掉无效预测（-1）
    valid_indices = [i for i, p in enumerate(y_pred_ids) if p != -1]
    y_true_filtered = [str(y_true[i]) for i in valid_indices]
    y_pred_filtered = [str(y_pred_ids[i]) for i in valid_indices]
    class_ids_str = [str(cid) for cid in class_ids]
    
    top5_acc = float(df["top5_correct"].mean()) if "top5_correct" in df.columns else None
    
    return {
        "top1": float(accuracy_score(y_true_filtered, y_pred_filtered)),
        "top5": top5_acc,
        "report": classification_report(y_true_filtered, y_pred_filtered, labels=class_ids_str, zero_division=0, output_dict=True),
        "cm": confusion_matrix(y_true_filtered, y_pred_filtered, labels=class_ids_str).tolist(),
    }
# ==================== 主函数 ====================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--train-root", default=TRAIN_ROOT)
    parser.add_argument("--test-root", default=TEST_ROOT)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载数据
    class_id_name_pairs = load_classes_with_ids(CLASS_FILE)
    class_ids = [pair[0] for pair in class_id_name_pairs]
    class_names = [pair[1] for pair in class_id_name_pairs]
    id_to_cn = load_class_mapping(CLASS_CN_FILE)
    class_names_cn = [id_to_cn.get(idx, str(idx)) for idx in class_ids]
    
    train_items = get_image_paths(args.train_root, class_ids)
    test_items = get_image_paths(args.test_root, class_ids)
    
    print(f"classes={len(class_ids)} train={len(train_items)} test={len(test_items)} device={DEVICE}")
    
    if len(test_items) == 0:
        raise RuntimeError(f"No images found under {args.test_root}")
    
    # 加载模型
    print(f"Loading model: {args.model_id}")
    model, processor = load_chinese_clip(args.model_id)
    model = model.to(DEVICE)
    
    # 注入 LoRA
    print("Injecting LoRA into vision encoder...")
    replaced = inject_lora_into_vision(model, r=LORA_R, alpha=LORA_ALPHA, dropout=LORA_DROPOUT)
    
    # 冻结所有参数
    for p in model.parameters():
        p.requires_grad = False
    
    # 只解冻 LoRA 参数和 projection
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
    
    print(f"LoRA injected: {replaced} layers replaced")
    
    # 训练
    print("\n" + "=" * 60)
    print("Starting LoRA training...")
    print("=" * 60)
    model = train_lora(model, processor, train_items, class_ids, class_names)
    
    # 评估
    print("\n" + "=" * 60)
    print("Evaluating LoRA model...")
    print("=" * 60)
    rows = evaluate_lora(model, processor, test_items, class_ids, class_names, class_names_cn, class_id_name_pairs)
    
    # 汇总
    df = pd.DataFrame(rows)
    summary = summarize(df, class_names, class_ids)
    
    print(f"\n=== LoRA Results ===")
    print(f"Top-1: {summary['top1']:.4f} ({summary['top1']*100:.2f}%)")
    print(f"Top-5: {summary['top5']:.4f} ({summary['top5']*100:.2f}%)")
    
    # 保存
    df.to_csv(os.path.join(args.output_dir, "predictions_lora.csv"), index=False, encoding="utf-8-sig")
    
    df_with_cn = df.copy()
    df_with_cn['gt_cn'] = df_with_cn['gt'].map(id_to_cn)
    df_with_cn['pred_cn'] = df_with_cn['pred'].map(id_to_cn)
    df_with_cn.to_csv(os.path.join(args.output_dir, "predictions_lora_with_cn.csv"), index=False, encoding="utf-8-sig")
    
    with open(os.path.join(args.output_dir, "metrics_lora.json"), "w", encoding="utf-8") as f:
        json.dump({
            "model_id": args.model_id,
            "lora_config": {
                "r": LORA_R,
                "alpha": LORA_ALPHA,
                "dropout": LORA_DROPOUT,
                "epochs": LORA_EPOCHS,
                "lr": LORA_LR
            },
            "summary": summary
        }, f, ensure_ascii=False, indent=2)
    
    print(f"\nResults saved to {args.output_dir}/")
    print(f"  predictions_lora.csv")
    print(f"  predictions_lora_with_cn.csv")
    print(f"  metrics_lora.json")

if __name__ == "__main__":
    main()