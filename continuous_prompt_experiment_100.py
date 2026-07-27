# continuous_prompt_experiment_100.py (优化版)
# 新增：学习率自动下降 (ReduceLROnPlateau)
# K值提升到16

import os
import json
import random
import math
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageOps, ImageEnhance
from tqdm import tqdm
from sklearn.metrics import accuracy_score
import pandas as pd
import numpy as np

try:
    from transformers import ChineseCLIPProcessor, ChineseCLIPModel
except ImportError:
    raise RuntimeError("请先安装 transformers: pip install transformers")

# ===================== 配置 =====================
CONFIG = {
    "class_file": "category.txt",
    "class_cn_file": "category_cn.txt",
    "train_root": "train",
    "test_root": "test",
    "output_dir": "exp_continuous_prompt_100",
    "model_id": "OFA-Sys/chinese-clip-vit-base-patch16",
    "shots": 16,  # 从8提升到16
    "num_prompts": 4,
    "routing_hidden_dim": 64,
    "epochs": 50,  # 增加轮数
    "lr": 1e-3,
    "batch_size": 16,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "seed": 42,
}

DEVICE = CONFIG["device"]
print(f"Using device: {DEVICE}")

# ===================== 加载类别 =====================
def load_class_mapping(cn_path):
    df = pd.read_csv(cn_path, sep='\t')
    return dict(zip(df['id'], df['name_zh']))

def load_classes_with_ids(path):
    df = pd.read_csv(path, sep='\t')
    return list(zip(df['id'].tolist(), df['name'].tolist()))

# 加载数据
class_id_name_pairs = load_classes_with_ids(CONFIG["class_file"])
class_ids = [pair[0] for pair in class_id_name_pairs]
class_names = [pair[1] for pair in class_id_name_pairs]
id_to_cn = load_class_mapping(CONFIG["class_cn_file"])
class_names_cn = [id_to_cn.get(idx, str(idx)) for idx in class_ids]

NUM_CLASSES = len(class_ids)
print(f"Loaded {NUM_CLASSES} classes")

# ===================== Prompt模板 =====================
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

# ===================== 数据加载 =====================
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def get_image_paths(root, class_ids):
    items = []
    for cls_id in class_ids:
        d = Path(root) / str(cls_id)
        if not d.exists():
            continue
        for p in d.rglob("*"):
            if p.suffix.lower() in IMG_EXTS:
                items.append((str(p), cls_id))
    return items

def load_image(p):
    return Image.open(p).convert("RGB")

def sample_k_shot(items, class_ids, k, seed=42):
    rng = random.Random(seed)
    by_class = {cid: [] for cid in class_ids}
    for item in items:
        by_class[item[1]].append(item)
    
    sampled = []
    for cid in class_ids:
        pool = by_class.get(cid, [])
        if len(pool) < k:
            print(f"Warning: class {cid} only has {len(pool)} images, using all")
            sampled.extend(pool)
        else:
            sampled.extend(rng.sample(pool, k))
    return sampled

# ===================== 数据集 =====================
class PromptDataset(Dataset):
    def __init__(self, items, class_to_idx, augment=False):
        self.items = items
        self.class_to_idx = class_to_idx
        self.augment = augment
    
    def _augment(self, image):
        if random.random() < 0.5:
            image = ImageOps.mirror(image)
        if random.random() < 0.5:
            image = image.rotate(random.uniform(-10, 10))
        if random.random() < 0.5:
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.9, 1.1))
        return image
    
    def __len__(self):
        return len(self.items)
    
    def __getitem__(self, idx):
        img_path, gt_cls = self.items[idx]
        image = load_image(img_path)
        if self.augment:
            image = self._augment(image)
        return image, self.class_to_idx[gt_cls], img_path, gt_cls

# ===================== 连续Prompt模块 =====================
class ContinuousPrompt(nn.Module):
    def __init__(self, embed_dim, num_prompts=4):
        super().__init__()
        self.prompts = nn.Parameter(torch.randn(num_prompts, embed_dim) * 0.02)
        self.num_prompts = num_prompts
    
    def forward(self, class_embedding, image_feature=None):
        if class_embedding.dim() == 1:
            class_embedding = class_embedding.unsqueeze(0)
        elif class_embedding.dim() == 3:
            class_embedding = class_embedding.squeeze(0)
        
        all_features = []
        for i in range(class_embedding.shape[0]):
            cls_emb = class_embedding[i:i+1]
            combined = torch.cat([self.prompts, cls_emb], dim=0)
            feat = combined.mean(dim=0, keepdim=True)
            all_features.append(feat)
        return torch.cat(all_features, dim=0)

class MultiStylePrompt(nn.Module):
    def __init__(self, embed_dim, num_prompts=4, routing_hidden_dim=64):
        super().__init__()
        self.prompt_style_a = nn.Parameter(torch.randn(num_prompts, embed_dim) * 0.02)
        self.prompt_style_b = nn.Parameter(torch.randn(num_prompts, embed_dim) * 0.02)
        self.prompt_style_c = nn.Parameter(torch.randn(num_prompts, embed_dim) * 0.02)
        self.num_prompts = num_prompts
        
        self.router = nn.Sequential(
            nn.Linear(embed_dim, routing_hidden_dim),
            nn.ReLU(),
            nn.Linear(routing_hidden_dim, 3),
            nn.Softmax(dim=-1)
        )
    
    def _ensure_2d(self, x):
        if x.dim() == 1:
            return x.unsqueeze(0)
        elif x.dim() == 3:
            return x.squeeze(0)
        return x
    
    def get_style_features(self, class_embedding, style_idx):
        class_embedding = self._ensure_2d(class_embedding)
        if style_idx == 0:
            prompts = self.prompt_style_a
        elif style_idx == 1:
            prompts = self.prompt_style_b
        else:
            prompts = self.prompt_style_c
        combined = torch.cat([prompts, class_embedding], dim=0)
        return combined.mean(dim=0, keepdim=True)
    
    def forward(self, class_embeddings, image_feature=None):
        if class_embeddings.dim() == 1:
            class_embeddings = class_embeddings.unsqueeze(0)
        elif class_embeddings.dim() == 3:
            class_embeddings = class_embeddings.squeeze(0)
        
        if image_feature is not None and image_feature.dim() == 2:
            batch_size = image_feature.shape[0]
            all_results = []
            for b in range(batch_size):
                img_feat = image_feature[b:b+1]
                weights = self.router(img_feat)
                
                class_features = []
                for i in range(class_embeddings.shape[0]):
                    cls_emb = class_embeddings[i:i+1]
                    feat_a = self.get_style_features(cls_emb, 0)
                    feat_b = self.get_style_features(cls_emb, 1)
                    feat_c = self.get_style_features(cls_emb, 2)
                    weighted = weights[0, 0] * feat_a + weights[0, 1] * feat_b + weights[0, 2] * feat_c
                    class_features.append(weighted)
                all_results.append(torch.cat(class_features, dim=0))
            return torch.stack(all_results, dim=0)
        else:
            class_features = []
            for i in range(class_embeddings.shape[0]):
                cls_emb = class_embeddings[i:i+1]
                feat_a = self.get_style_features(cls_emb, 0)
                feat_b = self.get_style_features(cls_emb, 1)
                feat_c = self.get_style_features(cls_emb, 2)
                avg = (feat_a + feat_b + feat_c) / 3
                class_features.append(avg)
            return torch.cat(class_features, dim=0)

# ===================== 工具函数 =====================
def l2norm(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)

def get_text_embedding(model, processor, text):
    inputs = processor(text=text, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
    with torch.no_grad():
        outputs = model.text_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            return_dict=True
        )
        feat = outputs.last_hidden_state[:, 0, :]
        feat = model.text_projection(feat)
        return l2norm(feat)

# ==================== 评估函数 ====================
def evaluate_with_prompt(model, processor, prompt_module, test_items, class_ids, class_names_cn, is_multi_style=False):
    model.eval()
    prompt_module.eval()
    
    class_embeds = []
    for cn_name in class_names_cn:
        emb = get_text_embedding(model, processor, cn_name)
        class_embeds.append(emb)
    class_embeds = torch.cat(class_embeds, dim=0).to(DEVICE)
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for img_path, gt_cls in tqdm(test_items, desc="Evaluating"):
            image = load_image(img_path)
            inputs = processor(images=image, return_tensors="pt").to(DEVICE)
            
            image_outputs = model.vision_model(
                pixel_values=inputs["pixel_values"],
                return_dict=True
            )
            img_feat = image_outputs.last_hidden_state[:, 0, :]
            img_feat = model.visual_projection(img_feat)
            img_feat = l2norm(img_feat)
            
            text_feat = prompt_module(class_embeds, img_feat)
            
            if is_multi_style:
                text_feat = text_feat.squeeze(0)
            
            text_feat = l2norm(text_feat)
            
            logits = img_feat @ text_feat.T
            pred_idx = logits.argmax(dim=-1).item()
            pred_cls = class_ids[pred_idx]
            
            if pred_cls == gt_cls:
                correct += 1
            total += 1
    
    return correct / total if total > 0 else 0.0

# ==================== 固定模板Baseline ====================
def train_fixed_template_head(model, processor, train_items, test_items, class_ids, class_names_cn, config):
    model = model.to(DEVICE)
    model.eval()
    
    embed_dim = model.config.projection_dim
    head = nn.Linear(embed_dim, len(class_ids)).to(DEVICE)
    head.train()
    
    class_to_idx = {cid: i for i, cid in enumerate(class_ids)}
    train_dataset = PromptDataset(train_items, class_to_idx, augment=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        collate_fn=lambda batch: batch
    )
    
    optimizer = torch.optim.AdamW(head.parameters(), lr=config["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=5
)
    criterion = nn.CrossEntropyLoss()
    
    print(f"Training fixed template head with {len(train_items)} samples...")
    for epoch in range(config["epochs"]):
        head.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['epochs']}")
        for batch in pbar:
            images = [item[0] for item in batch]
            labels = torch.tensor(
                [item[1] for item in batch],
                device=DEVICE,
                dtype=torch.long
            )
            
            inputs = processor(images=images, return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                image_outputs = model.vision_model(
                    pixel_values=inputs["pixel_values"],
                    return_dict=True
                )
                img_feat = image_outputs.last_hidden_state[:, 0, :]
                img_feat = model.visual_projection(img_feat)
                img_feat = l2norm(img_feat)
            
            logits = head(img_feat)
            loss = criterion(logits, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item())
        
        avg_loss = total_loss / len(train_loader)
        scheduler.step(avg_loss)
    
    # 评估
    head.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for img_path, gt_cls in tqdm(test_items, desc="Evaluating fixed template"):
            image = load_image(img_path)
            inputs = processor(images=image, return_tensors="pt").to(DEVICE)
            image_outputs = model.vision_model(
                pixel_values=inputs["pixel_values"],
                return_dict=True
            )
            img_feat = image_outputs.last_hidden_state[:, 0, :]
            img_feat = model.visual_projection(img_feat)
            img_feat = l2norm(img_feat)
            
            logits = head(img_feat)
            pred_idx = logits.argmax(dim=-1).item()
            pred_cls = class_ids[pred_idx]
            
            if pred_cls == gt_cls:
                correct += 1
            total += 1
    
    return correct / total if total > 0 else 0.0

# ==================== 单风格连续Prompt ====================
def train_single_style_prompt(model, processor, train_items, test_items, class_ids, class_names_cn, config):
    model = model.to(DEVICE)
    model.eval()
    
    embed_dim = model.config.projection_dim
    
    single_prompt = ContinuousPrompt(embed_dim, num_prompts=config["num_prompts"]).to(DEVICE)
    
    seed_texts = ["食物"] * config["num_prompts"]
    seed_embeds = []
    for t in seed_texts:
        emb = get_text_embedding(model, processor, t)
        seed_embeds.append(emb)
    seed_embeds = torch.cat(seed_embeds, dim=0)
    with torch.no_grad():
        single_prompt.prompts.data = seed_embeds
    
    class_embeds = []
    for cn_name in class_names_cn:
        emb = get_text_embedding(model, processor, cn_name)
        class_embeds.append(emb)
    class_embeds = torch.cat(class_embeds, dim=0).to(DEVICE)
    
    class_to_idx = {cid: i for i, cid in enumerate(class_ids)}
    train_dataset = PromptDataset(train_items, class_to_idx, augment=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        collate_fn=lambda batch: batch
    )
    
    optimizer = torch.optim.AdamW(single_prompt.parameters(), lr=config["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=5
    )
    criterion = nn.CrossEntropyLoss()
    
    print(f"Training single-style prompt with {len(train_items)} samples...")
    for epoch in range(config["epochs"]):
        single_prompt.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['epochs']}")
        for batch in pbar:
            images = [item[0] for item in batch]
            labels = torch.tensor(
                [item[1] for item in batch],
                device=DEVICE,
                dtype=torch.long
            )
            
            inputs = processor(images=images, return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                image_outputs = model.vision_model(
                    pixel_values=inputs["pixel_values"],
                    return_dict=True
                )
                img_feat = image_outputs.last_hidden_state[:, 0, :]
                img_feat = model.visual_projection(img_feat)
                img_feat = l2norm(img_feat)
            
            text_feats = single_prompt(class_embeds)
            text_feats = l2norm(text_feats)
            
            logits = img_feat @ text_feats.T
            loss = criterion(logits, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item())
        
        avg_loss = total_loss / len(train_loader)
        scheduler.step(avg_loss)
    
    return evaluate_with_prompt(model, processor, single_prompt, test_items, class_ids, class_names_cn, is_multi_style=False)

# ==================== 三风格+路由 ====================
def train_multi_style_prompt(model, processor, train_items, test_items, class_ids, class_names_cn, config):
    model = model.to(DEVICE)
    model.eval()
    
    embed_dim = model.config.projection_dim
    
    multi_prompt = MultiStylePrompt(
        embed_dim=embed_dim,
        num_prompts=config["num_prompts"],
        routing_hidden_dim=config["routing_hidden_dim"]
    ).to(DEVICE)
    
    seed_texts = ["食材", "烹饪", "摆盘", "色泽"]
    seed_embeds = []
    for t in seed_texts[:config["num_prompts"]]:
        emb = get_text_embedding(model, processor, t)
        seed_embeds.append(emb)
    seed_embeds = torch.cat(seed_embeds, dim=0)
    
    with torch.no_grad():
        multi_prompt.prompt_style_a.data = seed_embeds.clone()
        multi_prompt.prompt_style_b.data = seed_embeds.clone() + torch.randn_like(seed_embeds) * 0.01
        multi_prompt.prompt_style_c.data = seed_embeds.clone() + torch.randn_like(seed_embeds) * 0.01
    
    class_embeds = []
    for cn_name in class_names_cn:
        emb = get_text_embedding(model, processor, cn_name)
        class_embeds.append(emb)
    class_embeds = torch.cat(class_embeds, dim=0).to(DEVICE)
    
    class_to_idx = {cid: i for i, cid in enumerate(class_ids)}
    train_dataset = PromptDataset(train_items, class_to_idx, augment=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        collate_fn=lambda batch: batch
    )
    
    optimizer = torch.optim.AdamW(multi_prompt.parameters(), lr=config["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    criterion = nn.CrossEntropyLoss()
    
    print(f"Training multi-style + router with {len(train_items)} samples...")
    for epoch in range(config["epochs"]):
        multi_prompt.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['epochs']}")
        for batch in pbar:
            images = [item[0] for item in batch]
            labels = torch.tensor(
                [item[1] for item in batch],
                device=DEVICE,
                dtype=torch.long
            )
            
            inputs = processor(images=images, return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                image_outputs = model.vision_model(
                    pixel_values=inputs["pixel_values"],
                    return_dict=True
                )
                img_feat = image_outputs.last_hidden_state[:, 0, :]
                img_feat = model.visual_projection(img_feat)
                img_feat = l2norm(img_feat)
            
            text_feats = multi_prompt(class_embeds, img_feat)
            text_feats = l2norm(text_feats)
            
            logits = torch.bmm(img_feat.unsqueeze(1), text_feats.transpose(1, 2)).squeeze(1)
            loss = criterion(logits, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item())
        
        avg_loss = total_loss / len(train_loader)
        scheduler.step(avg_loss)
    
    return evaluate_with_prompt(model, processor, multi_prompt, test_items, class_ids, class_names_cn, is_multi_style=True)

# ==================== 主函数 ====================
def main():
    print("=" * 60)
    print(f"100类数据集 连续Prompt实验 (K={CONFIG['shots']})")
    print("=" * 60)
    
    train_all = get_image_paths(CONFIG["train_root"], class_ids)
    test_all = get_image_paths(CONFIG["test_root"], class_ids)
    
    print(f"Total train: {len(train_all)}, Total test: {len(test_all)}")
    
    train_items = sample_k_shot(train_all, class_ids, CONFIG["shots"], seed=CONFIG["seed"])
    print(f"K={CONFIG['shots']} training samples: {len(train_items)}")
    
    print(f"Loading model: {CONFIG['model_id']}")
    model = ChineseCLIPModel.from_pretrained(CONFIG["model_id"])
    processor = ChineseCLIPProcessor.from_pretrained(CONFIG["model_id"])
    
    results = {}
    
    # 实验1: 固定模板 + 分类头
    print("\n" + "=" * 40)
    print("Experiment 1: Fixed Template + Head")
    print("=" * 40)
    acc1 = train_fixed_template_head(
        model, processor, train_items, test_all,
        class_ids, class_names_cn, CONFIG
    )
    results["fixed_template_head"] = acc1
    print(f"Fixed Template + Head Acc: {acc1:.4f}")
    
    # 实验2: 单风格连续Prompt
    print("\n" + "=" * 40)
    print("Experiment 2: Single-Style Continuous Prompt")
    print("=" * 40)
    acc2 = train_single_style_prompt(
        model, processor, train_items, test_all,
        class_ids, class_names_cn, CONFIG
    )
    results["single_style_prompt"] = acc2
    print(f"Single-Style Prompt Acc: {acc2:.4f}")
    
    # 实验3: 三风格 + 路由
    print("\n" + "=" * 40)
    print("Experiment 3: Multi-Style Prompt + Router")
    print("=" * 40)
    acc3 = train_multi_style_prompt(
        model, processor, train_items, test_all,
        class_ids, class_names_cn, CONFIG
    )
    results["multi_style_router"] = acc3
    print(f"Multi-Style + Router Acc: {acc3:.4f}")
    
    # ===== 结果汇总 =====
    print("\n" + "=" * 60)
    print(f"RESULTS SUMMARY (100类, K={CONFIG['shots']})")
    print("=" * 60)
    print(f"Fixed Template + Head:   {results['fixed_template_head']:.4f}")
    print(f"Single-Style Prompt:     {results['single_style_prompt']:.4f}")
    print(f"Multi-Style + Router:    {results['multi_style_router']:.4f}")
    
    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    with open(os.path.join(CONFIG["output_dir"], f"results_k{CONFIG['shots']}.json"), "w", encoding="utf-8") as f:
        json.dump({
            "config": CONFIG,
            "results": results,
            "class_ids": class_ids,
            "class_names": class_names_cn
        }, f, ensure_ascii=False, indent=2)
    
    print(f"\nResults saved to {CONFIG['output_dir']}/results_k{CONFIG['shots']}.json")

if __name__ == "__main__":
    main()