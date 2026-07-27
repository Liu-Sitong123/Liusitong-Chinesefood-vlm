# continuous_prompt_experiment.py (修复版)
# 修复：evaluate_with_prompt 适配单风格和多风格两种模块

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
    "class_file": "class_names.txt",
    "pinyin_to_cn": {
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
    },
    "train_root": "train",
    "test_root": "test",
    "output_dir": "exp_continuous_prompt",
    "model_id": "OFA-Sys/chinese-clip-vit-base-patch16",
    "shots": 4,
    "num_prompts": 4,
    "routing_hidden_dim": 64,
    "epochs": 30,
    "lr": 1e-3,
    "batch_size": 16,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "seed": 42,
}

DEVICE = CONFIG["device"]
print(f"Using device: {DEVICE}")

# ===================== 加载类别 =====================
def load_classes(path):
    with open(path, "r", encoding="utf-8") as f:
        return [x.strip() for x in f if x.strip()]

CLASSES = load_classes(CONFIG["class_file"])
PINYIN_TO_CN = CONFIG["pinyin_to_cn"]
CLASS_NAMES_CN = [PINYIN_TO_CN.get(c, c) for c in CLASSES]
NUM_CLASSES = len(CLASSES)

# ===================== 数据加载 =====================
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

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

def sample_k_shot(items, classes, k, seed=42):
    rng = random.Random(seed)
    by_class = {c: [] for c in classes}
    for item in items:
        by_class[item[1]].append(item)
    
    sampled = []
    for cls in classes:
        pool = by_class.get(cls, [])
        if len(pool) < k:
            print(f"Warning: {cls} only has {len(pool)} images, using all")
            sampled.extend(pool)
        else:
            sampled.extend(rng.sample(pool, k))
    return sampled

# ===================== 数据集 =====================
class PromptDataset(Dataset):
    def __init__(self, items, processor, augment=False):
        self.items = items
        self.processor = processor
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
        img_path, cls_name = self.items[idx]
        image = load_image(img_path)
        if self.augment:
            image = self._augment(image)
        return image, cls_name

# ===================== 连续Prompt模块 =====================
class ContinuousPrompt(nn.Module):
    """单风格连续Prompt"""
    def __init__(self, embed_dim, num_prompts=4):
        super().__init__()
        self.prompts = nn.Parameter(torch.randn(num_prompts, embed_dim) * 0.02)
        self.num_prompts = num_prompts
    
    def forward(self, class_embedding, image_feature=None):
        """
        class_embedding: [num_classes, embed_dim] 或 [1, embed_dim]
        image_feature: 忽略（保持接口一致）
        返回: [num_classes, embed_dim]
        """
        # 确保 class_embedding 是 [num_classes, embed_dim]
        if class_embedding.dim() == 1:
            class_embedding = class_embedding.unsqueeze(0)
        elif class_embedding.dim() == 3:
            class_embedding = class_embedding.squeeze(0)
        
        all_features = []
        for i in range(class_embedding.shape[0]):
            cls_emb = class_embedding[i:i+1]  # [1, embed_dim]
            combined = torch.cat([self.prompts, cls_emb], dim=0)  # [num_prompts+1, embed_dim]
            feat = combined.mean(dim=0, keepdim=True)  # [1, embed_dim]
            all_features.append(feat)
        return torch.cat(all_features, dim=0)  # [num_classes, embed_dim]

class MultiStylePrompt(nn.Module):
    """三风格连续Prompt + 路由网络"""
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
        """
        class_embeddings: [num_classes, embed_dim]
        image_feature: [batch, embed_dim] 或 [1, embed_dim]
        返回: [num_classes, embed_dim] 或 [batch, num_classes, embed_dim]
        """
        if class_embeddings.dim() == 1:
            class_embeddings = class_embeddings.unsqueeze(0)
        elif class_embeddings.dim() == 3:
            class_embeddings = class_embeddings.squeeze(0)
        
        if image_feature is not None and image_feature.dim() == 2:
            # 多张图同时处理
            batch_size = image_feature.shape[0]
            all_results = []
            for b in range(batch_size):
                img_feat = image_feature[b:b+1]
                weights = self.router(img_feat)  # [1, 3]
                
                class_features = []
                for i in range(class_embeddings.shape[0]):
                    cls_emb = class_embeddings[i:i+1]
                    feat_a = self.get_style_features(cls_emb, 0)
                    feat_b = self.get_style_features(cls_emb, 1)
                    feat_c = self.get_style_features(cls_emb, 2)
                    weighted = weights[0, 0] * feat_a + weights[0, 1] * feat_b + weights[0, 2] * feat_c
                    class_features.append(weighted)
                all_results.append(torch.cat(class_features, dim=0))
            return torch.stack(all_results, dim=0)  # [batch, num_classes, embed_dim]
        else:
            # 无路由或单张图：三风格平均
            class_features = []
            for i in range(class_embeddings.shape[0]):
                cls_emb = class_embeddings[i:i+1]
                feat_a = self.get_style_features(cls_emb, 0)
                feat_b = self.get_style_features(cls_emb, 1)
                feat_c = self.get_style_features(cls_emb, 2)
                avg = (feat_a + feat_b + feat_c) / 3
                class_features.append(avg)
            return torch.cat(class_features, dim=0)  # [num_classes, embed_dim]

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

# ===================== 评估函数 =====================
def evaluate_with_prompt(model, processor, prompt_module, test_items, classes, class_names_cn, is_multi_style=False):
    """通用评估函数，自动适配单风格和多风格"""
    model.eval()
    prompt_module.eval()
    
    embed_dim = model.config.projection_dim
    
    class_embeds = []
    for cn_name in class_names_cn:
        emb = get_text_embedding(model, processor, cn_name)
        class_embeds.append(emb)
    class_embeds = torch.cat(class_embeds, dim=0).to(DEVICE)  # [num_classes, embed_dim]
    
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
            img_feat = l2norm(img_feat)  # [1, embed_dim]
            
            # 根据模块类型调用
            if is_multi_style:
                text_feat = prompt_module(class_embeds, img_feat)  # [1, num_classes, embed_dim]
                text_feat = text_feat.squeeze(0)  # [num_classes, embed_dim]
            else:
                text_feat = prompt_module(class_embeds, img_feat)  # [num_classes, embed_dim]
            
            text_feat = l2norm(text_feat)
            
            logits = img_feat @ text_feat.T
            pred_idx = logits.argmax(dim=-1).item()
            pred_cls = classes[pred_idx]
            
            if pred_cls == gt_cls:
                correct += 1
            total += 1
    
    return correct / total if total > 0 else 0.0

# ===================== 固定模板Baseline =====================
def train_fixed_template_head(model, processor, train_items, test_items, classes, class_names_cn, config):
    model = model.to(DEVICE)
    model.eval()
    
    embed_dim = model.config.projection_dim
    
    templates = ["一份{}", "一道{}", "{}，料理"]
    class_embeds = []
    for cn_name in class_names_cn:
        feats = []
        for tpl in templates:
            text = tpl.format(cn_name)
            emb = get_text_embedding(model, processor, text)
            feats.append(emb)
        class_embeds.append(torch.cat(feats, dim=0).mean(dim=0, keepdim=True))
    class_embeds = torch.cat(class_embeds, dim=0).to(DEVICE)
    
    head = nn.Linear(embed_dim, len(classes)).to(DEVICE)
    head.train()
    
    class_to_idx = {c: i for i, c in enumerate(classes)}
    train_dataset = PromptDataset(train_items, processor, augment=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        collate_fn=lambda batch: batch
    )
    
    optimizer = torch.optim.AdamW(head.parameters(), lr=config["lr"])
    criterion = nn.CrossEntropyLoss()
    
    print(f"Training fixed template head with {len(train_items)} samples...")
    for epoch in range(config["epochs"]):
        head.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['epochs']}")
        for batch in pbar:
            images = [item[0] for item in batch]
            labels = torch.tensor(
                [class_to_idx[item[1]] for item in batch],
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
            
            pbar.set_postfix(loss=loss.item())
    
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
            pred_cls = classes[pred_idx]
            if pred_cls == gt_cls:
                correct += 1
            total += 1
    
    return correct / total if total > 0 else 0.0

# ===================== 单风格连续Prompt =====================
def train_single_style_prompt(model, processor, train_items, test_items, classes, class_names_cn, config):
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
    
    class_to_idx = {c: i for i, c in enumerate(classes)}
    train_dataset = PromptDataset(train_items, processor, augment=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        collate_fn=lambda batch: batch
    )
    
    optimizer = torch.optim.AdamW(single_prompt.parameters(), lr=config["lr"])
    criterion = nn.CrossEntropyLoss()
    
    print(f"Training single-style prompt with {len(train_items)} samples...")
    for epoch in range(config["epochs"]):
        single_prompt.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['epochs']}")
        for batch in pbar:
            images = [item[0] for item in batch]
            labels = torch.tensor(
                [class_to_idx[item[1]] for item in batch],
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
                img_feat = l2norm(img_feat)  # [batch, embed_dim]
            
            # 单风格：对 batch 中所有图，用同一个 prompt 生成文本特征
            text_feats = single_prompt(class_embeds)  # [num_classes, embed_dim]
            text_feats = l2norm(text_feats)
            
            logits = img_feat @ text_feats.T
            loss = criterion(logits, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            pbar.set_postfix(loss=loss.item())
    
    return evaluate_with_prompt(model, processor, single_prompt, test_items, classes, class_names_cn, is_multi_style=False)

# ===================== 三风格 + 路由 =====================
def train_multi_style_prompt(model, processor, train_items, test_items, classes, class_names_cn, config):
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
    
    class_to_idx = {c: i for i, c in enumerate(classes)}
    train_dataset = PromptDataset(train_items, processor, augment=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        collate_fn=lambda batch: batch
    )
    
    optimizer = torch.optim.AdamW(multi_prompt.parameters(), lr=config["lr"])
    criterion = nn.CrossEntropyLoss()
    
    print(f"Training multi-style + router with {len(train_items)} samples...")
    for epoch in range(config["epochs"]):
        multi_prompt.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['epochs']}")
        for batch in pbar:
            images = [item[0] for item in batch]
            labels = torch.tensor(
                [class_to_idx[item[1]] for item in batch],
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
                img_feat = l2norm(img_feat)  # [batch, embed_dim]
            
            # 多风格：对 batch 中所有图，分别生成文本特征
            text_feats = multi_prompt(class_embeds, img_feat)  # [batch, num_classes, embed_dim]
            text_feats = l2norm(text_feats)
            
            # 计算 logits
            logits = torch.bmm(img_feat.unsqueeze(1), text_feats.transpose(1, 2)).squeeze(1)
            loss = criterion(logits, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            pbar.set_postfix(loss=loss.item())
    
    return evaluate_with_prompt(model, processor, multi_prompt, test_items, classes, class_names_cn, is_multi_style=True)

# ===================== 主函数 =====================
def main():
    print("=" * 60)
    print("Continuous Prompt + Routing Experiment (K=4)")
    print("=" * 60)
    
    train_all = get_image_paths(CONFIG["train_root"], CLASSES)
    test_all = get_image_paths(CONFIG["test_root"], CLASSES)
    
    print(f"Total train: {len(train_all)}, Total test: {len(test_all)}")
    
    train_items = sample_k_shot(train_all, CLASSES, CONFIG["shots"], seed=CONFIG["seed"])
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
        CLASSES, CLASS_NAMES_CN, CONFIG
    )
    results["fixed_template_head"] = acc1
    print(f"Fixed Template + Head Acc: {acc1:.4f}")
    
    # 实验2: 单风格连续Prompt
    print("\n" + "=" * 40)
    print("Experiment 2: Single-Style Continuous Prompt")
    print("=" * 40)
    acc2 = train_single_style_prompt(
        model, processor, train_items, test_all,
        CLASSES, CLASS_NAMES_CN, CONFIG
    )
    results["single_style_prompt"] = acc2
    print(f"Single-Style Prompt Acc: {acc2:.4f}")
    
    # 实验3: 三风格 + 路由
    print("\n" + "=" * 40)
    print("Experiment 3: Multi-Style Prompt + Router")
    print("=" * 40)
    acc3 = train_multi_style_prompt(
        model, processor, train_items, test_all,
        CLASSES, CLASS_NAMES_CN, CONFIG
    )
    results["multi_style_router"] = acc3
    print(f"Multi-Style + Router Acc: {acc3:.4f}")
    
    # ===== 结果汇总 =====
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY (K=4)")
    print("=" * 60)
    print(f"Fixed Template + Head:   {results['fixed_template_head']:.4f}")
    print(f"Single-Style Prompt:     {results['single_style_prompt']:.4f}")
    print(f"Multi-Style + Router:    {results['multi_style_router']:.4f}")
    
    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    with open(os.path.join(CONFIG["output_dir"], "results_k4.json"), "w", encoding="utf-8") as f:
        json.dump({
            "config": CONFIG,
            "results": results,
            "classes": CLASSES,
            "class_names_cn": CLASS_NAMES_CN
        }, f, ensure_ascii=False, indent=2)
    
    print(f"\nResults saved to {CONFIG['output_dir']}/results_k4.json")

if __name__ == "__main__":
    main()