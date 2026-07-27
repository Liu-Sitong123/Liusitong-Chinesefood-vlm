# comparison_ensemble.py
# 模型融合版本：Chinese-CLIP + OpenAI CLIP 加权融合

import os
import json
from pathlib import Path
from collections import defaultdict

import torch
import pandas as pd
from PIL import Image, ImageOps
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np

import clip
from transformers import CLIPProcessor, CLIPModel

try:
    from transformers import ChineseCLIPProcessor, ChineseCLIPModel
except ImportError:
    ChineseCLIPProcessor = None
    ChineseCLIPModel = None

# ==================== 配置 ====================
CLASS_FILE = "category.txt"
CLASS_CN_FILE = "category_cn.txt"
TEST_ROOT = "test"
OUTPUT_DIR = "eval_out_ensemble"
BATCH_SIZE = 32
TOPK = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# 融合权重（搜索范围：0.1 ~ 0.9，步长0.05）
# 这里先用一个初始值，后面会用验证集搜索最优
ENSEMBLE_WEIGHT_CHINESE = 0.65
ENSEMBLE_WEIGHT_OPENAI = 0.35

# ==================== 加载类别映射 ====================
def load_class_mapping(cn_path):
    df = pd.read_csv(cn_path, sep='\t')
    return dict(zip(df['id'], df['name_zh']))

def load_classes_with_ids(path):
    df = pd.read_csv(path, sep='\t')
    return list(zip(df['id'].tolist(), df['name'].tolist()))

def get_chinese_names(class_ids, id_to_cn):
    return [id_to_cn.get(idx, str(idx)) for idx in class_ids]

# ==================== Prompt模板（优化版，沿用之前的） ====================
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

def l2norm(x):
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

# ==================== 各模型的推理函数 ====================
@torch.no_grad()
def get_chinese_clip_logits(model, processor, items, class_ids, cn_names, class_id_name_pairs):
    """返回 Chinese-CLIP 的 logits"""
    model.eval()
    
    # 构建prompts
    all_prompts_by_class = []
    for idx, (cls_id, cls_name) in enumerate(class_id_name_pairs):
        cn_name = cn_names[idx]
        prompts = build_optimized_prompts(cls_id, cls_name, cn_name)
        all_prompts_by_class.append(prompts)
    
    # 计算文本特征
    text_features = []
    for prompts in tqdm(all_prompts_by_class, desc="Chinese-CLIP text"):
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
    text_features = torch.cat(text_features, dim=0)
    
    # 计算图像特征和logits
    all_logits = []
    all_gt = []
    all_paths = []
    
    for img_path, gt_id in tqdm(items, desc="Chinese-CLIP inference"):
        image = load_image(img_path)
        views = get_multi_view_images(image, num_views=3)
        
        view_logits = []
        for view in views:
            inputs = processor(images=view, return_tensors="pt").to(DEVICE)
            image_outputs = model.vision_model(
                pixel_values=inputs["pixel_values"],
                return_dict=True
            )
            img_feat = image_outputs.last_hidden_state[:, 0, :]
            img_feat = model.visual_projection(img_feat)
            img_feat = l2norm(img_feat)
            logits = (img_feat @ text_features.T).squeeze(0)
            view_logits.append(logits)
        
        avg_logits = torch.stack(view_logits, dim=0).mean(dim=0)
        all_logits.append(avg_logits.cpu().numpy())
        all_gt.append(gt_id)
        all_paths.append(img_path)
    
    return np.array(all_logits), all_gt, all_paths

@torch.no_grad()
def get_openai_clip_logits(items, class_ids, cn_names, class_id_name_pairs):
    """返回 OpenAI CLIP 的 logits"""
    model, preprocess = clip.load("ViT-B/32", device=DEVICE)
    model.eval()
    
    # 构建prompts（用英文名）
    all_prompts_by_class = []
    for idx, (cls_id, cls_name) in enumerate(class_id_name_pairs):
        prompts = build_optimized_prompts(cls_id, cls_name, cls_name)  # 用英文名
        all_prompts_by_class.append(prompts)
    
    # 计算文本特征
    text_features = []
    for prompts in tqdm(all_prompts_by_class, desc="OpenAI CLIP text"):
        class_feats = []
        for prompt in prompts:
            tokens = clip.tokenize([prompt]).to(DEVICE)
            text_feat = model.encode_text(tokens)
            text_feat = l2norm(text_feat)
            class_feats.append(text_feat)
        class_feat = torch.cat(class_feats, dim=0).mean(dim=0, keepdim=True)
        class_feat = l2norm(class_feat)
        text_features.append(class_feat)
    text_features = torch.cat(text_features, dim=0)
    
    # 计算图像特征和logits
    all_logits = []
    all_gt = []
    all_paths = []
    
    for img_path, gt_id in tqdm(items, desc="OpenAI CLIP inference"):
        image = load_image(img_path)
        views = get_multi_view_images(image, num_views=3)
        
        view_logits = []
        for view in views:
            img = preprocess(view).unsqueeze(0).to(DEVICE)
            img_feat = model.encode_image(img)
            img_feat = l2norm(img_feat)
            logits = (img_feat @ text_features.T).squeeze(0)
            view_logits.append(logits)
        
        avg_logits = torch.stack(view_logits, dim=0).mean(dim=0)
        all_logits.append(avg_logits.cpu().numpy())
        all_gt.append(gt_id)
        all_paths.append(img_path)
    
    return np.array(all_logits), all_gt, all_paths

# ==================== 验证集搜索最优权重 ====================
def search_optimal_weight(val_items, class_ids, cn_names, class_id_name_pairs):
    """用验证集搜索最优融合权重"""
    print("\n" + "=" * 50)
    print("Searching for optimal ensemble weight on validation set...")
    print("=" * 50)
    
    # 先用小模型跑一遍
    print("Loading Chinese-CLIP...")
    chinese_model, chinese_processor = load_chinese_clip("OFA-Sys/chinese-clip-vit-base-patch16")
    chinese_model = chinese_model.to(DEVICE)
    
    print("Loading OpenAI CLIP...")
    openai_model, openai_preprocess = clip.load("ViT-B/32", device=DEVICE)
    
    # 获取验证集的logits
    print("Running Chinese-CLIP on val set...")
    chinese_logits, chinese_gt, _ = get_chinese_clip_logits(
        chinese_model, chinese_processor, val_items, class_ids, cn_names, class_id_name_pairs
    )
    
    print("Running OpenAI CLIP on val set...")
    openai_logits, openai_gt, _ = get_openai_clip_logits(
        val_items, class_ids, cn_names, class_id_name_pairs
    )
    
    # 确保两个模型的GT顺序一致
    assert chinese_gt == openai_gt, "GT order mismatch!"
    
    # 搜索最优权重
    best_weight = 0.5
    best_acc = 0.0
    results = []
    
    for w in np.arange(0.05, 0.96, 0.05):
        ensemble_logits = w * chinese_logits + (1 - w) * openai_logits
        preds = np.argmax(ensemble_logits, axis=1)
        pred_ids = [class_ids[p] for p in preds]
        acc = accuracy_score(chinese_gt, pred_ids)
        results.append((w, acc))
        print(f"  w={w:.2f}: acc={acc:.4f}")
        
        if acc > best_acc:
            best_acc = acc
            best_weight = w
    
    print(f"\nBest weight: w={best_weight:.2f}, acc={best_acc:.4f}")
    
    # 清理内存
    del chinese_model, openai_model
    torch.cuda.empty_cache()
    
    return best_weight, best_acc

# ==================== 主函数 ====================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    class_id_name_pairs = load_classes_with_ids(CLASS_FILE)
    class_ids = [pair[0] for pair in class_id_name_pairs]
    id_to_cn = load_class_mapping(CLASS_CN_FILE)
    cn_names = get_chinese_names(class_ids, id_to_cn)
    
    all_items = get_image_paths(TEST_ROOT, class_ids)
    print(f"classes={len(class_ids)} images={len(all_items)} device={DEVICE}")
    
    if len(all_items) == 0:
        raise RuntimeError(f"No images found under {TEST_ROOT}")
    
    # ===== 划分验证集用于权重搜索 =====
    # 从测试集中随机抽20%作为验证集
    np.random.seed(42)
    indices = np.random.permutation(len(all_items))
    val_size = int(len(all_items) * 0.2)
    val_indices = indices[:val_size]
    test_indices = indices[val_size:]
    
    val_items = [all_items[i] for i in val_indices]
    test_items = [all_items[i] for i in test_indices]
    
    print(f"Val set: {len(val_items)}, Test set: {len(test_items)}")
    
    # ===== 搜索最优权重 =====
    best_weight, val_acc = search_optimal_weight(
        val_items, class_ids, cn_names, class_id_name_pairs
    )
    
    # ===== 在测试集上评估 =====
    print("\n" + "=" * 50)
    print(f"Evaluating ensemble with weight w={best_weight:.2f} on test set...")
    print("=" * 50)
    
    # 加载大模型
    print("Loading Chinese-CLIP Large...")
    try:
        chinese_model, chinese_processor = load_chinese_clip("OFA-Sys/chinese-clip-vit-large-patch14")
        chinese_model = chinese_model.to(DEVICE)
        print("Loaded Chinese-CLIP Large")
    except:
        print("Failed to load Large, falling back to Base...")
        chinese_model, chinese_processor = load_chinese_clip("OFA-Sys/chinese-clip-vit-base-patch16")
        chinese_model = chinese_model.to(DEVICE)
    
    print("Loading OpenAI CLIP...")
    openai_model, openai_preprocess = clip.load("ViT-B/32", device=DEVICE)
    
    # 获取测试集logits
    print("\nRunning Chinese-CLIP on test set...")
    chinese_logits, chinese_gt, chinese_paths = get_chinese_clip_logits(
        chinese_model, chinese_processor, test_items, class_ids, cn_names, class_id_name_pairs
    )
    
    print("Running OpenAI CLIP on test set...")
    openai_logits, openai_gt, openai_paths = get_openai_clip_logits(
        test_items, class_ids, cn_names, class_id_name_pairs
    )
    
    assert chinese_gt == openai_gt, "GT order mismatch!"
    
    # ===== 融合 =====
    ensemble_logits = best_weight * chinese_logits + (1 - best_weight) * openai_logits
    preds = np.argmax(ensemble_logits, axis=1)
    pred_ids = [class_ids[p] for p in preds]
    
    # 计算准确率
    top1_acc = accuracy_score(chinese_gt, pred_ids)
    
    # 计算Top-5
    top5_correct = 0
    for i, gt in enumerate(chinese_gt):
        top5_indices = np.argsort(ensemble_logits[i])[-5:]
        top5_ids = [class_ids[idx] for idx in top5_indices]
        if gt in top5_ids:
            top5_correct += 1
    top5_acc = top5_correct / len(chinese_gt)
    
    print(f"\n=== Ensemble Results (w={best_weight:.2f}) ===")
    print(f"Top-1: {top1_acc:.4f} ({top1_acc*100:.2f}%)")
    print(f"Top-5: {top5_acc:.4f} ({top5_acc*100:.2f}%)")
    
    # ===== 保存结果 =====
    rows = []
    for i, (path, gt, pred) in enumerate(zip(chinese_paths, chinese_gt, pred_ids)):
        top5_indices = np.argsort(ensemble_logits[i])[-5:][::-1]
        top5_ids = [class_ids[idx] for idx in top5_indices]
        rows.append({
            "image": path,
            "gt": gt,
            "pred": pred,
            "top5": "|".join(map(str, top5_ids)),
            "correct": int(pred == gt),
            "top5_correct": int(gt in top5_ids),
        })
    
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, "predictions_ensemble.csv"), index=False, encoding="utf-8-sig")
    
    # 带中文名版本
    df_with_cn = df.copy()
    df_with_cn['gt_cn'] = df_with_cn['gt'].map(id_to_cn)
    df_with_cn['pred_cn'] = df_with_cn['pred'].map(id_to_cn)
    df_with_cn.to_csv(os.path.join(OUTPUT_DIR, "predictions_ensemble_with_cn.csv"), index=False, encoding="utf-8-sig")
    
    # 保存指标
    with open(os.path.join(OUTPUT_DIR, "metrics_ensemble.json"), "w", encoding="utf-8") as f:
        json.dump({
            "ensemble_weight": best_weight,
            "val_accuracy": val_acc,
            "test_top1": top1_acc,
            "test_top5": top5_acc,
            "config": {
                "chinese_model": "large-patch14",
                "openai_model": "ViT-B/32",
                "multi_view": 3,
                "prompt_templates": "category_specific_enhanced"
            }
        }, f, ensure_ascii=False, indent=2)
    
    print(f"\nResults saved to {OUTPUT_DIR}/")
    print(f"  predictions_ensemble.csv")
    print(f"  predictions_ensemble_with_cn.csv")
    print(f"  metrics_ensemble.json")

if __name__ == "__main__":
    main()