import os
import json
from pathlib import Path

import torch
import pandas as pd
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import clip
from transformers import CLIPProcessor, CLIPModel

try:
    from transformers import ChineseCLIPProcessor, ChineseCLIPModel
except ImportError:
    ChineseCLIPProcessor = None
    ChineseCLIPModel = None

CLASS_FILE = "class_names.txt"
TEST_ROOT = "test"
OUTPUT_DIR = "eval_out"
BATCH_SIZE = 32
TOPK = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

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
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)

def load_chinese_clip(model_id):
    if ChineseCLIPModel is not None and ChineseCLIPProcessor is not None:
        model = ChineseCLIPModel.from_pretrained(model_id)
        processor = ChineseCLIPProcessor.from_pretrained(model_id)
        return model, processor

    raise RuntimeError(
        "当前 transformers 版本不包含 ChineseCLIPModel / ChineseCLIPProcessor。"
        "请升级 transformers 后再运行。"
    )

@torch.no_grad()
def eval_openai_clip(classes, items):
    model, preprocess = clip.load("ViT-B/32", device=DEVICE)
    model.eval()

    class_prompts = [build_prompts(c) for c in classes]
    text_features = []
    for prompts in class_prompts:
        tokens = clip.tokenize(prompts).to(DEVICE)
        feat = model.encode_text(tokens)
        feat = l2norm(feat)
        feat = feat.mean(dim=0, keepdim=True)
        feat = l2norm(feat)
        text_features.append(feat)
    text_features = torch.cat(text_features, dim=0)

    rows = []
    for img_path, gt_cls in tqdm(items, desc="OpenAI CLIP"):
        img = preprocess(load_image(img_path)).unsqueeze(0).to(DEVICE)
        img_feat = model.encode_image(img)
        img_feat = l2norm(img_feat)
        logits = (img_feat @ text_features.T).squeeze(0)
        probs = logits.softmax(dim=-1)
        topk = torch.topk(probs, k=min(TOPK, len(classes)))
        pred = classes[topk.indices[0].item()]
        topk_classes = [classes[i] for i in topk.indices.tolist()]

        rows.append({
            "model": "openai_clip",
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
def eval_chinese_clip(classes, items):
    model_id = "OFA-Sys/chinese-clip-vit-base-patch16"
    model, processor = load_chinese_clip(model_id)
    model = model.to(DEVICE)
    model.eval()

    class_prompts = [build_prompts(c) for c in classes]
    text_features = []
    for prompts in class_prompts:
        inputs = processor(text=prompts, return_tensors="pt", padding=True, truncation=True).to(DEVICE)

        text_outputs = model.text_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            return_dict=True,
        )
        text_feat = text_outputs.last_hidden_state[:, 0, :]
        text_feat = model.text_projection(text_feat)
        text_feat = l2norm(text_feat)
        text_feat = text_feat.mean(dim=0, keepdim=True)
        text_feat = l2norm(text_feat)
        text_features.append(text_feat)

    text_features = torch.cat(text_features, dim=0)

    rows = []
    for img_path, gt_cls in tqdm(items, desc="Chinese-CLIP"):
        image = load_image(img_path)
        inputs = processor(images=image, return_tensors="pt").to(DEVICE)

        image_outputs = model.vision_model(
            pixel_values=inputs["pixel_values"],
            return_dict=True,
        )
        img_feat = image_outputs.last_hidden_state[:, 0, :]
        img_feat = model.visual_projection(img_feat)
        img_feat = l2norm(img_feat)

        logits = (img_feat @ text_features.T).squeeze(0)
        probs = logits.softmax(dim=-1)
        topk = torch.topk(probs, k=min(TOPK, len(classes)))
        pred = classes[topk.indices[0].item()]
        topk_classes = [classes[i] for i in topk.indices.tolist()]

        rows.append({
            "model": "chinese_clip",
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
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_true_i = [class_to_idx[x] for x in y_true]
    y_pred_i = [class_to_idx.get(x, -1) for x in y_pred]

    top5_acc = float(df["top5_correct"].mean()) if "top5_correct" in df.columns else None

    return {
        "top1": float(accuracy_score(y_true, y_pred)),
        "top5": top5_acc,
        "report": classification_report(y_true, y_pred, labels=classes, zero_division=0, output_dict=True),
        "cm": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
    }

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    classes = load_classes(CLASS_FILE)
    items = get_image_paths(TEST_ROOT, classes)
    print(f"classes={len(classes)} images={len(items)} device={DEVICE}")

    if len(items) == 0:
        raise RuntimeError(f"No images found under {TEST_ROOT}")

    rows1 = eval_openai_clip(classes, items)
    rows2 = eval_chinese_clip(classes, items)
    all_rows = rows1 + rows2

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(OUTPUT_DIR, "predictions.csv"), index=False, encoding="utf-8-sig")

    summary = {}
    for model_name in ["openai_clip", "chinese_clip"]:
        sub = df[df["model"] == model_name]
        summary[model_name] = summarize(sub, classes)
        print(
            f"{model_name}: top1={summary[model_name]['top1']:.4f}, "
            f"top5={summary[model_name]['top5']:.4f}"
        )

    with open(os.path.join(OUTPUT_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("saved: eval_out/predictions.csv")
    print("saved: eval_out/metrics.json")

if __name__ == "__main__":
    main()