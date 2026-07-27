import os
import json
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import top_k_accuracy_score, confusion_matrix, classification_report
import clip

# =========================
# 1) 配置
# =========================
CLASS_FILE = "class_names.txt"
TEST_ROOT = "test"   # 结构：dataset/test/<class_name>/*.jpg
MODEL_NAME = "ViT-B/32"      # OpenAI CLIP
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32
TOPK = 5

# =========================
# 2) 类别名：拼音 -> 中文
#    你的 class_names.txt 里是拼音，这里用于 prompt
# =========================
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
    lambda cn: f"一张{cn}的照片",
    lambda cn: f"这是一道{cn}",
    lambda cn: f"美味的{cn}",
]

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# =========================
# 3) 读取类别
# =========================
def load_classes(class_file):
    with open(class_file, "r", encoding="utf-8") as f:
        classes = [line.strip() for line in f if line.strip()]
    return classes

# =========================
# 4) 构建文本特征
# =========================
@torch.no_grad()
def build_text_features(model, classes, template_fn):
    texts = []
    for cls in classes:
        cn_name = PINYIN_TO_CN.get(cls, cls)
        texts.append(template_fn(cn_name))

    tokens = clip.tokenize(texts).to(DEVICE)
    text_features = model.encode_text(tokens)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    return text_features

# =========================
# 5) 单张图像预测
# =========================
@torch.no_grad()
def predict_image(model, preprocess, image_path, text_features):
    image = Image.open(image_path).convert("RGB")
    image_input = preprocess(image).unsqueeze(0).to(DEVICE)

    image_features = model.encode_image(image_input)
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)

    logits = (image_features @ text_features.T).squeeze(0)
    probs = logits.softmax(dim=-1)
    topk = torch.topk(probs, k=min(TOPK, probs.shape[-1]))
    return topk.indices.cpu().tolist(), probs.cpu().tolist()

# =========================
# 6) 评估
# =========================
def evaluate(model, preprocess, classes, template_fn, test_root):
    class_to_idx = {c: i for i, c in enumerate(classes)}
    text_features = build_text_features(model, classes, template_fn)

    y_true = []
    y_score = []
    y_pred = []
    paths = []

    for cls in classes:
        cls_dir = Path(test_root) / cls
        if not cls_dir.exists():
            print(f"[WARN] missing folder: {cls_dir}")
            continue

        for p in cls_dir.rglob("*"):
            if p.suffix.lower() not in IMG_EXTS:
                continue
            paths.append((str(p), cls))

    for img_path, gt_cls in tqdm(paths, desc="Evaluating", ncols=100):
        topk_indices, probs = predict_image(model, preprocess, img_path, text_features)
        gt_idx = class_to_idx[gt_cls]

        y_true.append(gt_idx)
        y_score.append(probs)
        y_pred.append(topk_indices[0])

    top1 = top_k_accuracy_score(y_true, y_score, k=1, labels=list(range(len(classes))))
    top5 = top_k_accuracy_score(y_true, y_score, k=min(TOPK, len(classes)), labels=list(range(len(classes))))

    return {
        "top1": float(top1),
        "top5": float(top5),
        "y_true": y_true,
        "y_pred": y_pred,
        "y_score": y_score,
    }

# =========================
# 7) 主程序
# =========================
def main():
    classes = load_classes(CLASS_FILE)
    assert len(classes) > 0, "class_names.txt 为空"

    print(f"Loaded {len(classes)} classes")
    print(f"Device: {DEVICE}")

    model, preprocess = clip.load(MODEL_NAME, device=DEVICE)
    model.eval()

    results = []
    for i, template_fn in enumerate(TEMPLATES, 1):
        print(f"\n=== Template {i} ===")
        out = evaluate(model, preprocess, classes, template_fn, TEST_ROOT)
        print(f"Top-1: {out['top1']:.4f}")
        print(f"Top-5: {out['top5']:.4f}")
        results.append({
            "template_id": i,
            "top1": out["top1"],
            "top5": out["top5"],
        })

    with open("baseline_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\nSaved to baseline_results.json")

if __name__ == "__main__":
    main()