# visualize_all_experiments.py
# 26类中餐全实验可视化分析
# 一次性分析 zero_shot, few_shot, few_shot_aug, lora 四个实验

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import shutil
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置 ====================
METRICS_PATH = "eval_out/metrics.json"           # metrics.json 路径
PREDICTIONS_PATH = "eval_out/predictions.csv"    # predictions.csv 路径
TEST_ROOT = "test"                               # 测试集图片根目录
OUTPUT_DIR = "visualization_full"                # 输出目录

# 要分析的实验列表
EXPERIMENTS = ["zero_shot", "few_shot", "few_shot_aug", "lora"]

# 实验名称映射
EXPERIMENT_NAMES = {
    "zero_shot": "Zero-shot (零样本)",
    "few_shot": "Few-shot (5-shot 原型)",
    "few_shot_aug": "Few-shot + Aug (增强)",
    "lora": "LoRA 微调"
}

# 26类中餐拼音→中文映射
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

# 菜系分类
CUISINE_MAP = {
    "川菜": ["gongbaojiding", "huiguorou", "mapodoufu", "yuxiangrousi", "suancaiyu", "yuxiangqiezi"],
    "粤菜": ["baizhanji", "chashao", "kaoyashaoe", "shuijingxiajiao", "haoyouxilanhua"],
    "苏菜": ["qingzhengluyu", "songshuguiyu", "tangculiyu", "yangzhouchaofan"],
    "鲁菜": ["congbaoyangrou", "hongshaorou", "tangcupaigu", "youmendaxia"],
    "西北菜": ["roujiamo", "hongshaoniuroumian", "suanlatudousi"],
    "其他/家常": ["jiaozi", "xiaolongtangbao", "xihongshichaojidan", "shousibaocai"],
}

CLASSES = list(PINYIN_TO_CN.keys())
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================== 1. 加载数据 ====================
print("=" * 70)
print("26类中餐全实验可视化分析")
print("=" * 70)

with open(METRICS_PATH, "r", encoding="utf-8") as f:
    metrics = json.load(f)

# ==================== 2. 整体性能对比 ====================
print("\n[1/5] 生成整体性能对比...")

summary_data = []
for exp in EXPERIMENTS:
    data = metrics[exp]
    summary_data.append({
        "实验": EXPERIMENT_NAMES[exp],
        "Top-1": data["top1"] * 100,
        "Top-5": data["top5"] * 100,
        "准确率": data["top1"] * 100
    })

df_summary = pd.DataFrame(summary_data)

# 绘制整体性能对比图
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(EXPERIMENTS))
width = 0.35

bars1 = ax.bar(x - width/2, [d["Top-1"] for d in summary_data], width, label='Top-1', color='#3498db')
bars2 = ax.bar(x + width/2, [d["Top-5"] for d in summary_data], width, label='Top-5', color='#2ecc71')

ax.set_xlabel('实验配置')
ax.set_ylabel('准确率 (%)')
ax.set_title('各实验配置性能对比')
ax.set_xticks(x)
ax.set_xticklabels([d["实验"] for d in summary_data], rotation=15, ha='right')
ax.legend()
ax.set_ylim(0, 105)

# 在柱子上标注数值
for bar in bars1:
    height = bar.get_height()
    ax.annotate(f'{height:.1f}%', xy=(bar.get_x() + bar.get_width()/2, height),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)
for bar in bars2:
    height = bar.get_height()
    ax.annotate(f'{height:.1f}%', xy=(bar.get_x() + bar.get_width()/2, height),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "00_overall_comparison.png"), dpi=300, bbox_inches='tight')
plt.close()
print(f"  -> {OUTPUT_DIR}/00_overall_comparison.png")

# ==================== 3. 各实验混淆矩阵 ====================
print("\n[2/5] 生成混淆矩阵热力图...")

for exp in EXPERIMENTS:
    data = metrics[exp]
    cm = np.array(data["cm"])
    top1 = data["top1"]
    
    plt.figure(figsize=(18, 16))
    labels = [PINYIN_TO_CN.get(c, c) for c in CLASSES]
    
    # 百分比混淆矩阵（行归一化）
    cm_percent = cm.astype('float') / cm.sum(axis=1, keepdims=True).clip(min=1) * 100
    
    sns.heatmap(cm_percent,
                xticklabels=labels,
                yticklabels=labels,
                annot=False,
                fmt='.1f',
                cmap='RdYlBu_r',
                vmin=0, vmax=100,
                cbar_kws={'label': '预测比例 (%)'})
    
    plt.title(f'{EXPERIMENT_NAMES[exp]}\nTop-1 = {top1*100:.2f}%', fontsize=14)
    plt.xlabel('预测类别', fontsize=12)
    plt.ylabel('真实类别', fontsize=12)
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"{exp}_confusion_matrix.png"), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  -> {OUTPUT_DIR}/{exp}_confusion_matrix.png")

# ==================== 4. 易混淆类别分析 ====================
print("\n[3/5] 分析易混淆类别...")

all_confusion_pairs = {}

for exp in EXPERIMENTS:
    data = metrics[exp]
    cm = np.array(data["cm"])
    
    errors = []
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if i != j and cm[i][j] > 0:
                errors.append({
                    "真实": CLASSES[i],
                    "真实中文": PINYIN_TO_CN.get(CLASSES[i], CLASSES[i]),
                    "预测": CLASSES[j],
                    "预测中文": PINYIN_TO_CN.get(CLASSES[j], CLASSES[j]),
                    "错误数": int(cm[i][j]),
                    "占该类比例": cm[i][j] / cm[i].sum() * 100
                })
    
    errors.sort(key=lambda x: x["错误数"], reverse=True)
    all_confusion_pairs[exp] = errors[:10]

# 打印各实验易混淆类别
for exp in EXPERIMENTS:
    print(f"\n  {EXPERIMENT_NAMES[exp]} 易混淆 TOP 5:")
    for i, e in enumerate(all_confusion_pairs[exp][:5]):
        print(f"    {i+1}. {e['真实中文']} → {e['预测中文']}: {e['错误数']}次 ({e['占该类比例']:.1f}%)")

# 保存易混淆类别对比表
comparison_rows = []
for exp in EXPERIMENTS:
    for e in all_confusion_pairs[exp][:3]:
        comparison_rows.append({
            "实验": EXPERIMENT_NAMES[exp],
            "真实类别": e["真实中文"],
            "预测类别": e["预测中文"],
            "错误数": e["错误数"],
            "占该类比例": f"{e['占该类比例']:.1f}%"
        })

df_confusion = pd.DataFrame(comparison_rows)
df_confusion.to_csv(os.path.join(OUTPUT_DIR, "confusion_pairs_comparison.csv"), index=False, encoding='utf-8-sig')
print(f"\n  -> {OUTPUT_DIR}/confusion_pairs_comparison.csv")

# ==================== 5. 按菜系分层统计（全实验对比） ====================
print("\n[4/5] 按菜系分层统计...")

cuisine_comparison = []

for exp in EXPERIMENTS:
    data = metrics[exp]
    cm = np.array(data["cm"])
    
    for cuisine, class_list in CUISINE_MAP.items():
        class_indices = [CLASSES.index(c) for c in class_list if c in CLASSES]
        if not class_indices:
            continue
        
        total_correct = 0
        total_samples = 0
        
        for idx in class_indices:
            correct = cm[idx][idx]
            total = cm[idx].sum()
            total_correct += correct
            total_samples += total
        
        acc = total_correct / total_samples if total_samples > 0 else 0
        cuisine_comparison.append({
            "实验": EXPERIMENT_NAMES[exp],
            "菜系": cuisine,
            "准确率": acc * 100,
            "样本数": total_samples
        })

df_cuisine = pd.DataFrame(cuisine_comparison)

# 绘制菜系对比图
fig, ax = plt.subplots(figsize=(14, 8))
cuisines = list(CUISINE_MAP.keys())
x = np.arange(len(cuisines))
width = 0.2
colors = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c']

for i, exp in enumerate(EXPERIMENTS):
    exp_data = df_cuisine[df_cuisine["实验"] == EXPERIMENT_NAMES[exp]]
    accuracies = []
    for cuisine in cuisines:
        val = exp_data[exp_data["菜系"] == cuisine]["准确率"].values
        accuracies.append(val[0] if len(val) > 0 else 0)
    
    bars = ax.bar(x + i*width - width*1.5, accuracies, width, label=EXPERIMENT_NAMES[exp], color=colors[i])
    
    # 标注数值
    for bar, acc in zip(bars, accuracies):
        if acc > 0:
            ax.annotate(f'{acc:.1f}%', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                        xytext=(0, 2), textcoords="offset points", ha='center', va='bottom', fontsize=8)

ax.set_xlabel('菜系')
ax.set_ylabel('准确率 (%)')
ax.set_title('各菜系在不同实验配置下的准确率对比')
ax.set_xticks(x)
ax.set_xticklabels(cuisines)
ax.legend(loc='upper right')
ax.set_ylim(0, 105)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "cuisine_comparison.png"), dpi=300, bbox_inches='tight')
plt.close()
print(f"  -> {OUTPUT_DIR}/cuisine_comparison.png")

# ==================== 6. 失败案例图片提取 ====================
print("\n[5/5] 提取失败案例图片...")

try:
    df_pred = pd.read_csv(PREDICTIONS_PATH)
    print(f"  加载 predictions.csv: {len(df_pred)} 条记录")
    
    for exp in EXPERIMENTS:
        df_exp = df_pred[df_pred['model'] == exp]
        wrong = df_exp[df_exp['correct'] == 0]
        
        if len(wrong) == 0:
            print(f"  {exp}: 无错误样本")
            continue
        
        print(f"  {exp}: {len(wrong)} 个错误样本")
        
        # 采样
        sampled = []
        for cls in CLASSES:
            cls_wrong = wrong[wrong['gt'] == cls]
            if len(cls_wrong) > 0:
                sampled.extend(cls_wrong.head(2).to_dict('records'))
        
        if len(sampled) > 12:
            sampled = sampled[:12]
        
        # 保存图片
        failure_dir = os.path.join(OUTPUT_DIR, f"{exp}_failures")
        os.makedirs(failure_dir, exist_ok=True)
        
        case_texts = []
        for idx, item in enumerate(sampled):
            img_path = item['image']
            gt = item['gt']
            pred = item['pred']
            
            gt_cn = PINYIN_TO_CN.get(gt, gt)
            pred_cn = PINYIN_TO_CN.get(pred, pred)
            
            src_path = Path(img_path)
            if src_path.exists():
                dst_name = f"{idx:02d}_{gt}_→_{pred}_{src_path.name}"
                dst_path = Path(failure_dir) / dst_name
                shutil.copy2(src_path, dst_path)
                case_texts.append(f"- 真实: {gt_cn} → 预测: {pred_cn}")
        
        print(f"    已提取 {len(case_texts)} 张图片 -> {failure_dir}")
        
        # 保存说明文件
        with open(os.path.join(failure_dir, "README.txt"), 'w', encoding='utf-8') as f:
            f.write(f"{EXPERIMENT_NAMES[exp]} 失败案例\n")
            f.write(f"共 {len(wrong)} 个错误样本，展示以下 {len(case_texts)} 个典型案例：\n\n")
            f.write("\n".join(case_texts))

except FileNotFoundError:
    print(f"  ⚠️ predictions.csv 未找到，跳过失败案例提取")
    print(f"  请确保 {PREDICTIONS_PATH} 存在")
except Exception as e:
    print(f"  ⚠️ 读取失败: {e}")

# ==================== 7. 生成完整报告 ====================
print("\n生成完整分析报告...")

report = f"""# 26类中餐分类模型性能分析报告

## 1. 实验设置
- **数据集**: 26类中餐食物图像
- **模型**: Chinese-CLIP (ViT-B/16)
- **评估指标**: Top-1 / Top-5 准确率
- **实验配置**:
  - Zero-shot: 固定模板，无训练
  - Few-shot: 5-shot 原型分类器
  - Few-shot + Aug: 带数据增强的5-shot
  - LoRA: 参数高效微调

## 2. 整体性能对比

| 实验配置 | Top-1 | Top-5 |
|----------|-------|-------|
"""

for d in summary_data:
    report += f"| {d['实验']} | {d['Top-1']:.2f}% | {d['Top-5']:.2f}% |\n"

report += f"""
**关键发现**:
- **最佳**: LoRA 微调 ({summary_data[3]['Top-1']:.2f}%)
- **次佳**: Zero-shot ({summary_data[0]['Top-1']:.2f}%) 
  - 有趣的是Zero-shot超过了简单的Few-shot，说明预训练模型的零样本能力很强
- Few-shot 反而比 Zero-shot 差 {summary_data[0]['Top-1'] - summary_data[1]['Top-1']:.2f}%
  - 说明简单的5-shot原型分类器可能破坏了预训练的对齐能力

## 3. 易混淆类别分析
"""

for exp in EXPERIMENTS:
    report += f"\n### {EXPERIMENT_NAMES[exp]}\n\n"
    top5 = all_confusion_pairs[exp][:5]
    if top5:
        for i, e in enumerate(top5):
            report += f"{i+1}. **{e['真实中文']}** → {e['预测中文']}: {e['错误数']}次 ({e['占该类比例']:.1f}%)\n"
    else:
        report += "无明显混淆模式\n"

report += f"""
## 4. 菜系分层分析

各菜系在四个实验中的准确率对比：

| 菜系 | Zero-shot | Few-shot | Few-shot+Aug | LoRA |
|------|-----------|----------|--------------|------|
"""

for cuisine in cuisines:
    row = f"| {cuisine} |"
    for exp in EXPERIMENTS:
        val = df_cuisine[(df_cuisine["实验"] == EXPERIMENT_NAMES[exp]) & (df_cuisine["菜系"] == cuisine)]["准确率"].values
        row += f" {val[0]:.2f}% |" if len(val) > 0 else " - |"
    report += row + "\n"

report += f"""
**菜系识别难度排序** (基于Zero-shot):
"""

cuisine_zero = df_cuisine[df_cuisine["实验"] == EXPERIMENT_NAMES["zero_shot"]]
cuisine_zero_sorted = cuisine_zero.sort_values("准确率", ascending=False)
for _, row in cuisine_zero_sorted.iterrows():
    report += f"- **{row['菜系']}**: {row['准确率']:.2f}%\n"

report += f"""
## 5. 结论

1. **LoRA微调效果最好** ({summary_data[3]['Top-1']:.2f}%)，说明参数高效微调能有效提升细粒度分类能力
2. **Zero-shot意外强劲** ({summary_data[0]['Top-1']:.2f}%)，表明Chinese-CLIP对中餐有较好的预训练知识
3. **Few-shot反而下降**，说明简单的原型分类器不适合这个任务，需要更精细的适配方法
4. **数据增强提升有限**，仅从 {summary_data[1]['Top-1']:.2f}% 提升到 {summary_data[2]['Top-1']:.2f}%
5. **菜系差异明显**，{cuisine_zero_sorted.iloc[0]['菜系']} 最好 ({cuisine_zero_sorted.iloc[0]['准确率']:.2f}%)，{cuisine_zero_sorted.iloc[-1]['菜系']} 最差 ({cuisine_zero_sorted.iloc[-1]['准确率']:.2f}%)

## 6. 可视化文件清单
- 整体性能对比: `00_overall_comparison.png`
- 各实验混淆矩阵: `*_confusion_matrix.png`
- 菜系对比: `cuisine_comparison.png`
- 易混淆类别列表: `confusion_pairs_comparison.csv`
- 失败案例: `*_failures/` 目录
"""

with open(os.path.join(OUTPUT_DIR, "FULL_REPORT.md"), 'w', encoding='utf-8') as f:
    f.write(report)

print(f"  -> {OUTPUT_DIR}/FULL_REPORT.md")

print("\n" + "=" * 70)
print("✅ 全实验分析完成！")
print(f"所有输出文件保存在: {OUTPUT_DIR}/")
print("=" * 70)