# Chinese Food VLM Dataset

阶段一数据清理已完成。

## 当前状态

- 类别数：26
- 总图片数：20451
- 可读图片：20451
- 坏图：0
- 跨 train / val / test 重复：0
- 重复组总数：273

结论：数据集已经满足正常训练的基本条件，且不存在跨 split 的数据泄漏。

## 阶段一目标

阶段一的目标是完成数据集基础清理，确保：

1. 图片文件可正常读取
2. train / val / test 之间没有重复样本
3. 类别结构完整
4. 数据集可以进入训练阶段

目前阶段一已完成。

## 数据集说明

数据集目录应保持如下结构：

```text
dataset/
  train/
  val/
  test/
每个子目录下按类别组织图片，或按项目现有训练脚本要求的格式存放。

清理结果
本次检查结果如下：

num_classes_found: 26
total_images: 20451
valid_images: 20451
invalid_images: 0
duplicate_groups: 273
cross_split_duplicate_groups: 0
说明：

没有坏图
没有跨 split 重复
仍存在少量 split 内部重复组，但不影响基础训练
验证脚本
可使用 yanzheng.py 检查数据集状态。

预览模式：

python yanzheng.py "F:\chinese-food-vlm\dataset"
执行清理：

python yanzheng.py "F:\chinese-food-vlm\dataset" --apply
如果报告文件被占用导致写入失败，可以先关闭正在打开的 CSV 文件，再重新运行。

备注
阶段一只处理数据集基础质量与跨 split 重复问题
后续如果需要进一步去除 split 内部重复，可在阶段二单独处理