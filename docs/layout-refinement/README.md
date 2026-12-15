# 跨列文字分配与空格修复

2026 年 12 月 15 日 · [上版字符识别](../character-ocr/README.md) · [原千图逐表评分](regression/metrics.csv) · [全对状态变化](regression/audit.json)

原 1,000 张图的严格整表准确率从 **13.60% 提升到 13.90%**。新增 3 张全对，原先全对的 136 张均保留。独立验证集仍为 **24/200**。本次可确认部分单元格得到修复，整表提升在独立验证集上尚未复现。

## 先检查错误来源

锁定上版的表格结构、文字框、字符识别结果和官方评分方法。按下表顺序检查，每张表只计入一类。结构能逐格对齐的 815 张表中，有 679 张内容未完全匹配。

| 上版状态 | 张数 | 判断依据 |
|---|---:|---|
| 行列或合并结构不同 | 185 | 无法按行列跨度一一对应，可能同时有识别错误 |
| 已经全对 | 136 | 文字网格严格一致 |
| 仅空白符不同 | 15 | 每一格去掉空白后都相同 |
| 可能只需重排 | 1 | 各格仍有差异，整张表非空白字符及数量相同 |
| 字符数量不足 | 567 | 原始 OCR 和最终内容对每个字符分别取较大计数，仍有字符少于标注 |
| 其余情况 | 96 | 可能包含漏分配、重复、误识或多种错误，无法据此归到单一原因 |

字符数量不足可来自漏检、误识、字形编码或标注差异。这个检查只能说明单纯移动现有文本有局限，无法把 567 张全部归因于 OCR。仅有 1 张满足重排条件也不代表只有 1 张存在分配问题，跨列粘连常与其他错误同时出现。诊断中的去空白与字符计数不参与正式打分。

## 改了什么

- **跨列拆分**。只检查横跨同一行相邻两格的原始文字框。用文字框与邻格的交叠、分词位置和局部复识共同判断，避免邻格已读出的文字再次出现在主格。两边共用原文字框编号，JSON 保留各自的子框。空白序号格也必须从原框里取得数字，并有同行列证据。分配方案有冲突时保持原值。
- **文字间距**。原千图中 683 个错格只差空白，其中 611 个只关联一个 OCR 框。程序在原图中检查符号周围是否有实际间隙，并参考同表已有的间距和成对表头。局部读法能印证时，将单元格内的换行还原为空格。

两项规则共用冻结的预测，互不传递修改结果。未训练新模型，也没有为特定论文或图片编写分支。实现见 [layout_refinement.py](../../tatr_ocr/layout_refinement.py)。

## 评分与误改

| 方案 | 原千图全对 | 原千图 GriTS Con | 开发集全对 | 独立验证全对 |
|---|---:|---:|---:|---:|
| 上版字符识别 | 136 | 94.8278% | 36/200 | 24/200 |
| 只做跨列分配 | 136 | 94.8405% | 36/200 | 24/200 |
| 只处理间距与换行 | 138 | 94.8852% | 38/200 | 24/200 |
| 合并两项 | **139** | **94.8979%** | **38/200** | **24/200** |

原千图中 123 张内容相似度上升，11 张降低，866 张不变。按论文配对重采样 2,000 次，整表准确率增量的 95% 区间约为 0 至 +0.70 个百分点。独立验证集的 GriTS Con 从 94.6968% 升至 94.7761%。原开发集参与了规则选择，独立验证沿用上版另选的 200 篇论文，与原开发和测试名单按论文隔离。

原千图共改写 516 格。其中 125 格因结构无法对齐而不逐格判定，整表评分仍覆盖全部图片。余下 391 格的结果如下。

| 操作 | 修对 | 原本正确却改错 | 改后仍有差异 |
|---|---:|---:|---:|
| 跨列分配和序号归位 | 51 | 0 | 2 |
| 补空格 | 196 | 20 | 113 |
| 合并换行 | 6 | 0 | 3 |
| 合计 | **253** | **20** | **118** |

20 个误改均来自补空格。数字和运算符之间的字距有时较宽，标注中仍紧密相连。在可对齐的 815 张表中，错误格数从 6,528 降至 6,295。独立验证集可对齐的 157 张表中，修对 33 格，未发现原本正确的格被改错，另有 22 格修改后仍有差异。

新增全对的三张图能说明两项改进各自的作用。

| 原名单编号 | 修改内容 |
|---|---|
| 191 | `T1(10CV)` 补为 `T1 (10CV)` |
| 658 | 将混进左栏描述的 `0.71` 归到右栏，消除重复，并将另一格的 `<0.01` 补为 `< 0.01` |
| 847 | 将 `N°` 与 `CD45+ cells` 之间的换行改为空格 |

## 运行与复现

项目原来的运行方式保持不变。新开关自动启用上一版字符识别，在新步骤之前保存 `before-layout/`。新增步骤直接读取已有的文字框、局部读法和原图，不再调用识别模型。输出根目录保存最终表格，`before-layout/review.html` 可以筛选跨格和间距修改。

```powershell
.\run.bat --layout-refine --threads 2 --images "D:\tables\example.jpg"
```

按[上版说明](../character-ocr/README.md)准备三组缓存。把下方解释器路径改为本机 TATR 环境的位置，评分目录需为空。四组共享同一套输入，评分脚本核验原始 OCR、结构预测、参考文字和名单的摘要，并逐张验证布局不变。内容未改变时沿用已核验的上版分数，有变化时重新计算官方 GriTS Con。标注仅用于打分和事后复核。

```powershell
$tatr = ".\.venv-tatr\Scripts\python.exe"
function Invoke-LayoutComparison($Group, $Cache, $Ablation) {
    $out = "outputs/layout-final-$Group"
    & $tatr run_layout_benchmark.py --cache $Cache --ablation $Ablation --baseline "outputs/char-final-$Group" --results $out
    if ($LASTEXITCODE) { throw "Layout evaluation failed" }
    & $tatr review_character_changes.py --cache $Cache --results $out
}
Invoke-LayoutComparison dev outputs/val-1000-seed42 outputs/postprocess-val-1000-seed42
Invoke-LayoutComparison test outputs/benchmark-1000-seed42 outputs/postprocess-regression-1000-seed42
Invoke-LayoutComparison holdout outputs/char-holdout-200-seed602 outputs/char-holdout-ablation
& $tatr -X utf8 -m unittest discover -s tests
```

| 图片组 | 配置 | 逐表评分 | 汇总 | 核验 |
|---|---|---|---|---|
| 开发 200 张 | [配置](development/config.json) | [CSV](development/metrics.csv) | [汇总](development/summary.json) | [核验](development/audit.json) |
| 原测试 1,000 张 | [配置](regression/config.json) | [CSV](regression/metrics.csv) | [汇总](regression/summary.json) | [核验](regression/audit.json) |
| 独立验证 200 张 | [配置](holdout/config.json) | [CSV](holdout/metrics.csv) | [汇总](holdout/summary.json) | [核验](holdout/audit.json) |

评测目录中的 `review.html` 包含原图裁剪、原文、修改结果和可对齐的标注，保存在本地。
