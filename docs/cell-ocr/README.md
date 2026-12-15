# 单元格二次识别与行列约束融合

2026 年 12 月 15 日 · [算法提交](https://github.com/lux-RT/myTATR/commit/4555beb42383484068a1b5277165b02198ea30a1) · [上一版对照](../postprocessing/README.md) · [逐图案例与误改](cases.md)

在原来固定的 1,000 张测试图中，整表内容完全正确的表从 103 张增至 125 张，增加 2.20 个百分点，原来正确的 103 张全部保留。新增全对的 22 张中，18 张只改了空格。仍有 875 张存在内容差异。该名单已用于前期误差分析，结果用于版本回归比较。独立泛化能力还需在未参与开发的样本上评价。

## 使用方法

沿用项目的 TATR 和 OCR 环境。下列命令从原图开始识别，不需要数据集标注。

```powershell
.\run.bat --cell-ocr --threads 3 --images "D:\tables\example.jpg"
.\run.bat --cell-ocr --threads 3
```

第一条处理指定图片，第二条处理仓库中的十张示例。单独加 `--cell-ocr` 会启用四项后处理并进行二次识别。如同时指定 `--postprocess` 的子项，则按指定的子项生成首轮结果。原命令 `.\run.bat` 和 `.\run.bat --postprocess all` 仍分别运行最初流程和上一版四项后处理。

输出目录中的 `first-pass/` 保存首轮表格，`cell-candidates/` 保存局部识别结果。根目录下同名 JSON、CSV、HTML 保存融合表。两轮识别不一致时，JSON 中的 `table.cells[].second_pass` 记录原文、局部文字、拟采用文字、两次置信度、局部行坐标、采用与否以及理由。原始文字框索引保持不变，补回的空格可通过局部行坐标溯源。结构框不变，叠加图中的 OCR 框仍表示整图检测结果。

## 测试对照

固定 [原始测试名单](../benchmark-1000/manifest.json)，随机种子 42，1,000 张图来自 987 篇论文。基准采用上一版 F 组的相同图片、TATR 预测、整图 PP-OCRv6 small 结果和四项后处理。两种二次识别策略共用同一批局部候选。识别模型权重不变，局部裁图和识别头的输入处理是新增的实验条件，需计入推理代价。

| 方法 | 整表全对 | AccCon | GriTS Con | 新增全对 | 原对现错 |
|---|---:|---:|---:|---:|---:|
| 上一版 F 组 | 103 | 10.30% | 94.301% | — | — |
| 二次识别后仅按置信度选择 | 93 | 9.30% | 94.392% | 10 | 20 |
| 二次识别后按行列和内容约束融合 | 125 | **12.50%** | **94.717%** | **22** | **0** |

两种新增方案都只改变单元格内容。逐张核对行列、合并关系与边界坐标后，三组的 GriTS Top 均为 98.095%，GriTS Loc 均为 73.034%。AccCon 和 GriTS Con 使用官方严格比较。内容网格变化时调用官方 `grits_con`，结果完全一致时复用上版分数。逐表核对了内容网格严格相等与 AccCon 的一致性。

| 类型 | 上一版 F 组 | 约束融合 | 新增全对 |
|---|---:|---:|---:|
| 简单表 | 64 / 482 | 78 / 482 | 14 |
| 复杂表 | 39 / 518 | 47 / 518 | 8 |

相对 F 组，437 张内容相似度提高，547 张不变，16 张降低。按来源论文成组配对重采样 2,000 次，AccCon 增量的 95% 区间为 +1.30 至 +3.20 个百分点，GriTS Con 为 +0.31 至 +0.54 个百分点。区间反映本批样本的抽样波动。

测试中读取了 60,823 格的 65,730 行局部文字，最终修改 461 张图的 1,312 格。815 张表的行列和合并范围与标注逐格对应，其中改对 708 格、改错 7 格、改后仍有差异 143 格。其余 185 张表有 454 处改写，结构差异使逐格归因不可靠，整表评分仍包含全部图片。

局部读图、裁剪、识别和融合平均额外耗时约 1.37 秒/表。两批各 500 张并行执行，每批使用 3 个 ONNX CPU 线程，期间还有评分任务运行。耗时不含模型加载、候选文件写盘、评分及导出，也未重复计算首轮 TATR 和整图 OCR。

## 算法

1. [裁剪](../../tatr_ocr/cell_crop.py)使用预测格坐标，从原图找出有墨迹的文字行，去掉边缘长线并添加白边。高度小于 48 像素的局部行先放大两倍。裁剪保留原图坐标，跳过没有有效内容的区域。
2. [局部识别](../../cell_ocr.py)复用 RapidOCR 3.10.0 中的 PP-OCRv6 small 识别头。局部文字行已分割，跳过检测和方向分类，识别输入高度为 48，最小填充宽度为 160，长行按比例扩展。多行候选按顺序拼接，以最低行置信度作为候选置信度。
3. [行列参考](../../tatr_ocr/context_consistency.py)只读取首轮单元格，排除目标格本身。预测值相同或格式一致的相邻行列提供证据，已改写的单元格不参与后续投票。
4. [融合](../../tatr_ocr/candidate_fusion.py)保留原文和局部候选。纯数字补小数点需要局部识别实际读出小数点，数字序列保持一致，并有行列精度支持。其他规则检查已有词间空格、重复值、符号和脚注等。对照组在局部候选非空且置信度更高时直接采用它，首轮分数为原格 OCR 框的平均值。

单独使用局部高置信度候选损失了 20 张原来全对的表。实际使用中仍应核查比较符号、单位和脚注。第 227 张的比较符号发生误改，第 403 张的漏读小数点也没有被恢复。

## 验证集与复现

使用原验证名单的前 200 张选择规则。三组全对数分别为 24、17、32。该组参与了规则开发，不能作为独立评估结果。测试评分前固定裁剪、识别与融合代码，配置中保存各模块摘要。输入图片和模型可在不读取参考文字的情况下生成候选，官方词和 XML 仅在打分阶段用于恢复标注。

| 样本 | 运行配置 | 逐表评分 | 汇总 | 核验及全对状态变化 |
|---|---|---|---|---|
| 开发 200 张 | [配置](development/config.json) | [CSV](development/metrics.csv) | [结果](development/summary.json) | [核验](development/audit.json) |
| 测试 1,000 张 | [配置](regression/config.json) | [CSV](regression/metrics.csv) | [结果](regression/summary.json) | [核验](regression/audit.json) |

先按[上一版说明](../postprocessing/method.md)准备固定名单缓存与六组对照结果。下面以本机相同目录名为例，`--tables` 指向上一版 F 组的 JSON 所在目录。按项目设置将 `$tatr` 指向安装了 TATR 依赖的解释器。验证与测试使用独立输出目录，缓存配置不一致时需要换一个新目录。

```powershell
$ocr = ".\.venv-ocr-v6\Scripts\python.exe"
$tatr = ".\.venv-tatr\Scripts\python.exe"
& $ocr cell_ocr.py --manifest outputs/val-1000-seed42/manifest.json --tables outputs/postprocess-val-1000-seed42/combined --out outputs/cell-pass-val --threads 3 --count 200
& $tatr run_cell_benchmark.py --cache outputs/val-1000-seed42 --baseline outputs/postprocess-val-1000-seed42 --candidates outputs/cell-pass-val --results outputs/cell-final-val --count 200
& $tatr audit_cell_results.py outputs/cell-final-val docs/postprocessing/validation/metrics.csv

& $ocr cell_ocr.py --manifest outputs/benchmark-1000-seed42/manifest.json --tables outputs/postprocess-regression-1000-seed42/combined --out outputs/cell-pass-test --threads 3
& $tatr run_cell_benchmark.py --cache outputs/benchmark-1000-seed42 --baseline outputs/postprocess-regression-1000-seed42 --candidates outputs/cell-pass-test --results outputs/cell-final-test
& $tatr audit_cell_results.py outputs/cell-final-test docs/postprocessing/regression/metrics.csv
```

最后一步核对已发布的 F 组逐图分数和本轮三组结果，复查 JSON、CSV、HTML，并输出配对区间及新增全对和退步的图片编号。代码测试可运行 `& $tatr -X utf8 -m unittest discover -s tests`。
