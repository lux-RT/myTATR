# myTATR 表格识别

使用 TATR 和 PP-OCRv6，从裁剪好的表格图片中提取行列、合并单元格和文字，导出 HTML、CSV、JSON 和识别框图。

![表格识别流程图。TATR 定位行列和合并单元格，PP-OCRv6 识别文字，系统将文字匹配到单元格，复核后导出结果。](docs/table-specialist/table-recognition-flow.png)

[下载可编辑的整体结构图（PPTX）](docs/table-specialist/table-recognition-flow.pptx?raw=true)

## 双模型识别与字形校正

在项目根目录打开 PowerShell，完成[首次安装](#首次安装)后，执行这一条命令就能用双模型识别示例 09。

~~~powershell
.\run_specialist.bat --images ".\sample_images\09_paragraph_PMC1315350_table_0.jpg"
~~~

把引号内的路径改成自己的表格图片即可。运行结束后，打开终端最后打印的 `tables` 目录查看 HTML、CSV 和标框图。[批量识别和输出位置](#运行)

PP-OCRv6 Small 与 Medium 分别读取原图，训练集字形分类器检查符号，再沿用原有的文字框匹配和局部复识。推理只用图片。固定 1,000 张验证表的**整表全对率为 20.2%，未达到 70%**。首轮文字完整率为 24.2%，非空单元格匹配率为 82.566%。相对上版，新增全对 8 张，失去 3 张。5,000 张独立测试只评估过早期匹配版。

[结果、错误分析与适用范围](docs/table-specialist/README.md) · [单图使用、训练和复核](docs/table-specialist/method.md) · [逐表明细](docs/table-specialist/metrics.csv)

## 上一版单模型 OCR 增强

本分支提供独立的图片识别入口。模型保持不变，首轮结合字符候选、同表字形、预测行列和未覆盖墨迹，再沿用原有匹配优化及组合 G。固定验证集 1,000 张表的**首轮完整率从 21.1% 提到 23.2%，未达到 100%**。最终整表全对率从 19.5% 到 19.7%，非空格匹配率从 81.489% 到 81.619%。最终两项变化仍不足以证明稳定提升。

~~~powershell
.\run_enhanced.bat --images .\sample_images\02_two-column_PMC1087493_table_3.jpg --out .\outputs\single
~~~

[千图结果和错例](docs/table-ocr-enhancement/README.md) · [运行与评分](docs/table-ocr-enhancement/method.md) · [离线报告](docs/table-ocr-enhancement/report.html) · [逐表结果](docs/table-ocr-enhancement/metrics.csv)

## 原图 OCR 复识与纠错消融实验

在同一批 1,000 张验证表上固定首轮原图 OCR 和 TATR 结构。**组合组的整表全对率从 18.2% 提高到 19.5%**，新增全对 14 张，失去全对 1 张。单元格匹配率从 80.47% 提高到 81.49%。首轮文字完整率保持 21.1%。单项中区间横线修正带来的整表收益最大。实验规则单独运行，默认识别流程未改。

[七组对比及错例](docs/ocr-recheck/README.md) · [离线报告](docs/ocr-recheck/report.html) · [逐表结果](docs/ocr-recheck/metrics.csv) · [复现说明](docs/ocr-recheck/method.md)

## 图像预处理消融实验

本分支以**整表全对率**为首要指标，在验证集的同一批 1,000 张表上比较七种首轮输入。原图组全对 182 张，当前默认 2 倍组全对 151 张。跳过额外放大，新增全对 45 张，失去全对 14 张，净增 31 张。首轮文字完整率由 17.1% 提高到 21.1%，最终非空格匹配率由 78.97% 提高到 80.47%。识别模型、后处理和程序默认值均保持原样。

[整表结果与符号案例](docs/ocr-preprocessing/README.md) · [离线对照页](docs/ocr-preprocessing/report.html) · [复现方法](docs/ocr-preprocessing/method.md)

## 测试结果

主指标为**非空单元格完全匹配率**。行列跨度和文字全部一致才算匹配，合并格计一次，分母为全部非空标注格数。

- **原测试集 1,000 张**（种子 42）原版匹配 43,931 格，当前版匹配 47,492 / 61,006 格，净增 3,561 格。
- **验证集 1,000 张**（种子 20261215）原版 72.36%，当前版 **78.97%**（49,701 / 62,940），提高 6.60 个百分点。
- **独立测试集 5,000 张**（种子 20261216）原版 73.10%，跨列修复前的版本（`b2cda1b`）为 **78.97%**，提高 5.87 个百分点。本次未重测这批图片。[分组、耗时和逐表结果](docs/final-test/README.md)

本次跨列修复根据列间空白、局部 OCR 和相邻文字行的位置拆开粘连文字。用相同识别缓存复测，原千图新增 41 个匹配格，验证千图新增 15 个，两批均未损失原有匹配格。示例 09 的 `Section B (14–15)` 已归入第 3 列，绿色文字框也随之拆开。

### 原测试集上与最初 TATR + OCR 的对比

| 指标 | 原版 | 当前版 | 变化（百分点） | 相对变化 |
|---|---:|---:|---:|---:|
| 非空单元格完全匹配率 | 72.01% | 77.85% | +5.84 | +8.11% |
| 单元格精确率 | 74.02% | 79.41% | +5.39 | +7.28% |
| 单元格 F1 | 73.00% | 78.62% | +5.62 | +7.70% |
| 内容相似度 GriTS Con | 93.73% | 94.93% | +1.20 | +1.28% |
| 结构相似度 GriTS Top | 98.07% | 98.09% | +0.02 | +0.02% |
| 位置相似度 GriTS Loc | 50.65% | 73.03% | +22.39 | +44.21% |
| 整表全对率 AccCon | 7.30% | 14.10% | +6.80 | +93.15% |

### 原测试集 1,000 张的九项消融

九项全开的匹配率为 **77.299%**，比原版高 5.29 个百分点（相对提高 7.34%）。当前版另外启用含跨列拆分的版面修正，多匹配 335 格。下表沿用九项消融的原始记录。

每次只关闭一项，贡献按全开减去关闭后的结果计算，相对变化以关闭时的匹配率为基准。下表按未舍入的结果计算。

| 关闭的优化 | 关闭后匹配率 | 开启净增格数 | 贡献（百分点） | 相对变化 |
|---|---:|---:|---:|---:|
| 1 边界修正 | 77.233% | +40 | +0.066 | +0.08% |
| 2 文字拼接 | 74.348% | +1,800 | +2.951 | +3.97% |
| 3 文字归属 | 77.171% | +78 | +0.128 | +0.17% |
| 4 合并冲突修复 | 77.286% | +8 | +0.013 | +0.02% |
| 5 局部 OCR 候选来源 | 75.981% | +804 | +1.318 | +1.73% |
| 6 上下文融合 | 75.612% | +1,029 | +1.687 | +2.23% |
| 7 字符多候选 | 77.114% | +113 | +0.185 | +0.24% |
| 8 双尺度图像增强 | 77.274% | +15 | +0.025 | +0.03% |
| 9 上轮改写复查 | 77.333% | -21 | -0.034 | -0.04% |

按论文配对并校正九次比较后，第 1、2、3、5、6、7 项有正贡献，第 4、8 项的区间跨零，第 9 项净少匹配 21 格。第 5 项关闭时，依赖局部候选的规则也失去输入。各项贡献不可直接相加。[对照条件、配对区间和逐表结果](docs/cell-ablation/README.md)

## 运行

### 双模型识别

在项目根目录打开 PowerShell，按输入方式选择一条命令。只需提供裁好的表格图片。

| 目的 | 命令 |
|---|---|
| 识别自带的 10 张示例图 | `.\run_specialist.bat` |
| 单独识别示例 09 | `.\run_specialist.bat --images ".\sample_images\09_paragraph_PMC1315350_table_0.jpg"` |
| 一次识别多张图片 | `.\run_specialist.bat --images "D:\表格\表 1.jpg" "D:\表格\表 2.png"` |
| 读取文件夹并指定输出目录 | `.\run_specialist.bat --image-dir "D:\表格" --out ".\outputs\my-tables"` |

脚本先运行 `run_enhanced_table.py` 完成结构识别、Small 识别和局部复核，再运行 `run_specialist.py` 完成 Medium 识别、字形校正和最终匹配。两步自动衔接，无需手动指定中间目录，也无需加 `--layout-refine`。

默认每次新建 `outputs/specialist-时间戳/`。指定 `--out` 时，换一批图片请换一个输出目录。

- **最终结果**在 `tables/`（HTML、CSV、PNG）和 `result/`（单元格 JSON）。
- `base/` 保存第一步结果，`resolved/` 保存融合后的文字框。识别过程无需标注，也不计算准确率。

用 `.\run_specialist.bat --help` 查看参数。自定义 Python 环境、模型路径和 DirectML 设置见[双模型运行说明](docs/table-specialist/method.md#一张图片)。

### 早期单模型入口和历史评测

| 目的 | 命令 |
|---|---|
| Small 增强版识别 10 张示例图 | `.\run_enhanced.bat` |
| 版面修正版识别 10 张示例图 | `.\run.bat` |
| 版面修正版单独识别示例 09 | `.\run.bat --layout-refine --threads 2 --images ".\sample_images\09_paragraph_PMC1315350_table_0.jpg"` |
| 复用历史千图缓存做九项消融 | `.\run_benchmark.bat cell-ablate` |
| 用版面修正版评测原测试集 1,000 张 | `.\run_benchmark.bat --layout-refine --threads 2` |
| 复现独立验证集 1,000 张 | `.\run_benchmark.bat validation --threads 2 --workers 3` |
| 原版与早期匹配版配对测试 5,000 张 | `.\run_benchmark.bat final-test` |
| 对比官方基线与原版 OCR | `.\run_benchmark.bat` |

不带参数的 `run.bat` 默认启用完整版面修正。传入图片或线程数时请带上 `--layout-refine`。在 `outputs/` 的本次运行目录查看最终 `*_overlay.png` 和同名 HTML，批量评测可打开 `测试结果.html`。本地缓存不随仓库分发，消融实验可[首次生成缓存](docs/cell-ablation/README.md#运行)。

## 首次安装

已有可用环境可跳过。新电脑推荐 Windows x64 和 Python 3.12，联网依次执行以下命令。

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
& '.\.venv-tatr\Scripts\python.exe' prepare_model.py
```

双模型需要 PP-OCRv6 Small 和 Medium 各自的检测、识别权重。按[权重下载表](docs/table-specialist/method.md#一张图片)将缺少的文件放到 `models/ocr-v6/`，然后运行 `.\run_specialist.bat`。字形校正模型已随仓库提供，默认使用 CPU。

仓库自带 10 张示例图。千图评测需另行[准备 PubTables-1M 数据](docs/千图测试运行说明.md)。[第三方许可](third_party/README.md) · [样本许可](sample_images/DATA_LICENSE.txt)
