# myTATR 表格识别

## 结构图

![表格识别流程图，第 3 区从右向左展示五项核心改进](docs/table-specialist/table-recognition-flow.png)

[下载五项核心改进结构图（可编辑 PPTX）](docs/table-specialist/table-recognition-flow.pptx?raw=true)

## 主要工作

TATR 识别行、列、表头和合并区域。PP-OCRv6 Small 读取整图文字，系统根据文字框的坐标把文字分配到单元格，再依次完成图中的五项处理。

| 核心改进 | 具体做法 |
|---|---|
| 文字拼接优化 | 按阅读顺序拼接格内文字，合并同一段的多行文字，保留段落间的换行。 |
| 单元格局部 OCR | 从原图裁出单元格内的文字行，重新识别并补读漏掉的内容。 |
| 行列上下文融合 | 参考同行同列的数字和文本格式，在整图与局部识别结果中选择更合适的读法。 |
| 文字排版修正 | 拆开横跨多列的文字框，修正空格和换行。 |
| 双模型结果择优 | 对齐 PP-OCRv6 Small 和 Medium 的文字框，比较两组识别结果，保留可靠的局部修正。 |

## 实验结果

在 PubTables-1M [固定验证集](docs/cell-ablation/validation-manifest.json)的 1,000 张表上，完整方案正确匹配 **51,967 / 62,940 个非空单元格（82.566%）**，**202 张表全部正确（20.2%）**。

下表选取与结构图对应的五组消融结果。每组在完整方案上只关闭一项优化，其余步骤保持开启。净增格数和匹配率提升均按完整方案与该组的差值计算，最后再四舍五入。

| 关闭的优化 | 对照组的处理方式 | 单元格匹配率 | 整表全对率 | 开启净增格数 | 匹配率提升（百分点） |
|---|---|---:|---:|---:|---:|
| **完整方案** | 全部步骤开启 | 82.566% | 20.2% | — | — |
| 文字拼接优化 | 同行加空格，跨行保留换行 | 81.430% | 18.7% | +715 | +1.136 |
| 单元格局部 OCR | 跳过单元格内的再次识别和补读 | 82.235% | 19.7% | +208 | +0.330 |
| 行列上下文融合 | 只按置信度选择识别结果 | 81.576% | 16.9% | +623 | +0.990 |
| 文字排版修正 | 跳过排版阶段的跨列拆分和空白修正 | 82.054% | 20.0% | +322 | +0.512 |
| 双模型结果择优 | 直接采用 Small 复核后的结果 | 81.619% | 19.7% | +596 | +0.947 |

**文字拼接优化**对单元格匹配率贡献最大，净增 715 格。**行列上下文融合**对整表全对率贡献最大，使全对表数从 169 张增至 202 张。双模型结果择优的增益包含最后一步的配套纠错，不能全部归于 Medium。

单元格匹配要求行列跨度和文字完全一致，合并格只计一次。整表全对要求展开后的文字矩阵完全一致，空格和换行也参与比较。

[五项消融对比（CSV）](docs/diagram-ablation/selected-five.csv) · [完整逐表数据](docs/diagram-ablation/metrics.csv) · [汇总与 95% 配对置信区间](docs/diagram-ablation/summary.json) · [实验配置](docs/diagram-ablation/config.json)

## 运行命令

### 首次安装

使用 Windows 和 Python 3.12。在项目根目录打开 PowerShell，运行以下命令，再按[权重清单](docs/table-specialist/method.md#一张图片)把 Small 和 Medium 的四个 ONNX 文件放到 `models/ocr-v6/`。

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
.\.venv-tatr\Scripts\python.exe .\prepare_model.py
```

### 识别图片

```powershell
# 自带的 10 张示例图
.\run_specialist.bat

# 单张表格或整个文件夹
.\run_specialist.bat --images ".\sample_images\09_paragraph_PMC1315350_table_0.jpg"
.\run_specialist.bat --image-dir "D:\表格" --out ".\outputs\my-tables"
```

### 复核与重跑消融实验

```powershell
# 核对完整实验的逐表数据与汇总，无需下载数据集
.\run_benchmark.bat diagram --verify

# 已安装旧版环境时补齐依赖，新安装可跳过
.\.venv-ocr-v6\Scripts\python.exe -m pip install -r .\requirements-ocr-lock.txt

# 重跑全部消融实验，包含上述五项。请替换为本机数据目录
.\run_benchmark.bat diagram --data "D:\datasets\PubTables-1M-structure" --out ".\outputs\diagram-ablation"
```

数据目录需包含验证集图片、XML 标注、文件名单和官方词文件。已有同一批验证图的缓存时，可用 `--cache` 指定缓存目录替代 `--data`。结果写入输出目录下的 `report/`。使用同一输出目录可断点续跑，重新实验时请换用新目录。本次 Medium 整图识别使用 DirectML，可通过 `--directml-dir` 指定其运行库目录。默认使用 CPU。
