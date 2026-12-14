# 后处理算法与实验复现

四项处理均在 TATR 和 OCR 推理后执行。模型、阈值、OCR 放大倍数和评分标准保持固定。推理只读取预测的结构框、OCR 文字及原图像素。XML 和官方词信息只用于重建评分参考。

## 识别自己的图片

在项目根目录执行以下命令。省略 `--images` 会处理仓库自带的十张图片。

```powershell
.\run.bat --postprocess all --images "D:\tables\example.jpg"
.\run.bat --postprocess assignment text
.\run.bat
```

第一条启用四项规则。第二条只改文字归属与拼接。最后一条使用原方案。每次输出都保存在单独目录，JSON 保留原始 `tokens` 和最终 `table.cells`。

| 组别 | 独立开关 | 处理内容 | 核验重点 |
|---|---|---|---|
| A | 不传开关 | 最大覆盖率达到 50% 时分配，同行用空格，跨行换行 | 与原实验逐图核对 |
| B | `boundary` | 根据已分配的文字框收紧单元格边界 | 结构和文字评分应与 A 一致 |
| C | `text` | 按行间距拼接换行，检查紧邻标点 | 结构和位置评分应与 A 一致 |
| D | `assignment` | 对有歧义的文字框评分，有图像证据时拆分跨列文本 | 结构和位置评分应与 A 一致 |
| E | `conflict` | 在逻辑网格中消除多重占用并补齐空位 | 检查重叠、空洞、原有合并关系 |
| F | `all` | 依次执行冲突处理、文字归属、拼接、边界修正 | 与 A 配对比较，记录得失和失败 |

## 四项规则

### 合并单元格

[conflict.py](../../tatr_ocr/conflict.py) 先统计每个逻辑位置的占用次数。上游非极大值抑制有时已缩小低置信度合并对象的行列索引，但其矩形还保留原来的范围，再用矩形建格就可能重复占位。对于有冲突或缺口的网格，按置信度从高到低取修正后的连续行列索引，在未占用的位置建立矩形合并格。剩余位置还原为普通格。有效网格直接保留，随后再分配文字。重叠表统计指逻辑位置重复占用，不包含相邻像素框的轻微相交。

### 文字分配与拆分

[assignment.py](../../tatr_ocr/assignment.py) 以文字框面积为分母计算覆盖率。先用覆盖率至少 80% 且唯一的候选框建立行列对齐参考。最大覆盖率在 50% 到 80% 之间且存在多个覆盖率至少 20% 的候选格时，对覆盖率至少 25% 的候选计算

$$S = 0.45 O + 0.10 I + 0.10 P + 0.35 A.$$

`O` 是覆盖率，`I` 表示中心是否在格内，`P` 是中心接近程度，`A` 是相邻文字的对齐程度。中心偏移分别除以单元格半宽和半高，取一减归一化欧氏距离并截断至非负。同行看垂直中心位置，同列看左边、右边和中心位置中最接近的一项。以文字高度为尺度，缺少对齐参考时该项取 0.5。得分相同优先覆盖率更高者，再按原候选顺序选取。

对于跨相邻两列且行范围相同的文字框，先检查原图。列缝处需有至少 3 像素且不小于文字框高度 35% 的空隙，两侧均需有可见内容。用两侧墨迹宽度估计分词比例，接受相差不超过 0.10 的唯一空白断点，两段各自的格内覆盖率都需达到 75%。无图、多解或证据不足时不拆分。普通未拆分文字仍需满足最大覆盖率至少 50%。

拆分后的格子在 `token_fragments` 中记录原始序号、文本和分段坐标。两个格子可追溯到同一个源框，`assigned_tokens` 对源框只计一次。`ambiguous_token_indices` 按边界修正前的网格记录几何歧义，`split_token_indices` 列出真正拆分的源框。

### 文字拼接

[text_processing.py](../../tatr_ocr/text_processing.py) 按垂直中心分行，再按横坐标排序。普通换行拼成一个空格，行间空白大于两行中较高一行的高度时保留换行。相邻 OCR 框距离不超过较小字框高度的四分之一时，右侧的闭合标点或左侧的开括号与邻词贴合。不猜测丢失的小数点，不统一横线、引号和数学符号。

### 边界修正

[boundary.py](../../tatr_ocr/boundary.py) 先把已分配的文字框裁到原格内，再按行取上下边界、按列取左右边界。跨格文字只参与首尾行列外边缘的计算。空白格、无效修正保留原框，修正不扩大原框，也不改变文字归属。它使用 OCR 坐标，不能把位置分数的上升解释为重新训练带来的定位提升。

## 六组对照实验

下列命令使用不同的缓存和结果目录。运行 `ablate` 时，`--out` 指向只读的已有缓存，`--results` 指向本次报告。两者不能相同或互相包含。省略 `--results` 自动生成新目录。

```powershell
# 新建验证集实验，需本地数据、TATR 权重和独立 OCR 环境
.\run_benchmark.bat study --count 1000 --seed 42 --out outputs/val-new --results outputs/compare-new

# 已有缓存只需运行下面的命令，两个模型都不会再次启动
.\run_benchmark.bat ablate --out outputs/val-1000-seed42 --results outputs/compare-val-new
.\run_benchmark.bat ablate --out outputs/benchmark-1000-seed42 --results outputs/compare-test-new
```

环境安装见 [项目说明](../../README.md)，数据根目录和词文件校验见 [千图测试说明](../千图测试运行说明.md)。验证集还需要 `PubTables-1M-Structure_Filelists/val_filelist.txt`、解压后的 `PubTables-1M-Structure_Annotations_Val/` 及对应图像。图像支持解压目录、目录内同名 TAR 或外层 TAR.GZ。按官方名单排序后用固定种子无放回抽样，只提取选中的图片和词文件。

验证集和测试集分开存放。旧实验导出包只含展示结果，复用缓存还需要原始 `manifest.json`、图像和 XML、`predictions/`、`ocr/`、`words/` 及配套配置。遇到输入或配置变化时使用新目录。六组比较逐表落盘，同一代码、配置、输入和结果目录可接续。将独立启动的推理和对照阶段并行时，词信息准备完成后可给 `ablate` 增加 `--wait-for-inputs`，连续 30 分钟无新输入会报错。

### 权重选择与配对统计

本机使用相邻目录的 Python，可以替换为项目的 `.venv-tatr\Scripts\python.exe`。

```powershell
$python = '..\PubTables-1M复现\.venv-download\Scripts\python.exe'
& $python -X utf8 compare_weights.py --cache outputs/val-1000-seed42 --count 200
& $python -X utf8 analyze_ablation.py outputs/compare-val-new --prefix 200
& $python -X utf8 analyze_ablation.py outputs/compare-test-new
& $python -X utf8 -m unittest discover -s tests -v
```

权重比较只接受验证集。以固定名单前 200 张为开发样本，比较三组权重。先按 GriTS Con、再按 AccCon 排序。相同预测的配对差值计零，完整保留分母。只把所选权重写入算法默认值，实验过程中不动态更新。

统计脚本保持 `metrics.csv` 的原始名单顺序。验证集报告同时给出全部结果、去掉调参前缀后的结果，以及进一步去掉同论文表格的结果。置信区间按论文成组有放回抽样 2,000 次，随机种子为 42。每次统计 F 与 A 在相同表格上的平均差，取 2.5% 和 97.5% 分位数。

### 输出文件

- `index.html` 展示组间对比并链接 F 组每张表的 HTML。
- `config.json` 保存输入清单哈希、模型配置、权重、代码和官方评分源码摘要。
- `metrics.csv` 按原始表序列出六组指标、重叠、拆分、运行时间及异常。
- `summary.json` 汇总简单表、复杂表、全部表以及相对 A 的整表准确得失。
- `records/` 保存逐图输入哈希和指标，`combined/` 包含组合方案的 JSON、HTML、CSV 和框图。

评分使用仓库中未改动的微软 GriTS 与 AccCon。只有参考网格和预测网格的形状、类型、数值或文本都相同时才复用对应分数。运行失败计零并计入总数。耗时只统计单组后处理，未包括模型推理、读取图像、写盘和评分。
