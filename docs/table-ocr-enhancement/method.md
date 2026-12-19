# 表格 OCR 增强模块的使用和复核

## 识别自己的表格

按[项目安装说明](../../README.md#首次安装)准备本地环境、PP-OCRv6 Small 检测与识别权重、TATR 结构模型。每张图应裁到一张完整的表格，保留表头和边缘。无需附带 PDF、词文件、XML 或人工框。

在仓库根目录打开 PowerShell，选择下面一条命令运行。

~~~powershell
.\run_enhanced.bat --images .\sample_images\02_two-column_PMC1087493_table_3.jpg --out .\outputs\single
.\run_enhanced.bat --image-dir .\sample_images --out .\outputs\batch --workers 3 --threads 2
~~~

不带参数时处理仓库中的示例图片，输出到 `outputs/enhanced-demo`。也可直接调用 Python 入口，适用于单独指定模型和环境的情况。

~~~powershell
& .\.venv-tatr\Scripts\python.exe -X utf8 run_enhanced_table.py --images .\sample_images\09_paragraph_PMC1315350_table_0.jpg --out .\outputs\paragraph --ocr-python .\.venv-ocr-v6\Scripts\python.exe --model-dir .\models\table-transformer-structure-recognition
~~~

第一次运行使用空目录。中断时用相同参数继续。输入、代码、权重或线程设置变化时，换一个输出目录以免混用记录。机器内存有限时可以用 `--workers 1`。模型和版本检查沿用仓库固定环境。原有 `run.bat` 的默认行为保持不变。

| 目录 | 内容 |
|---|---|
| tables | 最终 HTML、CSV、带框 PNG。HTML 可查看合并单元格。 |
| readout | 原始文字、坐标、置信度、逐行候选、字符位置与被阈值拦下的低分框。 |
| structure | 由表格图预测的 TATR 结构和临时行列网格。 |
| enhanced | 匹配前的文字框 tokens、逐项改写 changes 和疑点 review。 |
| assigned | 文字与预测框匹配后，复识前的单元格。 |
| final | 最终 table.cells、复识计数、规则记录和各上游文件的摘要。 |

文字框坐标按原图像素给出。JSON 内部索引从 0 开始。置信度是模型给原读法的分数，不能解释为改写后的整表正确概率。review 会标记低置信度、候选分歧或未确认墨迹，未被标记的内容也可能有误。处理关键数值和符号时仍需查原图。

## 首轮怎样增强

1. [保留模型证据](../../table_readout.py)。整图按原始尺寸送入同一套 RapidOCR，保留检测框及逐行贪心读法。通过原有 CTC 前缀搜索保留最多六条路径，以及部分不确定时间步的候选。路径权重仅表示保留候选间的相对质量。恢复按长宽比排序前的行序，并核对每行候选与原始读法。
2. [建立表内参照](../../tatr_ocr/glyph_templates.py)。先用[结构预测](../../enhance_inputs.py)确定可能的行列，冻结同一行、列中的初始读法。只使用本图高置信度、字符位置与墨迹能对齐的样本。字形支持需要另外两条来源不同的文字行。粘连字符或无法分割的字形会限制模板的作用。
3. [约束改写](../../tatr_ocr/constrained_text.py)。结合候选、字形和同行同列格式检查数字分隔符、负号与易混字符。独立数字区间和受限的括号、单位上下文使用区间横线规则。横线约定有歧义，这条规则也可能改错。符号的强制映射仅存在于预测逻辑，评分时保持原字符。
4. [处理跨列和漏行](../../tatr_ocr/table_enhancer.py)。跨列拆分要求相邻预测格、可见列间空隙及唯一合理的断点，保持非空白字符顺序。遮掉已经覆盖的区域，检查剩余墨迹，仅对通过尺寸和边缘检查的区域调用原识别头。根据置信度、重复样式或对应低分框决定是否补入。
5. [完成匹配和复识](../../table_enhance_worker.py)。增强后文字框单独落盘，然后沿用边界、文字重排、归属和冲突处理。按[此前的组合 G](../ocr-recheck/README.md)执行局部补读、双尺度复识、版面修正和符号处理。所有改写按预测结果计算，没有根据单张表的评分选择读法。

## 单次验证与评分

使用[固定验证名单](../cell-ablation/validation-manifest.json)，种子 20261215，每篇论文一张，共 1,000 张。按照[数据说明](../千图测试运行说明.md)准备图片、缓存和模型。已有该名单的图片、结构预测和评分材料时可直接运行以下命令。

~~~powershell
$cache = ".\outputs\validation-1000-seed20261215"
$out = ".\outputs\table-ocr-enhancement"
$ocr = ".\.venv-ocr-v6\Scripts\python.exe"
$tatr = ".\.venv-tatr\Scripts\python.exe"

& $tatr -X utf8 -u run_enhanced_table.py --validation-cache $cache --out $out --ocr-python $ocr --workers 3 --threads 2
& $tatr -X utf8 -u score_enhanced_table.py --cache $cache --out $out --report "$out\public" --html "$out\表格OCR增强验证.html" --ocr-python $ocr --workers 3
~~~

验证模式从既有缓存读取原图与相同 TATR 权重在图上的预测，逐项核对名单和文件摘要。传给 OCR 的清单仅含编号、顺序、图片路径与图片摘要。验证默认省略 1,000 份可视化导出，可加 `--export`。评分单独执行，确认全部预测阶段完成后，才读取官方 XML 和词文件生成参考内容。预测与参考的差异仅保存在本机 audit 目录和本机报告中。

本次使用了可选的 `--crop-cache 上次原图输出目录 上次复识输出目录` 参数。它只在最终匹配后的局部复识中生效。通过[文件摘要链](../../enhance_cache.py)核对上次使用的图像、识别权重、裁剪代码、预处理和线程设置。局部文字候选要求整张表的有序裁剪框全部相同，字符复识还要求整批行序和文字行坐标一致。不同的调用重新识别。没有这些缓存时直接运行上面的命令即可。首轮检测、文字识别和增强都重新执行。

## 三个判定标准

- **首轮完整率**沿用[首轮评估](../../tatr_ocr/preprocessing_metrics.py)。按文字框与标注格相交面积占该文字框面积的比例，归入覆盖最高且至少 20% 的一个格子。按阅读顺序拼接后忽略空白，其余字符严格相等才通过。所有格子都要正确，包含空格子。此指标同时受识别和文字框位置影响。原始读法与增强后读法分别记录。
- **整表全对率**使用官方 GriTS 内容分数等于 1 的比例，即 AccCon。另核对展开后的网格逐项相等，并单列所有逻辑格含空格子的行列跨度与文字完全一致的结果 strict_table。空格、换行、大小写和各类横线均保留。
- **单元格匹配率**按全部非空标注格微平均。行号集合、列号集合和完整原文同时相等才算命中，合并格计一次。按全表计数后相加，分母为 62,940。

逐表 CSV 中 raw_exact、ocr_exact、previous_exact、acc_con 依次表示原模型首轮、本次增强后首轮、上次 G 最终、本次最终是否全对。ocr_wrong 统计首轮有差异的逻辑格数，ocr_fixed 和 ocr_broken 仅针对非空标注格。ocr_stream_exact 允许忽略格间边界，仅作诊断。symbol_missing 与 symbol_extra 统计各格 Unicode 标点和符号的数量差，相似符号替换会同时计为缺失和多出。wrong_cells 为 −1 表示布局不一致，无法逐格直接对齐。actions 是增强模块的动作计数，不能据此推断某条规则单独贡献了多少分。

ocr_one_edit 和 final_one_edit 要求全表恰有一格有误，且只需插入、删除或替换一个 Unicode 码点即可相同。前者按首轮忽略空白的口径计算，后者保留空白且要求逻辑布局一致。unknown_alphabet 按标注中的非空白字符与识别头字典字符集合的差集判定，不能用它推算增强模块的最高分。

## 变化量的统计范围

保持预测固定，在 1,000 篇论文之间做 20,000 次有放回的配对重采样，随机种子为 20261219。用第 2.5 和第 97.5 百分位给出各项变化的 95% 区间。每次按抽到的总匹配数和总非空标注格数重算匹配率。首轮和最终全对数的变化还提供双侧精确 McNemar 检验。统计计算不会触发新的识别。这个验证集曾用于分析误差和选择之前的组合，区间不能消除这种选择带来的影响。

## 不使用模型复核公开结果

~~~powershell
python -X utf8 enhancement_report.py --verify .\docs\table-ocr-enhancement
~~~

该命令需要 NumPy 和 Pillow。它核对发布文件和代码的摘要、历史对照数据、1,000 张表的名单与顺序、得失计数、摘要统计。它不需要验证图片。要重新逐字评分，请使用上面的评分命令。
