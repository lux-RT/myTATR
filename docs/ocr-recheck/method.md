# 复识与纠错实验的复现方法

## 输入和对照组

以 [d605961 的原图组](https://github.com/lux-RT/myTATR/tree/d605961d6a665caebfd4781d1e1d2660978f4276/docs/ocr-preprocessing) 为 A 组。只使用 PubTables-1M 验证集[固定名单](../cell-ablation/validation-manifest.json)中的 1,000 张表，每篇论文一张，种子为 20261215。每张图片使用相同的 TATR 结构、原始 OCR 框和首轮表格重建结果。图片、结构预测、整图 OCR 和局部候选均从已验证的缓存读取。新增识别取自相同原图。

- PP-OCRv6 Small 检测与识别权重、RapidOCR 3.10.0、ONNX Runtime 1.31.1、CPU 两线程保持不变。沿用原图 1 倍输入，保留引擎内部尺寸处理，不启用方向分类器。
- [运行配置](config.json)顶层的 baseline_arm 和 whole_image_scale 指明本实验使用 native 和 1。嵌套的 extra.config.ocr.scale = 2.0 记录生成上次七种预处理缓存时的程序默认参数，供验证来源。此次所有输入都取自该实验的 native 子目录。
- [补充识别](../../recheck_ocr.py)读入原图及预测结果。官方参考文字、XML 和标注框仅供核对与评分。候选、预测和配置文件均有摘要。不同机器允许本地绝对路径不同，名单顺序、每张图与 XML 的内容摘要、模型和代码版本仍须一致。
- [重建与评分](../../run_recheck.py)逐格复现 A 组最终原文，同上次保存的内容逐字核对。B、C 使用对应的局部读法重跑融合、字符复识选择及版面修正。D、E、F 在 A 的最终格子上各自启用一个模块。G 先执行选中的复识步骤，再按 F、E、D 顺序执行选中的规则。每一步只读取该步开始前的结果，避免同一轮改写影响后面的同行同列证据。

## 五项单独改动

| 组 | 与原图基准的差异 |
|---|---|
| B | A 已为可裁出文字行的预测格执行独立 OCR。B 补读无局部文字的格子，以及首轮为空且局部置信度不足 0.90 的格子。灰度界限从 170 放宽到 208，移除靠边长线，保留小笔画并扩大留白，局部图放大 3 倍送入相同识别头。只保留非空且分数优于旧局部读法的候选，沿用原融合规则。 |
| C | 取消每表 16 格上限，保持原来的优先级规则和空白图过滤。复识优先级大于零且能裁出有效文字行的全部格子。保留原 16 格的原始推理结果，额外格子单独组批，沿用细节、对比度两个视图及同一字符解码器。 |
| D | 独立数字区间的 ASCII 连字符改为区间横线。前导负号须同时有同行或同列格式与候选支持。比较符、正负号、乘号等转换还要求至少两份候选支持。 |
| E | 在现有小数点规则后，利用局部候选、行列数字格式及笔画底部的灰度检查小数点或逗号。尾部微小标点和脚注须有两份候选支持及位置相符的独立像素。 |
| F | 对原读法、单格局部候选及两个增强视图的字符候选重新排序。使用原置信度、两组候选权重、同行同列的重复文字与格式。胜者至少有两个来源支持且分数领先 0.38。限制数字、正负号及小数分隔符的改动。 |

[规则实现](../../tatr_ocr/recheck_rules.py)不改变行列、合并范围、模型权重或默认推理入口。C 的新增候选只在启用 C 的方案中使用，B 的补读候选同理。若 B 改变了局部融合结果，就按更新后的优先级重新选格。

## 评分及组合

1. **整表全对率**按项目 AccCon 表示。GriTS Con 为 1 记一张全对。对每份变化后的不同内容网格运行官方评分，完全相同的输出可复用已核验得分。再按展开合并格后的文字矩阵逐项相同独立核对全部结果。整表保留空格、换行、大小写、Unicode 字符。另一个更严格的检查还要求所有合并范围都相同。
2. **首轮 OCR 完整率**沿用[上次原始框评分口径](../ocr-preprocessing/method.md)。按文字框面积计算与标注格的重叠比例，分配给占比最高且至少覆盖 20% 的一个格子，按阅读顺序比较。只忽略空白，保留符号、字形和数量。标注格仅用于评分，错格也会扣分。
3. **单元格匹配率**是全部严格匹配的非空标注格数除以 62,940。行列跨度和原文均相同才计一次，合并格计一个。每组修对数减改错数须等于对 A 的净增加数。

[组合规则](../../recheck_plan.py)先比较各组整表全对张数，再比较匹配格数。只要整表全对张数净增，或整表持平且匹配格数净增，就选入 G。敏感性检查按验证集序号从 1 开始轮流分到五份。每次用另外 800 篇选组合，统计留出的 200 篇。五次结果合并为 [selection-check.csv](selection-check.csv)，不重复计入七组主结果。

[统计脚本](../../recheck_report.py)以论文为配对单位，按种子 20261218 重采样 20,000 次，报告变化量的单项 95% 百分位区间。单元格指标按每次重采样的总匹配格数和总参考格数重新计算。整表做双侧精确 McNemar 检验，单元格按每篇论文的匹配数差值进行双侧随机变号精确检验。对 B 至 F 的 5×2 个检验统一做 Holm 校正。首轮完全相同，不做无变化的检验。G 的区间以所选组合固定为条件，不能反映选择过程带来的不确定性。已用本验证集分析过横线等错误，五份检查只验证组合选择的稳定性，不能替代独立测试。

## 复算公开统计

在仓库根目录安装 Python 3.12、NumPy 与 Pillow 后运行。无需模型、原始图片或参考文字。

~~~powershell
python -X utf8 recheck_report.py --verify-public --report docs/ocr-recheck --html outputs/ocr-recheck.html
~~~

[主表](metrics.csv)的每张表有 A 至 G 七行。recipe 为空表示沿用基准，reviewed 是实际双尺度复识格数，rescanned 是额外裁图送入识别的格数，retained 是保留的补读候选数。wrong_cells 在格子划分不同的表上为 −1。actions 记录 D、E、F 的规则触发数，fixed 和 broken 则比较全部最终格子与 A 组的得失。

## 从图片重新运行

按[项目安装说明](../../README.md#首次安装)和[数据说明](../千图测试运行说明.md)准备验证集和权重。在仓库根目录执行。已有同版本的原图组、局部复识及完整参考缓存时直接复用，跳过前三条推理命令。

~~~powershell
$cache = "outputs/validation-1000-seed20261215"
$native = "outputs/preprocessing-validation-1000"
$out = "outputs/ocr-recheck"
$ocr = ".\.venv-ocr-v6\Scripts\python.exe"
$tatr = ".\.venv-tatr\Scripts\python.exe"

.\run_benchmark.bat validation --threads 2 --workers 3 --out $cache
& $ocr -X utf8 preprocess_ocr.py --cache $cache --out $native --workers 3 --arms x2 native
& $tatr -X utf8 run_preprocess_ablation.py --cache $cache --out $native --ocr-python $ocr --workers 2 --arms x2 native

& $ocr -X utf8 recheck_ocr.py --cache $cache --native $native --out $out --workers 3
& $tatr -X utf8 run_recheck.py --cache $cache --native $native --out $out --workers 4
& $tatr -X utf8 recheck_report.py --cache $cache --native $native --out $out --report "$out/report" --html "$out/对照报告.html"
~~~

初次运行使用新的输出目录。中断后在输入与代码不变时可复用已完成的补读和字符候选，评分脚本会重新计算全部组。仓库只发布样本编号、计数、评分与配置摘要。
