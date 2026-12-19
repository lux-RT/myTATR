# 从表格图片复现双模型识别

输入是一张或多张裁好的表格。系统从图片估计文字框、单元格与合并范围。训练数据、验证集 XML、官方词文件及分数均无需交给单图识别程序。

## 一张图片

按[项目安装说明](../../README.md#首次安装)准备两个 Python 环境、TATR 及 PP-OCRv6 Small 的权重。将下面两个 PP-OCRv6 Medium 文件放入项目的 `models/ocr-v6`，程序核对 SHA-256。

| 文件 | SHA-256 |
|---|---|
| [检测模型](https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/det/PP-OCRv6_det_medium.onnx) | 92078b7355007ccfffcd4c8cd441a3afd4538904d06881b29a155e1e679907c2 |
| [识别模型](https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/rec/PP-OCRv6_rec_medium.onnx) | eef444829dbbe18d7fea59a3f6eb75647518d2b3a9568d27c92e42940204894b |

在项目根目录用 PowerShell 执行以下命令。第一次运行应选用空输出目录。

~~~powershell
$tatr = ".\.venv-tatr\Scripts\python.exe"
$ocr = ".\.venv-ocr-v6\Scripts\python.exe"
$base = ".\outputs\small-demo"
$out = ".\outputs\specialist-demo"
& $tatr -B -X utf8 run_enhanced_table.py --images .\sample_images\02_two-column_PMC1087493_table_3.jpg --out $base --ocr-python $ocr
& $tatr -B -X utf8 run_specialist.py --base $base --out $out --ocr-python $ocr --workers 1
~~~

批量输入时用 --image-dir 替代 --images。识别结果、改写日志、导出文件分别位于输出目录的 resolved、result 和 tables 子目录。HTML 保留合并关系，CSV 写入左上角，PNG 标注原图上的框。可用 --no-export 跳过最后三种导出。CPU 为默认后端。此次验证的 Medium 模型使用独立目录中安装的 onnxruntime-directml 1.24.4，在 Windows 下给 run_specialist.py 增加 --directml-dir 并指定该目录，单进程运行两个模型头。实际速度与硬件及后端有关。

## 怎样判定是否改写

1. Small 从原图识别并完成[已有的首轮增强](../table-ocr-enhancement/method.md)。Medium 独立读取相同的原图，两个框各自被对方覆盖至少 62% 且互为最佳匹配时，才比较整框文字。
2. 先将可分割字符投影到原图，取 12 × 16 灰度特征及 14 项形状和上下文特征。小型全连接网络在 57 个类别间判别。数字粘连时另找独立短横。对疑似空格检查孤立墨迹，对缺少的小数点要求同时有字形和行列格式支持。
3. 以训练论文中的词频在两种候选间选择，再利用高频写法修正易混字符、单位指数和撇号。局限是同一写法在不同论文中可能不同，自动改写也可能把正确的直撇号替换成弯撇号。
4. 沿用原项目的结构预测、文字框匹配、局部复识和版面修正。按行列跨度把新结果与此前匹配和局部复识的两个输出对齐。保留已有的空白修正和有冲突的局部读法。若网格意外变化则停止。

## 训练来源和重建

仓库的 [specialist_model](../../specialist_model/) 已包含训练产物。仅重建它们时才需要训练图像和官方训练标注。按[数据准备说明](../千图测试运行说明.md)获取 PubTables-1M 的文件列表和词文件压缩包。图像使用[固定版本的 Train 图像包](https://huggingface.co/datasets/bsmock/pubtables-1m/resolve/35b1c097807e0b07ec5313879b85956b7b3890db/PubTables-1M-Structure_Images_Train.tar.gz)的前 536,870,912 字节（含第 0 至 536,870,911 字节）。程序依次读取完整 JPEG，限制在官方 train_filelist 中，按论文号排除全部 1,000 篇验证论文。训练图像前缀和官方词包的哈希见 [fit.json](../../specialist_model/fit.json)。

以下命令中的 $data 指向包含 PubTables-1M-Structure_Filelists 和 PubTables-1M-Structure_Table_Words.tar.gz 的本地目录，$prefix 指向上面的图像包前缀。使用前面定义的两个解释器。

~~~powershell
$corpus = ".\outputs\glyph-training\corpus"
$fit = ".\outputs\glyph-training\fit"
& $tatr -B -X utf8 specialist_corpus.py --data $data --images $prefix --out $corpus --validation .\docs\cell-ablation\validation-manifest.json --limit 18000
& $ocr -B -X utf8 specialist_extract.py --corpus $corpus --out $fit --workers 3
& $tatr -B -X utf8 specialist_fit.py --out $fit --epochs 16 --threads 3
& $tatr -B -X utf8 specialist_terms.py --corpus $corpus --out $fit
& $tatr -B -X utf8 specialist_style.py --corpus $corpus --out $fit
~~~

以论文号的 SHA-256 前 8 位转整数对 10 取余，余数为零的论文留作内部检查。主分类器用 864,079 个字符训练，独立留出 97,059 个字符，判对 84,179 个。频率统计只取每篇训练论文的一张表。字符检查限于能提取到字形的样本，不能代表整图精度。重新训练后可给识别和评分命令都传入 --model $fit。

另行尝试的[撇号分类器](https://github.com/lux-RT/myTATR/tree/d8ae54c08a107f654ab4a4814c16bf24e0fe3347)用 4,364 个样本训练，内部留出 407 个，判对 304 个。整表全对数由 202 降至 201，提交版本沿用前一步。该尝试的完整代码及评分见链接中的存档。

## 固定验证和复核

沿用[验证名单](../cell-ablation/validation-manifest.json)及[上一版的缓存规则](../table-ocr-enhancement/method.md)。首个命令可复用已完成且校验一致的上一版图片预测目录。双模型程序只读取图像和先前的图片预测。评分程序单独加载参考资料。

~~~powershell
$cache = ".\outputs\validation-1000-seed20261215"
$base = ".\outputs\small-1000"
$out = ".\outputs\specialist-1000"
& $tatr -B -X utf8 run_enhanced_table.py --validation-cache $cache --out $base --ocr-python $ocr --workers 3 --threads 2
& $tatr -B -X utf8 run_specialist.py --base $base --out $out --ocr-python $ocr --workers 3 --no-export
& $tatr -B -X utf8 specialist_score.py --base $base --medium $out --cache $cache --out $out --report "$out\report" --workers 4
& $tatr -B -X utf8 specialist_score.py --verify --report "$out\report"
~~~

若先前已独立完成同一批图片的 Medium 识别，可给预测和评分命令同时传入 --medium 指向该目录。修改输入、模型或代码后，应使用新的输出目录。图像、逐阶段文件和模型均绑定摘要，缺图、重复论文或预测变化会导致校验中止。

仅复核仓库发布的逐表结果时，执行以下命令即可。它核对文件摘要、顺序、配对变化和置信区间，不需要验证集原图。

~~~powershell
& $tatr -B -X utf8 enhancement_report.py --verify .\docs\table-ocr-enhancement
& $tatr -B -X utf8 specialist_score.py --verify
~~~

## 逐表字段

- raw_exact 与 raw_cells 沿用配对统计的命名，指上一版 Small 增强结果。ocr_exact 与 ocr_exact_cells 指最新一版匹配前输出。仅在评分时将文字框按覆盖关系归到参考格，忽略空白后逐格比较，大小写、符号和顺序必须相同。
- previous_exact 和 acc_con 分别记录上一版与本版官方 AccCon。逐表核对 GriTS Con 等于 1 与展开后的文本矩阵完全相同两种判据。strict_table 另查全部逻辑格跨度与原文。
- reference_cells、matched_cells、previous_matched 是非空参考格数及两次命中数。fixed 和 broken 分别记录修对与误改，每格最多匹配一次。区间采用 20,000 次按论文配对的 Bootstrap，种子 20261219，单元格每次重新计算分母。验证集多次用于研发，区间仅描述这一批样本的波动。
- ocr_pool 检查四种匹配前的输出中，每个参考格是否至少有一种完整正确的读法。content_pool 只看网格一致的表，检查增强后初次分配、上一版最终输出、本版最终输出这三种完整单元格字符串的覆盖。
- body_pool 仍要求网格一致，汇集上述七种来源后去掉空白、Unicode 标点和符号，再查每个格的剩余字符能否全部找齐。三项覆盖检查都用到了评分答案，只衡量现有候选能提供的信息，不能作为预测结果，也无法限制其他识别方法。
