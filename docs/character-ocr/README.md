# 双尺度字符识别与误改保护

2026 年 12 月 15 日 · [上版单元格二次识别](../cell-ocr/README.md) · [原千图逐表评分](regression/metrics.csv) · [新增全对图片编号](regression/audit.json)

原 1,000 张测试图中，整表内容完全一致的表从 **125 张增至 136 张**，提高 **1.10 个百分点**。原本全对的 125 张均保留。新增全对的 11 张里，8 张修正了空格，3 张修正了区间横线。数字与字母纠错仍有局限。

## 从原图运行

在已有项目环境中执行下列命令。省略 `--images` 会使用项目自带的十张图片。

```powershell
.\run.bat --character-ocr --threads 2 --images "D:\tables\example.jpg"
```

这会自动启用 `--cell-ocr` 及其默认后处理。原入口和 `--cell-ocr` 仍可单独运行。最终 JSON、CSV 和 HTML 位于输出根目录，`before-character/` 保存上版预测。先打开 `character-candidates/review.html` 核对数字与符号，页面嵌入了单元格原图，支持按图片名、内容和修改类别筛选。普通识别无需标注。

## 同一批图片的四组结果

| 方案 | 原测试集全对数 | 整表准确率 AccCon | GriTS Con | 新验证集全对数 |
|---|---:|---:|---:|---:|
| 上版 `baseline` | 125/1,000 | 12.50% | 94.7173% | 23/200 |
| 仅复查上版改写 `guard` | 125/1,000 | 12.50% | 94.7195% | 23/200 |
| 保护、像素检查与双尺度逐帧首选 `greedy` | 132/1,000 | 13.20% | 94.7960% | 24/200 |
| 再保留多候选 `beam` | **136/1,000** | **13.60%** | **94.8278%** | **24/200** |

AccCon 要求整张表的文字网格精确一致，保留空格、标点、大小写和数字。GriTS Con 衡量内容相似度。原千图中 218 张相似度提高，34 张降低，748 张不变。四组使用相同的行列跨度和坐标，GriTS Top 为 98.0949%，GriTS Loc 为 73.0343%。评测复用上一版推理缓存，对每张图重建参考网格并核对全对状态，内容有变化时重新调用官方 GriTS Con。每张图新增处理平均约 0.76 秒，含双尺度识别、像素检查和融合，不含模型加载及评分。本机 CPU 同时执行了其他任务。

新验证集从 94,959 张验证图中抽 200 张，使用种子 602。抽样只依据名单中的论文编号筛选种子，200 篇论文互不重复，和原验证、测试各 1,000 张合计的 1,974 篇论文均无重叠。规则先在原验证集的前 200 张图开发，这组从 32 张全对升到 36 张。锁定规则后评估原测试集和新验证集。推理只使用图像和预测，XML 及官方文字在打分和事后分析时读取。

原测试名单曾用于历史错误分析，适合版本回归。按论文配对重采样 2,000 次，原千图 AccCon 增量的 95% 区间约为 +0.50 至 +1.80 个百分点。独立验证集为 **11.50% → 12.00%**，增量区间为 **0 至 +1.50 个百分点**。独立验证只新增 1 张，尚不足以认定存在稳定的大幅提升。

## 改对和改错了什么

原千图中复识 14,930 个单元格，最终修改 255 张表的 713 格。815 张表可以按行列跨度逐格对齐，涉及 599 处改写。其余 114 处位于结构无法一一对应的表里，保留整表评分，跳过单格对错判断。

| 修改原因 | 改对 | 原本正确却改错 | 改后仍错 |
|---|---:|---:|---:|
| 空格与运算符间距 | 278 | 7 | 54 |
| 区间线或撇号 | 148 | 0 | 13 |
| 括号 | 12 | 0 | 10 |
| 小数点与小数分隔符 | 27 | 9 | 1 |
| 撤销上版改写 | 6 | 19 | 15 |
| 合计 | **471** | **35** | **93** |

保护规则有时会撤销正确的空格。第 476 张表的三处 `60` 被误读为 `6.0`，说明同列格式和低位墨迹也可能误导判断。新验证集有 157 张表可逐格比对，修对 122 格，改错 2 格，另有 10 格修改后仍错。数值用于统计前应查阅原图。

只看上版累计相差 1 至 3 个字符的 [163 张表](regression/coverage.csv)，有 13 张的编辑距离变小、148 张不变、2 张变大。5 张恢复全对，编号为 472、761、873、954 和 996。距离按单元格计算 Unicode 字符的插入、删除和替换次数，再对全表求和。

| 候选覆盖情况 | 张数 |
|---|---:|
| 所有错格都能在原始识别、局部识别或双尺度候选中找到参考文字 | 69 |
| 至少一个错格缺少正确候选且没有进入双尺度复识 | 36 |
| 其余表中至少有一个错格已复识，仍缺正确候选 | 58 |

69 张中只有 5 张最终全对。候选里可能同时存在多个合理读法，评分才知道哪个正确。覆盖统计不包括按像素和同表样式组合出的新文本。下一步值得研究如何在不增加数字误改的前提下利用这些备选读法。

## 实现与保护边界

1. [选择与增强](../../tatr_ocr/multiscale.py)依据已有分歧、置信度、表头和数字格式排序，每张表最多复识 16 格。裁出文字行，分别进行横向加宽的三倍锐化和四倍对比度增强加留白，使归一至 48 像素高后仍有尺度差异。
2. [字符解码](../../tatr_ocr/character_ctc.py)沿用 PP-OCRv6 small 的 ONNX 权重。每个不确定时间步最多保留三个符号，CTC 前缀搜索区分空白与连续重复字符，每行最多六条路径。路径权重只表示保留候选内的相对质量。融合支持不等同于识别置信度，新合成文本的 `ocr_confidence` 留空。
3. [候选融合](../../tatr_ocr/character_fusion.py)冻结上版上下文，复查大小写、比较符、数字后缀等变化。比较备选字形、匹配括号和反复出现的运算符间距。对已有数字串限制增删和替换数字，另用[原图灰度](../../tatr_ocr/character_marks.py)检查疑似漏点。每次变更在 `character_review` 中记录旧值、原因和视图支持度。保护规则仍可能误判。

## 复现与核验

| 图片组 | 配置 | 四组逐表评分 | 汇总 | 核验与全对变化 | 候选覆盖 |
|---|---|---|---|---|---|
| 开发 200 张 | [配置](development/config.json) | [CSV](development/metrics.csv) | [汇总](development/summary.json) | [核验](development/audit.json) | [CSV](development/coverage.csv) |
| 原测试 1,000 张 | [配置](regression/config.json) | [CSV](regression/metrics.csv) | [汇总](regression/summary.json) | [核验](regression/audit.json) | [CSV](regression/coverage.csv) |
| 独立验证 200 张 | [配置](holdout/config.json) | [CSV](holdout/metrics.csv) | [汇总](holdout/summary.json) | [核验](holdout/audit.json) | [CSV](holdout/coverage.csv) |

先按[上版说明](../cell-ocr/README.md)准备 `cell-final-test` 和 `cell-final-val`。按本机安装位置设置解释器。独立验证集使用单独的缓存目录。

```powershell
$tatr = ".\.venv-tatr\Scripts\python.exe"
$ocr = ".\.venv-ocr-v6\Scripts\python.exe"
$hold = "outputs/char-holdout-200-seed602"
& $tatr run_benchmark.py study --split val --seed 602 --count 200 --out $hold --results outputs/char-holdout-ablation --threads 3
& $ocr cell_ocr.py --manifest "$hold/manifest.json" --tables outputs/char-holdout-ablation/combined --out outputs/char-holdout-local --threads 3
& $tatr run_cell_benchmark.py --cache $hold --baseline outputs/char-holdout-ablation --candidates outputs/char-holdout-local --results outputs/char-holdout-base

function Invoke-CharacterComparison($Cache, $Baseline, $Group, $Count) {
    $candidates = "outputs/char-$Group-candidates"
    $results = "outputs/char-final-$Group"
    & $ocr character_ocr.py --manifest "$Cache/manifest.json" --tables "$Baseline/combined" --out $candidates --threads 2 --count $Count
    if ($LASTEXITCODE) { throw "Character OCR failed" }
    & $tatr run_character_benchmark.py --cache $Cache --baseline $Baseline --candidates $candidates --results $results
    if ($LASTEXITCODE) { throw "Benchmark failed" }
    & $tatr audit_character_coverage.py --cache $Cache --results $results --candidates $candidates
    & $tatr review_character_changes.py --cache $Cache --results $results
}
Invoke-CharacterComparison outputs/val-1000-seed42 outputs/cell-final-val dev 200
Invoke-CharacterComparison outputs/benchmark-1000-seed42 outputs/cell-final-test test 1000
Invoke-CharacterComparison $hold outputs/char-holdout-base holdout 200
& $tatr -X utf8 -m unittest discover -s tests
```

`review.html` 位于各评测输出目录，含原图裁剪、改写前后文本、可对齐的标注和状态筛选。该文件只在本地生成。仓库归档评分、方法和配置，不上传论文图片、模型权重或本地缓存。
