# myTATR 表格识别

使用 TATR 和 PP-OCRv6 small，从裁剪好的表格图片中提取行列、合并单元格和文字，导出 HTML、CSV、JSON 和识别框图。

## 测试结果

在 PubTables-1M 测试集固定抽取的 1,000 张图上（随机种子 42），原版 OCR 整表全对 **73 张（7.30%）**，改进版 **139 张（13.90%）**。整表准确率按内容严格匹配，空格和换行也计入。[逐表结果与评测说明](docs/千图测试运行说明.md)

## 运行

在项目根目录打开 PowerShell，按需运行其中一条命令。识别自己的表格时，把单图命令中引号内的路径换成你的图片路径。

| 目的 | 命令 |
|---|---|
| 用改进版识别自带的 10 张图 | `.\run.bat --layout-refine --threads 2` |
| 用改进版识别单张图 | `.\run.bat --layout-refine --threads 2 --images ".\sample_images\01_small_PMC1156949_table_0.jpg"` |
| **用改进版评测原来的 1,000 张图** | `.\run_benchmark.bat --layout-refine --threads 2` |
| 对比官方基线与原版 OCR | `.\run_benchmark.bat` |

`--layout-refine` 自动启用四项后处理、单元格复识别、字符级多候选识别和版面修正。结果保存在 `outputs/`，千图报告打开 `outputs/benchmark-时间/测试结果.html`。

## 首次安装

已有可用环境可跳过。新电脑推荐 Windows x64 和 Python 3.12，联网依次执行以下命令。

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
& '.\.venv-tatr\Scripts\python.exe' prepare_model.py
.\run.bat
```

仓库自带 10 张示例图。千图评测需另行[准备 PubTables-1M 数据](docs/千图测试运行说明.md)。[第三方许可](third_party/README.md) · [样本许可](sample_images/DATA_LICENSE.txt)
