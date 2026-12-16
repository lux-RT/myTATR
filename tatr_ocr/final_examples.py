"""Local paired exports for review. Select examples only after scoring every table."""
from collections import Counter, defaultdict
import csv
from html import escape
import json
from pathlib import Path
from shutil import copyfile

from PIL import Image

from run_benchmark import read_json, write_json
from .benchmark import ground_truth
from .cell_metrics import percent
from .final_results import GROUPS, MODES, SCORES


STYLE = """
body{max-width:1140px;margin:35px auto;padding:0 20px 50px;font:16px/1.7 system-ui;color:#172d40}
h1{line-height:1.3;font-size:29px}h2{margin:30px 0 6px;font-size:21px}small,p{color:#405972}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{border-bottom:1px solid #cedae4;padding:8px 12px;text-align:right}
td:first-child,th:first-child{text-align:left}th{background:#eff4f8}a{color:#095d95}
strong{color:#00685d}.scroll{overflow:auto}nav{margin:16px 0}button{font:inherit;cursor:pointer}
.review td{text-align:left;white-space:pre-wrap;min-width:80px;overflow-wrap:anywhere}
tr[data-box]:hover,tr[data-box]:focus{background:#fff1ca;cursor:pointer}
.source{position:relative;width:fit-content;max-width:100%;margin:0 auto}
img{display:block;max-width:100%;max-height:58vh}
#box{position:absolute;border:2px solid #f06a10;background:#ff952447;box-sizing:border-box;pointer-events:none}
"""


def page(title, content):
    return (f'<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{escape(title)}</title><style>{STYLE}</style><body>'
            f'<h1>{escape(title)}</h1>{content}</body></html>')


def table(headers, body, css=""):
    labels = "".join(f"<th>{s}</th>" for s in headers)
    return (f'<div class="scroll"><table class="{css}"><thead><tr>{labels}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def tr(*values):
    return "<tr>" + "".join(f"<td>{value}</td>" for value in values) + "</tr>"


def select_examples(rows):
    """Use manifest order within each stratum. Do not pick by visual appeal."""
    chosen = []
    used = set()

    def take(label, condition):
        eligible = [r for r in rows if r["id"] not in used and condition(r)]
        if eligible:
            row = next((r for r in eligible if 12 <= r["latest"]["cell_scores"]["reference_cells"] <= 100),
                       eligible[0])
            chosen.append((label, row))
            used.add(row["id"])

    for group in ("simple", "complex"):
        take(GROUPS[group] + "整表修对", lambda r: r["category"] == group and r["fixed"] > 0
             and not r["original"]["metrics"]["acc_con"] and r["latest"]["metrics"]["acc_con"])
    for group in ("simple", "complex"):
        take(GROUPS[group] + "部分修对", lambda r: r["category"] == group and r["fixed"] >= 2
             and r["fixed"] > r["broken"] and r["latest"]["cell_scores"]["cell_match"] != 1)
    take("匹配数下降", lambda r: r["fixed"] < r["broken"])
    take("修对与误改并存", lambda r: r["fixed"] and r["broken"])
    take("结构仍有差异", lambda r: not r["latest"]["error"] and r["latest"]["metrics"]["grits_top"] < .95
         and r["latest"]["cell_scores"]["cell_match"] != 1)
    take("结构一致但内容有误", lambda r: r["latest"]["metrics"]["grits_top"] == 1
         and r["latest"]["cell_scores"]["cell_match"] != 1 and not r["fixed"])
    take("运行失败", lambda r: r["original"]["error"] or r["latest"]["error"])
    if not chosen:
        take("导出样例", lambda r: True)
    return chosen


def differences(truth, old, new):
    grids = []
    boxes = {}
    for cells in (truth, old, new):
        grid = defaultdict(list)
        for cell in cells:
            key = (tuple(sorted(cell["row_nums"])), tuple(sorted(cell["column_nums"])))
            boxes.setdefault(key, cell["bbox"])
            value = cell.get("cell_text", cell.get("text"))
            if value:
                grid[key].append(value)
        grids.append(grid)
    for key in sorted(set().union(*grids)):
        expected, a, b = (Counter(g[key]) for g in grids)
        if expected == a == b:
            continue
        gained = ((b & expected) - (a & expected)).total()
        lost = ((a & expected) - (b & expected)).total()
        label = ("修对并误改" if gained and lost else "修对" if gained else "误改" if lost
                 else "额外预测" if not expected else "仍有差异")
        position = ["、".join(str(x+1) for x in axis) for axis in key]
        yield [label, *position, *(json.dumps(g[key], ensure_ascii=False) for g in grids),
               gained, lost, boxes[key]]


REVIEW = """
<script>
const src = document.querySelector('img'), box = document.getElementById('box');
document.querySelectorAll('button[data-src]').forEach(button => {
  button.onclick = () => { src.src = button.dataset.src; };
});
document.querySelectorAll('tr[data-box]').forEach(row => {
  function show() {
    const [x,y,r,b] = row.dataset.box.split(',').map(Number);
    Object.assign(box.style,{left:x+'%',top:y+'%',width:(r-x)+'%',height:(b-y)+'%'});
    box.hidden = false;
  }
  row.onmouseenter = row.onfocus = show;
  row.onclick = () => {show();src.scrollIntoView({block:'center'});};
});
</script>"""


def write_example(folder, title, row, sample, out):
    name = sample["id"]
    folder.mkdir(parents=True, exist_ok=True)
    copyfile(sample["image"], folder / "source.jpg")
    tables = []
    links = []
    for stage, key, label in (("original", "original", "原版"), ("combined", "latest", "最新版")):
        data = read_json(out / stage / (name + ".json"))
        tables.append(data["table"]["cells"] if data["table"] else [])
        files = []
        for suffix in (".json", "_overlay.png", ".html", ".csv"):
            if not data["table"] and suffix in (".html", ".csv"):
                continue
            dst = key + suffix
            copyfile(out / stage / (name + suffix), folder / dst)
            files.append(f'<a href="{dst}">{Path(dst).suffix[1:].upper()}</a>')
        links.append(label + " " + " · ".join(files))
    truth, _ = ground_truth(sample["xml"], read_json(out / "words" / (name + ".json")))
    changes = list(differences(truth, *tables))
    if sum(r[6] for r in changes) != row["fixed"] or sum(r[7] for r in changes) != row["broken"]:
        raise ValueError("Example changes disagree with measured scores")
    headings = ["结果", "行", "列", "标注", "原版", "最新版"]
    with (folder / "differences.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headings + ["修对数", "误改数"])
        writer.writerows(c[:8] for c in changes)
    with Image.open(folder / "source.jpg") as image:
        w, h = image.size
    body = []
    for change in sorted(changes, key=lambda x: -(x[6]+x[7])):
        coords = ",".join(str(100*v/d) for v, d in zip(change[-1], (w, h, w, h), strict=True))
        cells = "".join(f"<td>{escape(item)}</td>" for item in change[:6])
        body.append(f'<tr tabindex="0" data-box="{coords}">{cells}</tr>')
    old, new = (row[m]["cell_scores"] for m in MODES)
    html = f"""<a href="../index.html">全部案例</a> · {escape(name)} · {GROUPS[row["category"]]}
<p>非空标注 {old["reference_cells"]} 格。原版匹配 {old["matched_cells"]} 格，最新版匹配 {new["matched_cells"]} 格。
修对 {row["fixed"]} 格，误改 {row["broken"]} 格。</p>
<nav><button data-src="source.jpg">原图</button> <button data-src="original_overlay.png">原版识别框</button>
<button data-src="latest_overlay.png">最新版识别框</button>　<a href="source.jpg">查看原尺寸</a></nav>
<div class="source"><img alt="表格图片" src="source.jpg"><div id="box" hidden></div></div>
<nav>{"　".join(links)}　<a href="differences.csv">逐格差异 CSV</a></nav>
<p>点击下表任一行定位。行列从 1 开始，按完整跨度对齐。方括号列出该位置的非空文本，
[] 表示没有对应非空格。换行显示为 <code>\\n</code>。额外预测影响精确率。</p>
{table(headings, body, "review")}{REVIEW}"""
    (folder / "index.html").write_text(page(title, html), encoding="utf-8")


def examples(out, records):
    manifest = read_json(out / "manifest.json")
    folder = out / "cases"
    selected = []
    rows = []
    for title, row in select_examples(records):
        sample = manifest["samples"][row["index"]-1]
        name = sample["id"]
        write_example(folder / name, title, row, sample, out)
        old, new = (row[m]["cell_scores"] for m in MODES)
        link = f'<a href="{name}/index.html">{title}</a>'
        rows.append(tr(link, name, old["reference_cells"], old["matched_cells"], new["matched_cells"],
                       row["fixed"], row["broken"]))
        selected.append({"example": title, "id": name, "index": row["index"]})
    write_json(folder / "selection.json", selected)
    content = """<p>每类按抽样名单顺序取一张，优先展示有 12 至 100 个非空标注格的表格。
案例在全部评分后选取，仅用于检查实际效果。点击案例可切换原图与两版识别框，查看差异并下载导出文件。</p>"""
    content += table(["案例", "样本", "标注格", "原版匹配", "最新版匹配", "修对", "误改"], rows)
    (folder / "index.html").write_text(page("识别案例与导出样例", content), encoding="utf-8")
    return selected


def overview(out, summary, selected):
    def delta(value):
        return "—" if value is None else f"{value:+.2f}"
    paired = summary["paired"]["all"]
    original, latest = (summary[k]["all"] for k in MODES)
    metrics = [tr(label, percent(original[k]), percent(latest[k]), delta(paired["delta_pp"][k]),
                  delta(paired["relative_pct"][k])) for k, label in SCORES.items()]
    groups, timings = [], []
    for group, label in GROUPS.items():
        if group not in summary["paired"]:
            continue
        comparison = summary["paired"][group]
        old, new = (summary[k][group] for k in MODES)
        ci = comparison.get("cell_ci95", {}).get("delta_pp")
        bounds = f"{ci[0]:+.2f} 至 {ci[1]:+.2f}" if ci else "—"
        groups.append(tr(label, old["num_tables"], old["reference_cells"], percent(old["cell_match"]),
                         percent(new["cell_match"]), delta(comparison["delta_pp"]["cell_match"]), bounds))
        for key, arm in (("原版", old), ("最新版", new)):
            timings.append(tr(label, key, *(f'{arm["seconds"][k]:.3f}' for k in ("mean","median","p95")),
                              arm["exact_tables"], arm["failures"]))
    html = f"""<p>PubTables-1M 官方 test  ·  {summary["count"]:,} 张表，每篇论文一张  ·  种子 {summary["seed"]}</p>
<p>行列跨度和原始文本完全一致才算匹配。分母为全部非空标注格，合并格计一次。两版共用结构预测和整图 OCR。</p>
<p><strong>原版匹配 {original["matched_cells"]:,} 格，最新版匹配 {latest["matched_cells"]:,} 格。</strong>
修对 {paired["fixed"]:,} 格，误改 {paired["broken"]:,} 格，净变化 {paired["net"]:+,} 格。</p>
<nav><a href="cases/index.html">查看 {len(selected)} 个案例及导出文件</a>　<a href="metrics.csv">逐表评分 CSV</a>　
<a href="summary.json">汇总统计</a>　<a href="config.json">推理配置</a>　<a href="manifest.json">抽样名单</a></nav>
<h2>整体指标</h2>{table(["指标","原版","最新版","变化（百分点）","相对变化（%）"], metrics)}
<h2>非空单元格完全匹配率</h2>{table(["分组","表数","非空标注格","原版","最新版","变化（百分点）","差值 95% 区间（百分点）"], groups)}
<p>复杂表含跨行或跨列的标注格。按来源论文配对重采样 20,000 次，计算匹配率差的百分位区间。</p>
<h2>耗时与整表结果</h2>{table(["分组","版本","平均秒/张","中位秒/张","P95 秒/张","整表全对","运行失败"], timings)}
<p>逐图累计各推理与融合步骤用时。两边均计入共享步骤，排除模型加载、评分、导出和绘图。
多任务并行，时间受机器负载影响。运行失败计零分。</p>"""
    (out / "测试结果.html").write_text(page("原版与最新版配对测试", html), encoding="utf-8")
