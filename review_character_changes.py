"""Build an offline visual diff. Only the benchmark entry point reads labels."""
import argparse
from base64 import b64encode
from collections import Counter
from html import escape
from io import BytesIO
from math import ceil, floor
from pathlib import Path

from PIL import Image, ImageOps

from run_benchmark import read_json, sha


REASONS = {"spacing": "空格", "operator_style": "运算符间距", "typography": "区间线或撇号",
           "bracket": "括号", "paired_closer": "末尾括号", "extra_mark": "多余标点",
           "guard": "撤销上次修改", "letter": "字母", "point_pixels": "小数点",
           "decimal_separator": "小数分隔符", "digit_fill": "补数字",
           "split": "拆分跨格文字", "recover": "归还邻格文字", "gap": "原图间距", "wrap": "合并换行"}
STATUS = {"broken": "原本正确", "fixed": "已修正", "still_wrong": "仍有差异",
          "unaligned": "结构未对齐", "review": "待核对"}
NUMERIC = {"point_pixels", "decimal_separator", "digit_fill"}


def _span(cell):
    return tuple(sorted(cell["row_nums"])), tuple(sorted(cell["column_nums"]))


def _crop(image, box):
    x, y, right, bottom = box
    left, top = max(0, floor(x)), max(0, floor(y))
    right, bottom = min(image.width, ceil(right)), min(image.height, ceil(bottom))
    if left >= right or top >= bottom:
        return "无有效裁剪"
    patch = image.crop((left, top, right, bottom))
    patch.thumbnail((600, 180))
    buf = BytesIO()
    patch.save(buf, format="PNG")
    data = b64encode(buf.getvalue()).decode("ascii")
    return f'<img alt="单元格原图" src="data:image/png;base64,{data}" width="{min(260, patch.width*3)}">'


def changes(path, name, table, targets=None, *, benchmark=False, gained=False, layout=False):
    """Extract original pixels even for a rollback outside the OCR crop budget."""
    field = "layout_review" if layout else "character_review"
    edited = [c for c in table["cells"] if field in c]
    if not edited:
        return
    with Image.open(path) as raw:
        image = ImageOps.exif_transpose(raw).convert("L")
    for cell in edited:
        review = cell[field]
        old, new, reason = review["before"], cell["text"], review["reason"]
        span = _span(cell)
        target = targets[span] if targets is not None else None
        status = "unaligned" if benchmark else "review"
        if target is not None:
            status = "fixed" if new == target else "broken" if old == target else "still_wrong"
        coord = " · ".join(f"{key}{numbers[0]+1}" + (f"–{numbers[-1]+1}" if len(numbers) > 1 else "")
                           for key, numbers in zip("RC", span, strict=True))
        tags = [status]
        if reason in NUMERIC:
            tags.append("number")
        if layout:
            tags.append("cross" if reason in ("split", "recover") else "space")
        if gained:
            tags.append("gained")
        label = " · ".join([STATUS[status]] + (["新增全对"] if gained else []))
        text = [old, new] + ([target] if benchmark else [])
        values = "".join("<td>" + ("—" if s is None else escape(s) if s else "（空）") + "</td>" for s in text)
        row = (f'<tr data-tags="{" ".join(tags)}"><td>{escape(name)}<small>{coord}</small></td>'
               f'<td>{_crop(image, cell["bbox"])}</td>{values}<td>{REASONS[reason]}'
               f'<small class="{status}">{label}</small></td></tr>')
        yield tags, row


def write_review(path, rows, *, benchmark=False, layout=False):
    counts = Counter()
    body = []
    for tags, row in rows:
        counts.update(tags)
        body.append(row)
    choices = {"all": "全部修改", "number": "数字改写", "cross": "跨格分配", "space": "文字间距",
               "gained": "新增全对表", **STATUS}
    counts["all"] = len(body)
    options = "".join(f'<option value="{k}">{title} · {counts[k]}</option>'
                      for k, title in choices.items() if k == "all" or counts[k])
    reference = "<th>标注</th>" if benchmark else ""
    note = ("只有预测与标注的行列跨度完全一致时才逐格判断对错。破折号表示无法对齐。"
            if benchmark else "请优先核对数字和符号。原值保存在 before-character 目录中。")
    if layout and not benchmark:
        note = "原表保存在 before-layout 目录中，可对照原图核对跨列与空格。"
    title = "文字分配与间距复核" if layout else "字符修改复核"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>""" + title + """</title><style>
body{color:#182f43;font:15px/1.6 system-ui,sans-serif;margin:0;padding:24px 4vw;background:#f7f9fa}
h1{font-size:26px;margin:0}p,small{color:#50687c}small{display:block;margin-top:5px}
section{overflow:auto;max-height:73vh;border:1px solid #d6e0e4;background:white}
table{width:100%;border-collapse:collapse;text-align:left;min-width:950px}
td,th{padding:12px 15px;border-bottom:1px solid #e0e7ea;overflow-wrap:anywhere}
td{white-space:pre-wrap;max-width:260px;font-variant-numeric:tabular-nums}
th{position:sticky;top:0;background:#1e3c52;color:white}
td:first-child{width:175px;font-size:13px}td:last-child{min-width:114px}
td:nth-child(2){min-width:150px;text-align:center}img{max-width:100%;vertical-align:middle}
tr:hover{background:#f0f6f7}.broken{color:#b52c18;font-weight:bold}.fixed{color:#08735e}
input,select{padding:8px;margin:0 12px 14px 0;border:1px solid #94aab6;border-radius:5px;font:inherit}
</style><main><h1>""" + title + "</h1>" +
                    f'<p>共 {len(body)} 处改动，计数单位为单元格。{note}</p>'
                    f'<select id="filter" aria-label="筛选修改">{options}</select>'
                    '<input type="search" id="find" aria-label="查找" placeholder="查找图片编号或文字">'
                    f'<output id="total">{len(body)} 项</output><section><table><thead><tr>'
                    f'<th>表格与位置</th><th>原图裁剪</th><th>上一版</th><th>本次结果</th>{reference}'
                    '<th>原因与状态</th></tr></thead><tbody>' + "".join(body) +
                    """</tbody></table></section></main><script>
const pick=document.querySelector('#filter'), query=document.querySelector('#find');
const rows=Array.from(document.querySelectorAll('tbody tr'));
function filterRows(){
  let count=0;
  for (const r of rows) {
    r.hidden=(pick.value!=='all' && !r.dataset.tags.split(' ').includes(pick.value)) ||
             !r.textContent.toLowerCase().includes(query.value.trim().toLowerCase());
    if(!r.hidden) count++;
  }
  document.querySelector('#total').textContent=count+' 项';
}
pick.onchange=query.oninput=filterRows;
</script></html>""", encoding="utf-8")
    return counts


def benchmark_rows(cache, results):
    from tatr_ocr.benchmark import check_config, ground_truth

    config = read_json(results / "config.json")
    manifest = cache / "manifest.json"
    layout = "combined" in config["arms"]
    arm, audit = ("combined", "layout_refinement") if layout else ("beam", "character_ocr")
    check_config(sha(manifest), config.get("character", config)["manifest_sha256"])
    for sample in read_json(manifest)["samples"][:config["count"]]:
        name = sample["id"]
        filename = name + ".json"
        record = read_json(results / "records" / filename)
        if not record["changed"][arm]:
            continue
        saved = read_json(results / "combined" / filename)
        table = saved["table"]
        check_config([saved["id"], record["id"], table[audit]], [name, name, record["audit"]])
        check_config(sha(sample["image"]), sample["image_sha256"] if layout else record["input_sha256"][4])
        targets = None
        if record["cell_changes"] is not None and record.get("diagnosis") != "structure":
            words = cache / "words" / filename
            check_config([sha(words), sha(sample["xml"])], [record["input_sha256"][2], sample["xml_sha256"]])
            truth, _ = ground_truth(sample["xml"], read_json(words))
            targets = {_span(c): c["cell_text"] for c in truth}
        scores = record["scores"]
        gained = scores[arm]["acc_con"] > scores["baseline"]["acc_con"]
        yield from changes(sample["image"], f'#{sample["index"]}  {name}', table, targets,
                           benchmark=True, gained=gained, layout=layout)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    summary = read_json(args.results / "summary.json")
    file = args.results / "review.html"
    layout = "combined" in summary["all"]
    counts = write_review(file, benchmark_rows(args.cache, args.results), benchmark=True, layout=layout)
    prefix = "" if layout else "beam_"
    expected = sum(summary["decisions"].values()) if layout else summary["changed_cells"]
    if (counts["all"] != expected or any(
            counts[k] != summary["cell_changes"].get(prefix + k, 0) for k in ("fixed", "broken", "still_wrong"))):
        raise ValueError("Review totals disagree with evaluation")
    print(file, counts)
