"""Explain final AccCon outcomes after inference, keeping the scoring rules intact."""
from .preprocessing_metrics import compact, symbols


def _key(cell):
    return tuple(sorted(cell["row_nums"])), tuple(sorted(cell["column_nums"]))


def _shape(cells):
    if not cells:
        return (0, 0)
    return tuple(1+max(max(c[k]) for c in cells) for k in ("row_nums", "column_nums"))


def _body(text):
    return "".join(ch for ch in compact(text) if not symbols(ch))


def _short_one_symbol(expected, actual):
    """Exactly one missing code point, no other edit, including whitespace."""
    if len(expected) != len(actual)+1:
        return False
    i = next((i for i, ch in enumerate(actual) if ch != expected[i]), len(actual))
    return bool(symbols(expected[i])) and expected[i+1:] == actual[i:]


def diagnose(truth, predicted, acc_con):
    """Count logical cells only when the entire layout (including empties) agrees.

    AccCon compares expanded text grids, so it can pass despite different spans.
    A diagnostic category describes observable differences, not causal attribution.
    """
    gold = sorted(truth, key=_key)
    guess = sorted(predicted, key=_key)
    layout = list(map(_key, gold)) == list(map(_key, guess))
    different = []
    if layout:
        different = [(a["cell_text"], b["text"]) for a, b in zip(gold, guess, strict=True)
                     if a["cell_text"] != b["text"]]
    if acc_con:
        kind = "exact"
    elif _shape(gold) != _shape(guess):
        kind = "shape"
    elif not layout:
        kind = "spans"
    elif all(compact(x) == compact(y) for x, y in different):
        kind = "whitespace"
    elif all(_body(x) == _body(y) for x, y in different):
        kind = "symbols"
    else:
        kind = "other"
    return {
        "result_kind": kind,
        "same_layout": int(layout),
        "strict_table": int(layout and not different),
        "one_cell_off": int(len(different) == 1),
        "one_symbol_short": int(len(different) == 1 and _short_one_symbol(*different[0])),
    }
