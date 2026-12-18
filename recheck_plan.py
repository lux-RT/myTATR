"""Select useful changes globally and again excluding each fifth of the papers."""

def fold(index):
    return (index-1) % 5


def choose(rows):
    """Input is in public manifest order. Compare exact tables first, then matched cells."""
    def selected(skip=None):
        totals = {k: [0, 0] for k in "ABCDEF"}
        for i, scores in enumerate(rows, 1):
            if fold(i) == skip:
                continue
            for k in totals:
                for j in range(2):
                    totals[k][j] += scores[k][j]
        return "".join(k for k in "BCDEF" if totals[k] > totals["A"])

    return {"full": selected(), "folds": [selected(i) for i in range(5)]}
