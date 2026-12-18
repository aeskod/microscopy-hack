"""Resolve network disagreement by refining the first three Probe fits."""


def refine_disagreement(search, measured, triple, vote_names):
    """Return refits in Probe order, or None if all six support the first fit.

    Networks only trigger the check. For a tie in refined score the earlier
    Probe candidate wins, as in max(refits, key=lambda fit: fit.score).
    """
    if len(triple) != 3 or len({c.name for c in triple}) != 3 or len(vote_names) != 6:
        raise ValueError("Expected three distinct Probe candidates and six votes")
    if all(name == triple[0].name for name in vote_names):
        return None
    return tuple(search.refine_gate(measured, c) for c in triple)
