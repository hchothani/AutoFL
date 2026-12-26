"""Continual-learning and context-quality metrics (definitions: METRICS.md).

AccuracyMatrix  R[i][k] = accuracy on true context k's test data, evaluated at the end of phase i.
    The schedule gives the true context of each phase (default: phase i = context i, and the
    definitions reduce to the standard ones).
    seen(i)       contexts trained in phases 0..i
    acc_i         = mean over k in seen(i) of R[i][k]                                     (ACC)
    bwt_i         = mean over k in seen(i), k != schedule[i], of R[i][k] - R[last(k)][k]   (BWT,
                    Lopez-Paz & Ranzato 2017), last(k) = the latest phase before i that trained k
    forgetting_i  = mean over the same k of max_{first(k) <= l < i} R[l][k] - R[i][k]
                    (Chaudhry et al. 2018), first(k) = the first phase that trained k
    The context being trained in phase i is left out of BWT / forgetting (it was just learned).

context_quality(counts)  from the (context, true context) -> training uploads counts
    purity          share of uploads that belong to their context's dominant true context
    nmi             normalised mutual information between upload context and true context
                    (arithmetic-mean normalisation, as scikit-learn's default)
    per_phase_mean  mean number of contexts a true context's uploads were spread over

reuse_rate(uploads)  recurring contexts: share of uploads of a returning true context that went to a
    context which already held that true context's uploads from an earlier phase
"""

from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


class AccuracyMatrix:
    def __init__(self, schedule: Union[int, Sequence[int]]):
        self.schedule = list(range(schedule)) if isinstance(schedule, int) else [int(c) for c in schedule]
        self.num_contexts = max(self.schedule) + 1
        self.rows: Dict[int, List[float]] = {}

    def record(self, phase: int, context_accs: List[float]) -> Dict[str, float]:
        """Row `phase` (end of that phase; accuracies per true context); returns the metrics after it."""
        self.rows[phase] = [float(a) for a in context_accs]
        return self.metrics(phase)

    def metrics(self, i: Optional[int] = None) -> Dict[str, float]:
        if not self.rows:
            return {}
        i = max(self.rows) if i is None else i
        R, sched = self.rows, self.schedule
        seen = sorted(set(sched[: i + 1]))
        out = {"acc": float(np.mean([R[i][k] for k in seen]))}
        bwt, forg = [], []
        for k in seen:
            if k == sched[i]:
                continue
            trained = [l for l in range(i) if sched[l] == k and l in R]
            if not trained:
                continue
            bwt.append(R[i][k] - R[max(trained)][k])
            forg.append(max(R[l][k] for l in range(min(trained), i) if l in R) - R[i][k])
        if bwt:
            out["bwt"] = float(np.mean(bwt))
            out["forgetting"] = float(np.mean(forg))
        return out

    def table(self) -> List[List[float]]:
        """[[after_phase, acc on context 0, ..., acc on context K-1], ...] in phase order."""
        return [[i] + self.rows[i] for i in sorted(self.rows)]


def reuse_rate(uploads: Sequence[Tuple[int, int, int]]) -> Optional[float]:
    """uploads: (phase, true context, context) of every training upload. None if nothing recurred."""
    by_phase: Dict[Tuple[int, int], set] = {}
    for p, t, c in uploads:
        by_phase.setdefault((t, p), set()).add(c)
    hits = total = 0
    for p, t, c in uploads:
        earlier = set().union(*[cs for (tt, pp), cs in by_phase.items() if tt == t and pp < p])
        if earlier:
            total += 1
            hits += int(c in earlier)
    return hits / total if total else None


def context_quality(counts: Dict[Tuple[int, int], int]) -> Dict[str, float]:
    """counts: (context, true context) -> training uploads."""
    counts = {k: n for k, n in counts.items() if n > 0}
    if not counts:
        return {}
    contexts = sorted({c for c, _ in counts})
    phases = sorted({p for _, p in counts})
    M = np.zeros((len(contexts), len(phases)))
    for (c, p), n in counts.items():
        M[contexts.index(c), phases.index(p)] = n
    N = M.sum()
    purity = M.max(axis=1).sum() / N
    per_phase = (M > 0).sum(axis=0).mean()

    pc, pp, pj = M.sum(1) / N, M.sum(0) / N, M / N

    def entropy(p):
        p = p[p > 0]
        return float(-(p * np.log(p)).sum())

    hc, hp = entropy(pc), entropy(pp)
    nz = pj > 0
    mi = float((pj[nz] * np.log(pj[nz] / np.outer(pc, pp)[nz])).sum())
    if hc == 0.0 and hp == 0.0:
        nmi = 1.0     # one context, one phase: a perfect (trivial) match
    elif hc == 0.0 or hp == 0.0:
        nmi = 0.0     # one side carries no information about the other
    else:
        nmi = mi / ((hc + hp) / 2.0)
    return {"purity": float(purity), "nmi": float(min(max(nmi, 0.0), 1.0)), "per_phase_mean": float(per_phase)}


def dominant_context(counts: Dict[Tuple[int, int], int], phase: int) -> Optional[int]:
    """The context holding most of true context `phase`'s training uploads (lowest id on ties); None if none."""
    cands = [(n, -c) for (c, p), n in counts.items() if p == phase and n > 0]
    return -max(cands)[1] if cands else None
