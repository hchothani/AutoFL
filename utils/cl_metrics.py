"""Continual-learning and context-quality metrics (definitions: METRICS.md).

AccuracyMatrix  R[i][j] = accuracy on phase j's test data, evaluated at the end of phase i.
    acc_i         = mean_{j <= i} R[i][j]                                  (average accuracy)
    bwt_i         = mean_{j < i} (R[i][j] - R[j][j])                        (Lopez-Paz & Ranzato 2017)
    forgetting_i  = mean_{j < i} (max_{j <= l < i} R[l][j] - R[i][j])       (Chaudhry et al. 2018)

context_quality(counts)  from the (context, phase) -> training uploads counts
    purity          share of uploads that belong to their context's dominant phase
    nmi             normalised mutual information between upload context and upload phase
                    (arithmetic-mean normalisation, as scikit-learn's default)
    per_phase_mean  mean number of contexts a phase's uploads were spread over
"""

from typing import Dict, List, Optional, Tuple

import numpy as np


class AccuracyMatrix:
    def __init__(self, num_phases: int):
        self.num_phases = num_phases
        self.rows: Dict[int, List[float]] = {}

    def record(self, phase: int, phase_accs: List[float]) -> Dict[str, float]:
        """Row `phase` (end of that phase); returns the metrics after it."""
        self.rows[phase] = [float(a) for a in phase_accs]
        return self.metrics(phase)

    def metrics(self, i: Optional[int] = None) -> Dict[str, float]:
        if not self.rows:
            return {}
        i = max(self.rows) if i is None else i
        R = self.rows
        out = {"acc": float(np.mean([R[i][j] for j in range(i + 1)]))}
        past = [j for j in range(i) if j in R]
        if past:
            out["bwt"] = float(np.mean([R[i][j] - R[j][j] for j in past]))
            out["forgetting"] = float(np.mean(
                [max(R[l][j] for l in range(j, i) if l in R) - R[i][j] for j in past]))
        return out

    def table(self) -> List[List[float]]:
        """[[after_phase, acc on phase 0, ..., acc on phase P-1], ...] in phase order."""
        return [[i] + self.rows[i] for i in sorted(self.rows)]


def context_quality(counts: Dict[Tuple[int, int], int]) -> Dict[str, float]:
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
    """The context holding most of `phase`'s training uploads (lowest id on ties); None if none."""
    cands = [(n, -c) for (c, p), n in counts.items() if p == phase and n > 0]
    return -max(cands)[1] if cands else None
