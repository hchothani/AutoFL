"""LoRA-aware mixing of adapter weights (adapters.lora.aggregation).

    factors   every array, lora_A and lora_B included, is mixed element-wise:
              (1-w)*old + w*new. For a LoRA pair this mixes the factors, not the update they
              represent: (1-w)B0 + wB1 times (1-w)A0 + wA1 != (1-w)B0A0 + wB1A1.
    product   the low-rank update dW = B@A is mixed, (1-w)B0A0 + wB1A1, and re-factored to rank r
              (best rank-r approximation, sqrt of the singular values on each factor). Everything
              that is not a LoRA pair (head, norm layers) is still mixed element-wise.

The mixed update has rank <= 2r, so the SVD is done on a 2r x 2r core after two thin QRs: exact,
and cheap even for wide convolutions.
"""

from typing import List, Sequence, Tuple

import numpy as np


def lora_pairs(keys: Sequence[str]) -> List[Tuple[int, int]]:
    """[(idx_A, idx_B)] positions (within `keys`) of matching lora_A / lora_B weights."""
    pos = {k: i for i, k in enumerate(keys)}
    pairs = []
    for k, i in pos.items():
        if "lora_A" in k:
            kb = k.replace("lora_A", "lora_B")
            if kb in pos:
                pairs.append((i, pos[kb]))
    return pairs


def mix_lora_product(old: List[np.ndarray], new: List[np.ndarray], w: float,
                     pairs: List[Tuple[int, int]]) -> List[np.ndarray]:
    """(1-w)*old + w*new for every floating array, except LoRA pairs, whose product is mixed and
    re-factored to the same rank. Non-floating arrays (counters) take the new value."""
    out = [((1 - w) * o + w * n).astype(o.dtype) if np.issubdtype(o.dtype, np.floating) else n
           for o, n in zip(old, new)]
    for ia, ib in pairs:
        A0, B0, A1, B1 = old[ia], old[ib], new[ia], new[ib]
        r = A0.shape[0]
        a_shape, b_shape = A0.shape, B0.shape
        # dW = Bc @ Ac with Bc = [(1-w)B0, wB1] (m x 2r), Ac = [A0; A1] (2r x n)
        Bc = np.concatenate([(1 - w) * B0.reshape(b_shape[0], r), w * B1.reshape(b_shape[0], r)], axis=1).astype(np.float64)
        Ac = np.concatenate([A0.reshape(r, -1), A1.reshape(r, -1)], axis=0).astype(np.float64)
        qb, rb = np.linalg.qr(Bc)
        qa, ra = np.linalg.qr(Ac.T)
        u, s, vt = np.linalg.svd(rb @ ra.T)
        # a layer narrower than r (e.g. a head with fewer classes than r) has fewer than r
        # components: keep them and pad the factors with zeros (same product, same rank)
        k = min(r, s.size)
        sq = np.sqrt(s[:k])
        Bn = np.zeros((b_shape[0], r)); Bn[:, :k] = (qb @ u[:, :k]) * sq
        An = np.zeros((r, Ac.shape[1])); An[:k] = sq[:, None] * (vt[:k] @ qa.T)
        out[ib] = Bn.reshape(b_shape).astype(B0.dtype)
        out[ia] = An.reshape(a_shape).astype(A0.dtype)
    return out
