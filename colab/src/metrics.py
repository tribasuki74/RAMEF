"""Reference-aligned spatial plausibility metrics (FEF proxy and RAME-F).

FEF proxy (per threshold t): B = E >= t, TP = |B & M|, FP = |B \\ M|, FN = |M \\ B|.
    A   = cos(E, M)                                   (alignment)
    C   = TP / (TP + FN)                              (coverage / recall)
    P   = TP / (TP + FP), 0 if B empty                (precision / selectivity)
    k   = number of 8-connected components of B & M, areas a_1..a_k
    K0  = (max(a_i) / (sum(a_i) + eps)) / (1 + ln k) for TP > 0, else 0   (coherence)
    FEF = (A * C * P * K0) ** (1/4)

RAME-F: soft coverage Cs = sum(E*M)/sum(M); soft suppression Ps = sum(E*M)/sum(E);
    Kms = mean over t = 0.05..0.95 of (1/J) sum_j (largest highlighted fragment
          in reference region R_j / highlighted area in R_j);
    0.5*mean(A, Cs, Ps, Kms) + 0.5*geometric_mean(A, Cs, Ps, Kms).

These measure spatial agreement against a reference mask; they make no claim
about causal faithfulness or legal admissibility.
"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import label, zoom

CONN = np.ones((3, 3), int)
EPS = 1e-12


def as_binary(mask: np.ndarray) -> np.ndarray:
    """Coerce a mask to bool. Accepts 0/1, 0/255, 0/True encodings."""
    m = np.asarray(mask)
    if m.dtype == bool:
        return m
    return m > (127 if m.max() > 1.5 else 0.5)


def normalize(a: np.ndarray, variant: str = "positive") -> np.ndarray | None:
    """Normalize an attribution map to [0, 1].

    variant: 'positive' (ReLU), 'negative' (ReLU(-x)), 'absolute' (|x|).
    Returns None for a constant (flat) map.
    """
    if variant == "negative":
        a = np.maximum(-a, 0)
    elif variant == "absolute":
        a = np.abs(a)
    else:
        a = np.maximum(a, 0)
    if np.ptp(a) < 1e-12:
        return None
    return (a - a.min()) / np.ptp(a)


def fef_components(a: np.ndarray, m: np.ndarray, t: float) -> dict:
    """Hard FEF components at threshold t."""
    m = as_binary(m)
    b = a >= t
    tp = b & m
    n = int(tp.sum())
    nb = int(b.sum())
    nm = int(m.sum())
    if nm == 0:
        raise ValueError("Empty reference mask")

    A = float(np.dot(a.ravel(), m.ravel()) / (np.linalg.norm(a) * np.sqrt(nm))) if np.linalg.norm(a) > 0 else 0.0
    C = n / nm
    P = n / nb if nb else 0.0
    I = n / (nm + nb - n) if (nm + nb - n) > 0 else 0.0  # IoU
    D = 2 * n / (nm + nb) if (nm + nb) > 0 else 0.0      # Dice

    lab, k = label(tp, CONN)
    sizes = np.bincount(lab.ravel())[1:]
    K0 = float(sizes.max() / (n + EPS) / (1 + np.log(k))) if n else 0.0

    FEF = float((A * C * P * K0) ** 0.25)
    return {"A": A, "C": C, "P": P, "K0": K0, "FEF": FEF, "IoU": I, "Dice": D,
            "TP": n, "FP": int(nb - n), "FN": int(nm - n), "components": int(k)}


def ramef(a: np.ndarray, m: np.ndarray, grid: np.ndarray | None = None) -> dict:
    """Reference-component-aware coherence (RAME-F)."""
    m = as_binary(m)
    nm = int(m.sum())
    sa = float(a.sum())
    if nm == 0:
        raise ValueError("Empty reference mask")

    A = float(np.dot(a.ravel(), m.ravel()) / (np.linalg.norm(a) * np.sqrt(nm))) if np.linalg.norm(a) > 0 else 0.0
    Cs = float(a[m].sum() / nm)                 # soft coverage
    Ps = float(a[m].sum() / sa) if sa > EPS else 0.0  # soft suppression

    if grid is None:
        grid = np.arange(0.05, 1.0, 0.05)
    rm, nr = label(m, CONN)
    vals = []
    for t in grid:
        b = a >= t
        per_region = []
        for j in range(1, nr + 1):
            region = rm == j
            cnt = int((b & region).sum())
            if cnt:
                ls, _ = label(b & region, CONN)
                per_region.append(region.sum() / nm * np.bincount(ls.ravel())[1:].max() / cnt)
            else:
                per_region.append(0.0)
        vals.append(float(np.mean(per_region)) if per_region else 0.0)
    Kms = float(np.mean(vals))

    comps = np.array([A, Cs, Ps, Kms])
    blend = 0.5 * comps.mean() + 0.5 * float(np.prod(comps) ** 0.25)
    return {"A": A, "soft_coverage": Cs, "soft_suppression": Ps, "reference_coherence": Kms,
            "ramef": blend}


def score_map(a: np.ndarray, m: np.ndarray, t: float = 0.4, grid: np.ndarray | None = None) -> dict:
    """Combined hard-FEF + RAME-F score for one map/mask pair."""
    hard = fef_components(a, m, t)
    soft = ramef(a, m, grid)
    return {**hard, **soft}


def resize_map_and_mask(a: np.ndarray, m: np.ndarray, g: int) -> tuple[np.ndarray, np.ndarray]:
    """Resize a continuous map (order 1) and binary mask (order 0) to g x g."""
    a2 = zoom(a, (g / a.shape[0], g / a.shape[1]), order=1)
    m2 = zoom(as_binary(m).astype(float), (g / m.shape[0], g / m.shape[1]), order=0) > 0.5
    return a2, m2
