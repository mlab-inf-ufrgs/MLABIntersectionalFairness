"""Fronteira de Pareto e hipervolume (minimização), sem dependências além do NumPy.

Usado por scripts/compare_safeguards.py e pelo painel (utils/safeguards_view.py)."""
import numpy as np


def pareto_mask(F):
    """F: objetivos a minimizar (n x k). True = não dominada."""
    keep = np.ones(len(F), bool)
    for i in range(len(F)):
        dom = np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1)
        keep[i] = not dom.any()
    return keep


def hypervolume_3d(F, ref):
    """Hipervolume exato (minimização, 3 objetivos) por fatias no 1º objetivo."""
    P = F[np.all(F < ref, axis=1)]
    if len(P) == 0:
        return 0.0
    P = P[np.argsort(P[:, 0])]
    xs = list(P[:, 0]) + [ref[0]]
    hv = 0.0
    for i in range(len(P)):
        width = xs[i + 1] - xs[i]
        if width <= 0:
            continue
        pts = P[: i + 1, 1:]
        pts = pts[np.argsort(pts[:, 0])]       # área 2D dominada pelos pontos até a fatia i
        area, best_y = 0.0, ref[2]
        for j in range(len(pts)):
            x_next = pts[j + 1, 0] if j + 1 < len(pts) else ref[1]
            best_y = min(best_y, pts[j, 1])
            area += max(0.0, x_next - pts[j, 0]) * max(0.0, ref[2] - best_y)
        hv += width * area
    return hv
