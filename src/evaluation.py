"""Metrik terhadap label proxy dan anomali sintetis."""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score, f1_score

from .data_preprocessing import NUM_SEL
from .feature_engineering import tambah_eng

CONTAM_GRID = [0.02, 0.05, 0.10, 0.16]
SUNTIK = [("ringan", 1, 2.0), ("sedang", 3, 3.0)]
PROP_SUNTIK = 0.05


def suntik(d_val, std_ref, m, s, n, seed):
    """Salin n baris validasi, geser m fitur asli acak sebesar +-s SD (SD dari data latih fold), hitung ulang fitur turunan."""
    rs = np.random.RandomState(seed)
    dasar = d_val.sample(n, random_state=seed).copy()
    arr = dasar[NUM_SEL].to_numpy(dtype=float)
    pilih = np.argsort(rs.rand(n, len(NUM_SEL)), axis=1)[:, :m]
    tanda = rs.choice([-1.0, 1.0], size=(n, m))
    for j in range(m):
        arr[np.arange(n), pilih[:, j]] += tanda[:, j] * s * std_ref[pilih[:, j]]
    dasar[NUM_SEL] = arr
    return tambah_eng(dasar)


def metrik_proxy(y, s):
    out = {"ROC-AUC proxy": roc_auc_score(y, s), "PR-AUC proxy": average_precision_score(y, s)}
    for c in CONTAM_GRID:
        pr = (s > np.quantile(s, 1 - c)).astype(int)
        out[f"P@{c:.2f}"] = precision_score(y, pr, zero_division=0)
        out[f"R@{c:.2f}"] = recall_score(y, pr, zero_division=0)
        out[f"F1@{c:.2f}"] = f1_score(y, pr, zero_division=0)
    return out
