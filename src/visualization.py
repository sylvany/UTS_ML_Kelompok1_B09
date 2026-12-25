"""Grafik yang dipakai pada analisis fitur (notebook 06) dan evaluasi akhir (notebook 09)."""
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve


def heatmap_korelasi(kor, path):
    fig, ax = plt.subplots(figsize=(9, 7.5)); im = ax.imshow(kor, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(kor))); ax.set_xticklabels(kor.columns, rotation=90)
    ax.set_yticks(range(len(kor))); ax.set_yticklabels(kor.columns)
    plt.colorbar(im); plt.tight_layout(); plt.savefig(path, dpi=130); plt.show()


def kurva_pr_roc(y, skor, path):
    """skor: dict nama model -> skor anomali."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for k, s in skor.items():
        p, r, _ = precision_recall_curve(y, s); f, t, _ = roc_curve(y, s)
        ax[0].plot(r, p, label=k); ax[1].plot(f, t, label=k)
    ax[0].axhline(y.mean(), ls=":", c="gray"); ax[1].plot([0, 1], [0, 1], ls=":", c="gray")
    ax[0].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall"); ax[1].set(xlabel="FPR", ylabel="TPR", title="ROC")
    ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(path, dpi=160); plt.show()
