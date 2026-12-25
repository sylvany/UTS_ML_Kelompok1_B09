"""Seleksi fitur tanpa label (Milestone 3): pasangan fitur yang berkorelasi tinggi (Spearman)."""
import numpy as np


def pasangan_berkorelasi(data, fitur, batas=0.85):
    """Kembalikan matriks korelasi Spearman dan pasangan dengan |korelasi| >= batas."""
    kor = data[fitur].corr(method="spearman")
    pasangan = kor.where(np.triu(np.ones(kor.shape), 1).astype(bool)).stack()
    return kor, pasangan[pasangan.abs() >= batas].sort_values(key=abs, ascending=False)
