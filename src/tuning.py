"""Fungsi tuning dan evaluasi Milestone 6 (disalin dari notebook M6 kelompok).

Panggil siapkan_tuning() sekali sebelum memakai fungsi lain."""
import time
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf, OAS, EmpiricalCovariance, ShrunkCovariance
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.svm import OneClassSVM

from .data_preprocessing import NUM_SEL
from .evaluation import SUNTIK, PROP_SUNTIK, suntik
from .feature_engineering import tambah_eng
from .models import Representasi

SEED_M6 = 42
BATAS_JACCARD = 0.70
CATATAN = []          # semua percobaan
CACHE = {}


def siapkan_tuning(train, y, lipatan):
    global train_df, y_tr, FOLDS6
    train_df, y_tr, FOLDS6 = train, y, lipatan
    CACHE.clear(); CATATAN.clear()


def data_fold(rep, f):
    if (rep, f) not in CACHE:
        i_tr, i_va = FOLDS6[f]
        tr_f, va_f = train_df.iloc[i_tr], train_df.iloc[i_va]
        std_ref = tr_f[NUM_SEL].std().to_numpy()
        inj = [suntik(va_f, std_ref, m, s, int(PROP_SUNTIK * len(va_f)), 100 * (f + 1) + j)
               for j, (_, m, s) in enumerate(SUNTIK)]
        t0 = time.time(); tf = Representasi(rep).fit(tr_f); t_rep = time.time() - t0
        CACHE[(rep, f)] = dict(tf=tf, Xa=tf.transform(tr_f), Xv=tf.transform(va_f),
                               Xi=[tf.transform(d) for d in inj], y=y_tr[i_va], t_rep=t_rep)
    return CACHE[(rep, f)]

def buat_model(keluarga, p, Xa, seed=SEED_M6):
    if keluarga == "One-Class SVM":
        rs = np.random.RandomState(seed)
        Xs = Xa if len(Xa) <= p["n_sub"] else Xa[rs.choice(len(Xa), p["n_sub"], replace=False)]
        return OneClassSVM(kernel="rbf", gamma=p["gamma"], nu=p["nu"]).fit(Xs)
    if keluarga == "Isolation Forest":
        return IsolationForest(n_estimators=p["n_estimators"], max_samples=min(p["max_samples"], len(Xa)),
                               max_features=p["max_features"], random_state=seed, n_jobs=-1).fit(Xa)
    kov = {"ledoit_wolf": LedoitWolf(), "oas": OAS(), "empiris": EmpiricalCovariance(),
           "shrunk_0.1": ShrunkCovariance(shrinkage=0.1), "shrunk_0.3": ShrunkCovariance(shrinkage=0.3),
           "shrunk_0.5": ShrunkCovariance(shrinkage=0.5)}[p["kovarians"]]
    return kov.fit(Xa)

def skor_anomali(model, X):   # makin besar = makin anomali
    return model.mahalanobis(X) if hasattr(model, "mahalanobis") else -model.decision_function(X)

def evaluasi(keluarga, p):
    baris = []
    for f in range(len(FOLDS6)):
        d = data_fold(p["representasi"], f)
        t0 = time.time(); m = buat_model(keluarga, p, d["Xa"]); t_fit = time.time() - t0
        t0 = time.time(); s = skor_anomali(m, d["Xv"]); t_pred = time.time() - t0
        aps, adj = [], []
        for x in d["Xi"]:
            yy = np.r_[np.zeros(len(s)), np.ones(len(x))]
            ap = average_precision_score(yy, np.r_[s, skor_anomali(m, x)])
            aps.append(ap); adj.append((ap - yy.mean()) / (1 - yy.mean()))
        auc = roc_auc_score(d["y"], s)
        tanda = s > np.quantile(s, 0.95)
        baris.append({"Fold": f + 1, "skor": 0.5 * (2 * auc - 1) + 0.5 * np.mean(adj),
                      "komp_proxy": 2 * auc - 1, "komp_sintetis": np.mean(adj),
                      "ROC-AUC proxy": auc, "PR-AUC proxy": average_precision_score(d["y"], s),
                      "PR-AUC sintetis": np.mean(aps), "F1@0.05 (indikatif)": f1_score(d["y"], tanda),
                      "Waktu fit (dtk)": d["t_rep"] + t_fit, "Waktu prediksi (dtk)": t_pred})
    return pd.DataFrame(baris)

def catat_trial(keluarga, p, metode):
    h = evaluasi(keluarga, p)
    r = h.drop(columns="Fold").mean().to_dict()
    r.update({"Model": keluarga, "Metode": metode, "params": dict(p), "STD": h["skor"].std()})
    CATATAN.append(r)
    return r["skor"]

def jac6(a, b): return (a & b).sum() / max((a | b).sum(), 1)

def ketahanan(keluarga, p):
    noise, seed_j, pct = [], [], []
    for f, (i_tr, i_va) in enumerate(FOLDS6):
        d = data_fold(p["representasi"], f)
        m = buat_model(keluarga, p, d["Xa"])
        s = skor_anomali(m, d["Xv"]); batas = np.quantile(s, 0.95); t = s > batas
        rs = np.random.RandomState(1000 * (f + 1) + 5)                 # sama dengan M5
        x = train_df.iloc[i_va].copy()
        sd = train_df.iloc[i_tr][NUM_SEL].std().to_numpy()
        x[NUM_SEL] = x[NUM_SEL].to_numpy(float) + rs.normal(0, 1, (len(x), len(NUM_SEL))) * sd * 0.05
        t_noise = skor_anomali(m, d["tf"].transform(tambah_eng(x))) > batas
        noise.append(jac6(t, t_noise)); pct.append(t_noise.mean() * 100)
        for sdx in (1, 7):
            s2 = skor_anomali(buat_model(keluarga, p, d["Xa"], seed=sdx), d["Xv"])
            seed_j.append(jac6(t, s2 > np.quantile(s2, 0.95)))
    return np.mean(noise), np.mean(seed_j), np.mean(pct)

