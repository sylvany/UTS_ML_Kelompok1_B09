"""Detektor anomali dan representasi data (kode yang sama dengan notebook Milestone 1-5)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.cluster import KMeans
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from .data_preprocessing import SEED, NUM_SEL, ENG

F21 = NUM_SEL + ENG
KONDISI_FISIK = ["inlet_temperature_c", "exhaust_temperature_c", "fan_speed_rpm", "airflow_cfm", "cooling_efficiency",
                 "power_consumption_kw", "power_supply_efficiency", "ups_battery_health"]
BEBAN = [c for c in NUM_SEL if c not in KONDISI_FISIK]


class Detektor(BaseEstimator):
    """Pembungkus agar semua detektor punya fit() dan decision_function() (makin kecil = makin anomali) di dalam Pipeline."""
    def __init__(self, jenis="iforest", n_estimators=100, max_samples=256, n_neighbors=20, gamma="scale",
                 k=2, n_komp=2, n_sub=None, seed=SEED):
        self.jenis, self.n_estimators, self.max_samples, self.n_neighbors = jenis, n_estimators, max_samples, n_neighbors
        self.gamma, self.k, self.n_komp, self.n_sub, self.seed = gamma, k, n_komp, n_sub, seed
    def fit(self, X, y=None):
        rs = np.random.RandomState(self.seed)
        Xs = X if (self.n_sub is None or len(X) <= self.n_sub) else X[rs.choice(len(X), self.n_sub, replace=False)]
        if self.jenis == "iforest":
            self.m_ = IsolationForest(n_estimators=self.n_estimators, max_samples=self.max_samples, random_state=self.seed, n_jobs=-1).fit(X)
        elif self.jenis == "lof":
            self.m_ = LocalOutlierFactor(n_neighbors=self.n_neighbors, novelty=True, n_jobs=-1).fit(Xs)
        elif self.jenis == "ocsvm":
            self.m_ = OneClassSVM(kernel="rbf", gamma=self.gamma, nu=0.05).fit(Xs)
        elif self.jenis == "kmeans":
            self.m_ = KMeans(n_clusters=self.k, n_init=3, random_state=self.seed).fit(X)
        elif self.jenis == "gmm":
            self.m_ = GaussianMixture(n_components=self.n_komp, covariance_type="full", random_state=self.seed).fit(Xs)
        return self
    def decision_function(self, X):
        if self.jenis == "kmeans": return -self.m_.transform(X).min(axis=1)
        if self.jenis == "gmm": return self.m_.score_samples(X)
        return self.m_.decision_function(X)


class Autoencoder(BaseEstimator):
    def __init__(self, bottleneck=8, alpha=1e-4, hidden=16, max_iter=60, seed=SEED):
        self.bottleneck, self.alpha, self.hidden, self.max_iter, self.seed = bottleneck, alpha, hidden, max_iter, seed
    def fit(self, X, y=None):
        self.m_ = MLPRegressor(hidden_layer_sizes=(self.hidden, self.bottleneck, self.hidden), activation="relu",
                               alpha=self.alpha, batch_size=256, learning_rate_init=1e-3, max_iter=self.max_iter,
                               early_stopping=True, n_iter_no_change=8, random_state=self.seed).fit(X, X)
        return self
    def decision_function(self, X):   # makin kecil = makin anomali
        return -np.mean((X - self.m_.predict(X)) ** 2, axis=1)


class Representasi(BaseEstimator, TransformerMixin):
    def __init__(self, jenis="asli"): self.jenis = jenis
    def _konteks(self, d):
        tipe = pd.get_dummies(pd.Categorical(d["server_type"], categories=self.tipe_), dtype=float).to_numpy()
        return np.hstack([d[BEBAN].to_numpy(float), tipe])
    def fit(self, d, y=None):
        self.imp_ = SimpleImputer(strategy="median").fit(d[F21]); X = self.imp_.transform(d[F21])
        self.sc_ = StandardScaler().fit(X); self.tipe_ = sorted(d["server_type"].unique())
        t = d["server_type"].to_numpy()
        self.grup_ = {g: (X[t == g].mean(0), np.where(X[t == g].std(0) > 1e-9, X[t == g].std(0), 1)) for g in self.tipe_}
        if self.jenis in ("residual", "gabungan"):
            K = self._konteks(d)
            self.reg_ = [HistGradientBoostingRegressor(max_iter=100, random_state=SEED).fit(K, d[c]) for c in KONDISI_FISIK]
            self.sd_ = (d[KONDISI_FISIK].to_numpy() - self._duga(K)).std(0) + 1e-9
        return self
    def _duga(self, K): return np.column_stack([r.predict(K) for r in self.reg_])
    def transform(self, d):
        X = self.imp_.transform(d[F21])
        if self.jenis == "asli": return self.sc_.transform(X)
        if self.jenis == "per tipe":
            Z = np.zeros_like(X); t = d["server_type"].to_numpy()
            for g, (m, s) in self.grup_.items(): Z[t == g] = (X[t == g] - m) / s
            return Z
        R = (d[KONDISI_FISIK].to_numpy() - self._duga(self._konteks(d))) / self.sd_
        return R if self.jenis == "residual" else np.hstack([self.sc_.transform(X), R])


class Mahalanobis(BaseEstimator):
    def fit(self, X, y=None): self.m_ = LedoitWolf().fit(X); return self
    def decision_function(self, X): return -self.m_.mahalanobis(X)
