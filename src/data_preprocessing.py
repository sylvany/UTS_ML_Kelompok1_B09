"""Konfigurasi, pemuatan data, dan pembagian data (sama sejak Milestone 1)."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from .feature_engineering import tambah_eng

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "green_ai_datacenter.csv"
SEED = 42
N_FOLD = 5
FOLD_PILIH, FOLD_KONFIRM = [1, 2, 3], [4, 5]
TARGET = "failure_risk_level"
NUM_SEL = ["cpu_utilization", "gpu_utilization", "memory_utilization", "storage_utilization",
           "disk_io_iops", "network_throughput_gbps", "network_latency_ms", "virtual_machines_count",
           "workload_intensity", "ambient_temperature_c", "inlet_temperature_c", "exhaust_temperature_c",
           "fan_speed_rpm", "airflow_cfm", "cooling_efficiency", "power_consumption_kw",
           "power_supply_efficiency", "ups_battery_health"]
CAT = ["server_type", "cooling_type", "datacenter_region", "time_of_day", "maintenance_status"]
ENG = ["temp_delta", "power_per_workload", "avg_resource_utilization"]


def muat_data():
    """Baca CSV. "NA" pada datacenter_region berarti North America, bukan missing."""
    df = pd.read_csv(DATA_PATH, keep_default_na=False, na_values=[""])
    return tambah_eng(df)


def bagi_data(df):
    """Data uji 20% (stratifikasi failure_risk_level) dipisahkan dari pool latih 80%."""
    return train_test_split(df, test_size=0.2, random_state=SEED, stratify=df[TARGET])


def lipatan(train_df):
    """Label proxy (High=1) dan Stratified 5-Fold yang dipakai semua milestone."""
    y = (train_df[TARGET].astype(str).str.lower() == "high").astype(int).values
    skf = StratifiedKFold(n_splits=N_FOLD, shuffle=True, random_state=SEED)
    return y, train_df[TARGET].astype(str).values, skf


def buat_preprocessor(fitur, kategorikal=()):
    """Imputasi median + StandardScaler (dan one-hot bila diminta)."""
    transformers = [("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), list(fitur))]
    if kategorikal:
        transformers.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                             ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), list(kategorikal)))
    return ColumnTransformer(transformers)


def siapkan():
    """Keadaan awal bersama: data, pembagian, preprocessing (dipelajari dari data fit), dan lipatan CV.

    Data uji tidak dikembalikan; hanya indeks dan jumlahnya (dipakai sekali pada notebook 09)."""
    df = muat_data()
    train_df, uji = bagi_data(df)
    fit_df, val_df = train_test_split(train_df, test_size=0.25, random_state=SEED, stratify=train_df[TARGET])
    pre = buat_preprocessor(NUM_SEL + ENG)
    X_fit, X_val = pre.fit_transform(fit_df), pre.transform(val_df)
    y_tr, strata, skf = lipatan(train_df)
    return dict(df=df, train_df=train_df, fit_df=fit_df, val_df=val_df, TEST_INDEX=uji.index, N_TEST=len(uji),
                pre=pre, X_fit=X_fit, X_val=X_val, names=pre.get_feature_names_out(),
                FEATURES_NUM=NUM_SEL + ENG, y_val=(val_df[TARGET] == "High").astype(int).values,
                y_tr=y_tr, strata=strata, skf=skf, K_RANGE=list(range(2, 11)), RNG=np.random.RandomState(SEED))
