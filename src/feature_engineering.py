"""Fitur turunan (per baris, tidak menyebabkan leakage)."""
import numpy as np


def tambah_eng(d):
    d = d.copy()                                                     # sama dengan pembuatan fitur turunan di bagian C
    d["temp_delta"] = d["exhaust_temperature_c"] - d["inlet_temperature_c"]
    d["power_per_workload"] = (d["power_consumption_kw"] / d["workload_intensity"].replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    d["avg_resource_utilization"] = d[["cpu_utilization", "gpu_utilization", "memory_utilization", "storage_utilization"]].mean(axis=1)
    return d
