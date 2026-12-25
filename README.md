# Project B09: Deteksi Anomali Kondisi dan Kinerja Server

Proyek mata kuliah Pembelajaran Mesin, Program Studi Teknik Informatika,
Universitas Mikroskil.

## Identitas

- Project ID: B09
- Judul: Deteksi Anomali Kondisi dan Kinerja Server pada Data Center
- Nama kelompok: Kelompok 1 (IF-B Pagi)
- Anggota:
  - Nailah Assyifa (231112334)
  - Miranda Nadilla Putri (231112195)
  - Silvani Chayadi (231112945)

## Deskripsi masalah

Server data center menghasilkan metrik penggunaan resource, jaringan, suhu,
dan daya secara terus-menerus. Server yang menyimpang dari pola normal bisa
mengalami gangguan layanan atau memboroskan energi, dan memeriksanya satu per
satu memakan waktu. Proyek ini mencari server yang berperilaku menyimpang
tanpa label anomali, memakai metode unsupervised: Isolation Forest, Local
Outlier Factor, One-Class SVM, dan K-Means. Kolom `failure_risk_level = High`
hanya dipakai sebagai label pembanding saat evaluasi, bukan sebagai fitur.

**Laporan akhir:** [reports/final_report/Final_Project_Report.pdf](reports/final_report/Final_Project_Report.pdf)
**Slide:** [reports/final_report/Final_Project_Presentation.pptx](reports/final_report/Final_Project_Presentation.pptx)

## Isi repository

- `docs/` : overview, rumusan masalah, deskripsi dataset, referensi
- `data/` : petunjuk mengunduh dataset
- `notebooks/` : 01 sampai 09, dijalankan berurutan (output tersimpan)
- `src/` : preprocessing, feature engineering, seleksi fitur, model, tuning, evaluasi, grafik
- `experiments/` : hasil baseline, kandidat model, eksperimen fitur, tuning, dan perbandingan model
- `results/` : grafik, evaluasi data uji, dan analisis error
- `models/` : model final dan konfigurasinya
- `reports/` : laporan PDF Milestone 1-7 dan laporan akhir
- `reproducibility/` : environment, seed, konfigurasi, cara menjalankan

## Tahapan

| Milestone | Isi | Notebook | Hasil |
|---|---|---|---|
| M1 (minggu 1-7) | EDA, preprocessing, baseline, kandidat, ensemble, PCA/clustering | 01-06 | `experiments/baseline/`, `experiments/candidate_models/m1/` |
| M2 | Autoencoder | 06 | `experiments/candidate_models/m2/` |
| M3 | Feature engineering dan seleksi | 06 | `experiments/feature_experiments/m3/` |
| M4 | Representasi domain (residual) | 06 | `experiments/feature_experiments/m4/` |
| M5 | Evaluasi diagnostik | 06 | `results/error_analysis/m5/` |
| M6 | Hyperparameter tuning dan pemilihan model | 07-08 | `experiments/hyperparameter_tuning/`, `experiments/model_comparison/` |
| M7 | Evaluasi akhir, interpretasi, robustness, reproducibility | 09 | `results/evaluation/`, `results/error_analysis/` |

## Model final

One-Class SVM kernel RBF (gamma 0,04357; nu 0,03066; subsampel 8.000) pada 21 fitur, dipilih pada data latih dengan Stratified 5-Fold (Milestone 6).

| Model (data uji, 20.000 baris) | ROC-AUC | PR-AUC | Precision@5% | Recall@5% | F1@5% | PR-AUC sintetis |
|---|---|---|---|---|---|---|
| Final (OCSVM tuned) | 0.6791 | 0.2787 | 0.3750 | 0.1152 | 0.1763 | 0.5742 |
| OCSVM sebelum tuning | 0.7014 | 0.2947 | 0.3850 | 0.1183 | 0.1810 | 0.4783 |
| OCSVM representasi gabungan (M4) | 0.7059 | 0.3083 | 0.4660 | 0.1432 | 0.2191 | 0.5384 |
| Baseline Isolation Forest (M1) | 0.6111 | 0.2795 | 0.4450 | 0.1368 | 0.2092 | 0.1363 |

Model final unggul pada anomali sintetis, tetapi lebih rendah dari konfigurasi sebelumnya pada label proxy High.

## Dataset

Hyperscale Data Center Dataset (`green_ai_datacenter.csv`), data sintetis
dengan 100.000 baris dan 35 kolom. Unduh di:
https://www.kaggle.com/datasets/deeplumiere/hyperscale-data-center-dataset

## Petunjuk penggunaan

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
```

Detail: [reproducibility/run_instructions.md](reproducibility/run_instructions.md). Seed yang dipakai 42.
