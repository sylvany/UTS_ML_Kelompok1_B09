# Project B09: Deteksi Anomali Kondisi dan Kinerja Server

Ujian Tengah Semester Pembelajaran Mesin, Program Studi Teknik Informatika,
Universitas Mikroskil.

## Identitas

- Project ID: B09
- Nama kelompok: Kelompok 1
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

## Isi repository

- `UTS_Project_B09_Milestone1.ipynb` : notebook utama (EDA, preprocessing,
  baseline, model kandidat, validasi, ensemble, PCA dan clustering)
- `hasil_milestone1/` : tabel hasil dan catatan eksperimen
- `Laporan_UTS_ML_Kel1_B09_Final.pdf` : laporan UTS

## Dataset

Hyperscale Data Center Dataset (`green_ai_datacenter.csv`), data sintetis
dengan 100.000 baris dan 35 kolom. Berkas tidak disertakan karena ukurannya
besar. Unduh di:
https://www.kaggle.com/datasets/deeplumiere/hyperscale-data-center-dataset?select=green_ai_datacenter.csv

## Petunjuk penggunaan

1. Unduh `green_ai_datacenter.csv` dari tautan di atas.
2. Buka notebook di Google Colab (Python 3, CPU cukup).
3. Jalankan semua sel dari atas secara berurutan dan unggah CSV saat sel B
   memintanya. Jangan menjalankan sel secara lepas karena sel-sel bergantung
   pada variabel sebelumnya.
4. Sel W dan AI menyimpan tabel hasil ke folder `hasil_milestone1/`.

Seed yang dipakai 42. Waktu untuk seluruh notebook sekitar 10 sampai 20 menit.

## Milestone 2

- `UTS_Project_B09_Milestone2.ipynb` : notebook Milestone 1 ditambah model Autoencoder di bagian akhir
- `hasil_milestone2/` : tabel, visualisasi, dan konfigurasi eksperimen
- `Laporan_Milestone2_B09.pdf` : laporan Milestone 2 (rencana Pertemuan 10-14 pada Bab 9)

Cara menjalankan sama seperti petunjuk di atas, memakai notebook Milestone 2. Hasil diunduh sebagai `hasil_milestone2.zip`. Keluaran sel Milestone 2 berasal dari Python 3.12, scikit-learn 1.6.1, dan pandas 2.2.3.


## Milestone 3

- `Project_B09_Milestone3.ipynb` : notebook Milestone 2 ditambah analisis fitur, feature engineering, dan seleksi fitur di bagian akhir
- `hasil_milestone3/` : analisis fitur, konfigurasi hasil per fold, tabel perbandingan, dan visualisasi
- `Laporan_Milestone3_B09.pdf` : laporan Milestone 3

Jalankan notebook Milestone 3 di Google Colab dengan Run all. Seed 42, scikit-learn 1.6.1. Keputusan sementara: memakai 21 fitur dengan One-Class SVM sebagai kandidat utama.

## Milestone 4

- `Project_B09_Milestone4.ipynb` : notebook Milestone 3 ditambah eksperimen representasi domain di bagian akhir
- `hasil_milestone4/` : tabel perbandingan, pola kesalahan, dan visualisasi
- `Laporan_Milestone4_B09.pdf` : laporan Milestone 4

Representasi: asli (21 fitur), per tipe server, residual (selisih sensor dengan nilai dugaan dari beban dan tipe server), dan gabungan. Metode: One-Class SVM, Isolation Forest, Mahalanobis. Rekomendasi P12: representasi gabungan dengan One-Class SVM, didampingi Isolation Forest 300 pohon. Jalankan dengan Run all di Google Colab.
