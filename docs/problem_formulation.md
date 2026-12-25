# Problem Formulation
- **Pernyataan masalah:** Kondisi server yang berpotensi tidak normal sulit dikenali karena tandanya tersebar pada metrik penggunaan resource, performa jaringan, kondisi termal, dan konsumsi daya, sedangkan label anomali tidak tersedia. Memeriksa server satu per satu tidak efisien. Masalah yang diselesaikan proyek ini adalah menentukan server mana yang paling menyimpang sehingga perlu diperiksa lebih dahulu.
- **Jenis tugas:** unsupervised anomaly detection (skor anomali; 5% teratas ditandai).
- **Label proxy:** failure_risk_level = High (16,27%), hanya untuk evaluasi.
- **Metrik:** ROC-AUC, PR-AUC, Precision/Recall/F1@5%, PR-AUC anomali sintetis.
