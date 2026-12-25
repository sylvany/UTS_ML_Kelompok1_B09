# Cara menjalankan
1. `pip install -r requirements.txt`
2. Letakkan CSV di `data/raw/green_ai_datacenter.csv` (lihat `data/README.md`).
3. Jalankan `notebooks/01` sampai `notebooks/09` berurutan (kernel baru tiap notebook):

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
```

Keluaran ditulis ke `experiments/`, `results/`, dan `models/`. Notebook 08 memakai keluaran notebook 07, dan notebook 09 memakai model dari notebook 08. Pada mesin 2 core, seluruh notebook memerlukan sekitar 20 menit.
