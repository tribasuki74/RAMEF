# Colab experiment package — FEP / RAME-F (empirical)

Paket ini menjalankan **seluruh eksperimen empiris** dari awal sampai metrik, menggantikan
generator data lama (`generate_data.py`) yang sudah dihapus. Jalankan di Google Colab dengan GPU.

> Tabel yang sudah ada di `../02_raw_data/` berasal dari menjalankan `06_code/mask_generate.py`
> terhadap dataset empiris. Keluaran `main.py` akan terpisah di `outputs/`.

## Isi

```
07_colab/
├── main.py             # entry point: train → XAI → metrik → perturbasi
├── requirements.txt    # dependensi
└── src/
    ├── config.py       # seed, hyperparameter, jalur data
    ├── data.py         # baca manifest + aset (gambar & mask)
    ├── model.py        # ConvNeXt-Tiny: dataset, training, evaluasi
    ├── xai.py          # Grad-CAM, Grad-CAM++, IG, LayerCAM, Score-CAM
    ├── metrics.py      # FEF proxy + RAME-F
    ├── perturbation.py # deletion / insertion
    └── analyze.py      # bootstrap, ICC, kappa, Spearman
```

## Persiapan data

Upload data empiris ke Drive lalu mount di Colab:

1. Mount Drive: `from google.colab import drive; drive.mount('/content/drive')`
2. Pastikan folder `08_data/empirical/raw_dataset/` (gambar 4 dataset + `dataset_manifest.csv`
   + mask) tersedia. Default `DATA_DIR` mengarah ke `../08_data/empirical/raw_dataset` relatif
   terhadap `src/`, jadi letakkan paket `07_colab/` di dalam repo `RAMEF_Revision_Package/`
   atau override dengan `--data`.

## Install

```bash
cd 07_colab
pip install -r requirements.txt
```

## Jalankan

```bash
# uji cepat (1 seed, 10 sampel, 2 epoch)
python main.py --device cuda --seeds 42 --limit 10 --epochs 2

# satu seed per sesi, keluaran ke Drive
python main.py --device cuda --seeds 42 --out /content/drive/MyDrive/ramef_outputs
```

Ulangi perintah terakhir untuk seed `123`, `2024`, `3407`, `7777`. AMP aktif otomatis di CUDA
(`--no-amp` untuk mematikan). `--workers` mengatur proses pemuat data (default 4).

Output ditulis ke `outputs/` (atau `--out`), di-flush setelah setiap seed, dan tidak menyentuh
`02_raw_data/`:

- `detector_runs.csv`
- `explanation_maps.csv`
- `per_map_metrics.csv`
- `perturbation_curves.json`
- `checkpoints/RUN_<seed>.pt`

## Catatan reproducibility

- Detector: ConvNeXt-Tiny, ImageNet init, 224×224, BCE, AdamW, 50 epoch, early stop 8, AMP.
- XAI: 5 metode pada logit manipulasi; IG signed 50 langkah baseline nol; CAM di grid 7×7.
- Metrik: FEP proxy pada ambang 0.4 dan RAME-F pada grid 0.05–0.95 (lihat `src/metrics.py`).
- Analisis statistik (`src/analyze.py`) disiapkan untuk bootstrap berstrata `source_group_id`,
  ICC(2,1)/ICC(2,k), quadratic weighted kappa, dan Spearman — dipanggil setelah `main.py`
  menghasilkan tabel metrik.
- Studi pakar (RQ4) memerlukan consent & rekrutmen terpisah; tabel human sengaja tidak
  di-generate oleh kode ini.
