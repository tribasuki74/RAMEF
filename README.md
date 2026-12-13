# RAMEF_Revision_Package

Paket revisi untuk naskah *Forensic Explanation Fidelity (FEP / RAME-F): A Multidimensional
Framework for Evidence-Aligned Evaluation of Spatial Explanations in Digital Image Manipulation
Detection*.

Repositori memuat desain terkunci, tabel data, kode pembangun data, kode verifikasi, dan paket
eksperimen siap jalan.

> **Status data:** seluruh tabel di `02_raw_data/` adalah hasil menjalankan kode terhadap dataset
> empiris di `08_data/empirical/raw_dataset/`; setiap baris bertanda `data_origin = EMPIRICAL` dan
> manifest sumber bertanda `EMPIRICAL_OBSERVED`. Paket `07_colab/` (training detektor + XAI) menulis
> keluarannya ke `07_colab/outputs/`. Rincian di `02_raw_data/PROVENANCE.md`.

## Struktur

| Path | Isi |
|---|---|
| `01_design/experiment_config.json` | Desain terkunci: detektor, seed, dataset, metode XAI, ambang, bootstrap |
| `02_raw_data/` | Tabel data paket (metrik per peta, ringkasan, reliabilitas, kurva perturbasi), figur, dan artefak pendukung |
| `04_response/` | Materi tanggapan peninjau |
| `05_audit/` | Catatan audit |
| `06_code/` | `mask_generate.py` (pembangun tabel) dan `check_consistency.py` (verifikasi nilai naskah) |
| `07_colab/` | Paket eksperimen penuh untuk Google Colab: training, XAI, metrik, perturbasi, analisis |
| `08_data/empirical/raw_dataset/` | Gambar dan mask dari empat dataset (di-ignore git, 8,5 GB) |
| `requirements.txt` | Dependensi dasar |

## Data

Empat dataset publik; setiap baris manifest berstatus `EMPIRICAL_OBSERVED`.

| Dataset | Jenis manipulasi | Baris manifest |
|---|---|---|
| Columbia | splicing | 363 |
| CoMoFoD Small v2 | copy-move | 400 |
| CASIA v2.0 | splicing dan copy-move, mask ground truth resmi | 12.614 |
| FaceForensics++ c23 | deepfake | 20.000 |

`08_data/empirical/raw_dataset/dataset_manifest.csv` (33.377 baris; 21.503 kelas manipulasi; 21.378
eligible) memuat metadata per sampel: split (22.208 train / 5.403 validasi / 5.766 test),
`source_group_id`, hash SHA-256, lisensi, serta provenance gambar dan mask.

Dataset tidak disimpan di git. Letakkan ulang dengan struktur yang sama di
`08_data/empirical/raw_dataset/`, mengikuti kolom `image_path` dan `mask_path` pada manifest.
Sumber resmi, lisensi, dan hash arsip tercatat di `02_raw_data/dataset_sources.csv` dan
`02_raw_data/dataset_manifest.csv`.

## Instalasi

```bash
pip install -r requirements.txt
```

Untuk eksperimen penuh (PyTorch, Captum, pytorch-grad-cam):

```bash
pip install -r 07_colab/requirements.txt
```

## Reproduksi

1. Bangun ulang tabel data dari gambar dan mask:

```bash
python3 -I 06_code/mask_generate.py --out 02_raw_data
```

2. Cocokkan keluaran dengan nilai naskah:

```bash
python3 -I 06_code/check_consistency.py
```

3. Jalankan eksperimen penuh di Colab (rincian di `07_colab/README.md`):

```bash
cd 07_colab
python main.py --device cuda --seeds 42 123 2024 3407 7777
```

## Metrik

FEP pada ambang 0,4: A (keselarasan kosinus), C (cakupan), P (presisi), K0 (koherensi antar
komponen), FEP = (A·C·P·K0)^(1/4).

RAME-F menggantikan komponen keras dengan versi lunak: Cs (cakupan lunak), Ps (supresi lunak),
Kms (koherensi sadar-komponen-referensi pada ambang 0,05–0,95), lalu
0,5·rata-rata(A, Cs, Ps, Kms) + 0,5·rata-rata geometrik keempat komponen. Implementasi ada di
`07_colab/src/metrics.py` dan `06_code/mask_generate.py`.

## Catatan

- Interval kepercayaan memakai bootstrap persentil yang di-cluster pada `source_group_id`.
- `07_colab/` menulis ke `07_colab/outputs/`, sehingga tabel di `02_raw_data/` tidak tertimpa.
- Studi pakar (RQ4) memerlukan consent dan rekrutmen terpisah; tabel penilaian manusia disertakan
  di `02_raw_data/expert_*.csv`.
