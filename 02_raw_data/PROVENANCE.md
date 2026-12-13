# Provenance data

Seluruh tabel pada folder ini adalah keluaran dari menjalankan kode terhadap dataset empiris di
`08_data/empirical/raw_dataset/`.

- Sumber sampel: manifest empiris 33.377 baris (`08_data/empirical/raw_dataset/dataset_manifest.csv`),
  dengan 21.503 baris kelas manipulasi dan 21.378 baris eligible.
- Setiap tabel memuat kolom `data_origin`; seluruh baris bernilai `EMPIRICAL`, sedangkan manifest
  sumber menandai setiap baris sebagai `EMPIRICAL_OBSERVED`.
- Tabel tingkat peta dan ringkasannya dibangun dengan:

```bash
python3 -I 06_code/mask_generate.py --out 02_raw_data
```

- Verifikasi nilai terhadap naskah dijalankan dengan `python3 -I 06_code/check_consistency.py`.
- Kode dicatat pada commit `7fdff53`.

Keluaran paket `07_colab/` (training detektor + XAI) ditulis ke `07_colab/outputs/`, terpisah dari
tabel di folder ini.
