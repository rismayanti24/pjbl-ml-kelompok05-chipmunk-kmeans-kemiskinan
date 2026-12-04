# PjBL Machine Learning: Pengelompokan Kabupaten/Kota Berdasarkan Indikator Sosial Ekonomi (K-Means)

**Kelompok:** 5 (Chipmunk) | **Kelas:** A | **Dosen:** Marisha Pertiwi, S.Tr.Kom., M.Kom.

**Anggota:**
- 2401020016 - Dhini Khairunnisa
- 2401020021 - Erlinda Amira Putri Sudarmono
- 2401020030 - Nikita Arzetty Siregar
- 2401020041 - Rismayanti
- 2401020042 - Alya Noviyani

## Deskripsi
Mengelompokkan 514 kabupaten/kota di Indonesia (tahun 2024) berdasarkan delapan indikator sosial ekonomi menggunakan K-Means, dengan Hierarchical Clustering sebagai baseline.

## Status
- [x] Tahap 2: EDA dan pra-pemrosesan
- [x] Tahap 3: Pemodelan, tuning, dan evaluasi
- [ ] Tahap 4-5: Laporan dan presentasi

## Dataset
- **Nama:** Data Tingkat Kemiskinan (indikator sosial ekonomi kabupaten/kota se-Indonesia, 2024)
- **Sumber:** Kaggle (ranataliaselvira), data dinyatakan bersumber dari BPS
- **Tautan:** https://www.kaggle.com/datasets/ranataliaselvira/data-tingkat-kemiskinan
- **Lisensi:** CC0: Public Domain
- **Tanggal akses:** 2 Desember 2026
- **Ukuran:** 514 baris, 10 kolom
- **Kamus data:** `data/data_dictionary.csv`

## Struktur Folder
```text
.
├── README.md
├── requirements.txt
├── Proposal_PjBL_KMeans_Kemiskinan_Lengkap.pdf
├── data/
│   ├── Data_Tingkat_Kemiskinan.xlsx
│   ├── data_dictionary.csv
│   └── processed/
│       ├── data_siap_klaster.csv
│       └── hasil_klaster_kmeans.csv
├── notebooks/
│   ├── 02_EDA_dan_Praproses.ipynb
│   └── 03_Pemodelan_dan_Evaluasi.ipynb
├── tables/
│   ├── 01_pemilihan_k.csv
│   ├── 02_tuning_hiperparameter.csv
│   ├── 03_perbandingan_metode.csv
│   ├── 04_ward_vs_kmeans_per_k.csv
│   ├── 05_validasi_30_split.csv
│   ├── 06_profil_klaster_satuan_asli.csv
│   ├── 07_sensitivitas_fitur.csv
│   └── 08_banding_k3_k4.csv
└── figures/
    ├── 01_distribusi.png
    ├── 02_boxplot.png
    ├── 03_korelasi.png
    ├── 04_korelasi_target.png
    ├── 05_sebelum_sesudah_log.png
    ├── 06_pemilihan_k.png
    ├── 07_dendrogram.png
    ├── 08_validasi_split.png
    ├── 09_heatmap_profil.png
    ├── 10_kemiskinan_per_klaster.png
    └── 11_pca_klaster.png
```

## Cara Menjalankan

Pasang seluruh dependensi terlebih dahulu:

```bash
pip install -r requirements.txt
```

Jalankan notebook dari folder `notebooks/`.

**Tahap 2 — EDA dan Pra-pemrosesan:**
```bash
cd notebooks
jupyter notebook 02_EDA_dan_Praproses.ipynb
```

**Tahap 3 — Pemodelan dan Evaluasi:**
```bash
jupyter notebook 03_Pemodelan_dan_Evaluasi.ipynb
```

Pilih menu *Run All* untuk menjalankan seluruh sel notebook. Notebook menggunakan alamat file relatif sehingga sebaiknya dijalankan dari folder `notebooks/`. Hasil eksperimen menggunakan `RANDOM_STATE = 42` jika parameter tersebut diterapkan pada proses terkait.

## Penggunaan AI
Dideklarasikan pada Lembar Pernyataan Penggunaan AI (lampiran laporan).