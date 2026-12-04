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
- [x] Tahap 2: EDA dan pra-pemrosesan (`notebooks/02_EDA_dan_Praproses.ipynb`)
- [ ] Tahap 3: Pemodelan, tuning, dan evaluasi
- [ ] Tahap 4-5: Laporan dan presentasi

## Dataset
- Nama: Data Tingkat Kemiskinan (indikator sosial ekonomi kabupaten/kota se-Indonesia, 2024)
- Sumber: Kaggle (ranataliaselvira), data dinyatakan bersumber dari BPS
- Tautan: https://www.kaggle.com/datasets/ranataliaselvira/data-tingkat-kemiskinan
- Lisensi: CC0: Public Domain
- Tanggal akses: 2 Desember 2026
- Ukuran: 514 baris, 10 kolom. Kamus data: `data/data_dictionary.csv`

## Struktur folder
```
.
├── README.md
├── requirements.txt
├── data/
│   ├── Data_Tingkat_Kemiskinan.xlsx
│   ├── data_dictionary.csv
│   └── processed/data_siap_klaster.csv
├── notebooks/02_EDA_dan_Praproses.ipynb
└── figures/
```

## Cara menjalankan
```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook 02_EDA_dan_Praproses.ipynb
```
Pilih menu *Run All*. Notebook harus dijalankan dari folder `notebooks/` karena memakai alamat relatif. Hasil dapat diulang (`RANDOM_STATE = 42`).

## Penggunaan AI
Dideklarasikan pada Lembar Pernyataan Penggunaan AI (lampiran laporan).
