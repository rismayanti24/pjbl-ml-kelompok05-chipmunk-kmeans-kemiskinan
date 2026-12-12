PjBL Machine Learning: Pengelompokan Kabupaten/Kota Berdasarkan Indikator Sosial Ekonomi (K-Means)

Kelompok: 5 (Chipmunk) | Kelas: A | Dosen: Marisha Pertiwi, S.Tr.Kom., M.Kom.

Anggota:

2401020016 - Dhini Khairunnisa
2401020021 - Erlinda Amira Putri Sudarmono
2401020030 - Nikita Arzetty Siregar
2401020041 - Rismayanti
2401020042 - Alya Noviyani
Deskripsi

Mengelompokkan 514 kabupaten/kota di Indonesia (tahun 2024) berdasarkan delapan indikator sosial ekonomi menggunakan K-Means, dengan Hierarchical Clustering sebagai baseline.

Status
[x] Tahap 2: EDA dan pra-pemrosesan (notebooks/02_EDA_dan_Praproses.ipynb)
[x] Tahap 3: Pemodelan, tuning, dan evaluasi (notebooks/03_Pemodelan_dan_Evaluasi.ipynb)
[x] Demo web Streamlit (app.py)
[ ] Tahap 4-5: Laporan dan presentasi
Ringkasan hasil Tahap 3
Model utama: K-Means, k = 3 (k-means++, n_init = 50), Silhouette 0,253, Davies-Bouldin 1,242, Calinski-Harabasz 174,6.
k = 3 dipilih karena ketiga metrik internal mendukungnya; k = 4 (Silhouette 0,203) adalah alternatif yang memecah kelompok tengah dan dibandingkan lengkap di notebook.
Baseline Hierarchical (Ward) lebih rendah di ketiga metrik; K-Means dari nol hampir sama dengan scikit-learn (ARI 0,977).
Kestabilan (30 pembagian latih/uji, tanpa kebocoran): ARI rata-rata 0,901.
Dataset
Nama: Data Tingkat Kemiskinan (indikator sosial ekonomi kabupaten/kota se-Indonesia, 2024)
Sumber: Kaggle (ranataliaselvira), data dinyatakan bersumber dari BPS
Tautan: https://www.kaggle.com/datasets/ranataliaselvira/data-tingkat-kemiskinan
Lisensi: CC0: Public Domain
Tanggal akses: 2 Desember 2026
Ukuran: 514 baris, 10 kolom. Kamus data: data/data_dictionary.csv
Struktur folder
.
├── README.md
├── requirements.txt
├── app.py                               (aplikasi Streamlit)
├── utils.py                             (fungsi inti: fitur, model, K-Means dari nol)
├── .streamlit/config.toml
├── data/
│   ├── Data_Tingkat_Kemiskinan.xlsx
│   ├── data_dictionary.csv
│   └── processed/
│       ├── data_siap_klaster.csv        (keluaran Tahap 2)
│       └── hasil_klaster_kmeans.csv     (keluaran Tahap 3: label klaster tiap daerah)
├── notebooks/
│   ├── 02_EDA_dan_Praproses.ipynb
│   └── 03_Pemodelan_dan_Evaluasi.ipynb
├── tables/                              (tabel hasil Tahap 3, 01-08)
└── figures/                             (gambar 01-05 Tahap 2, 06-11 Tahap 3)
Cara menjalankan
bash
pip install -r requirements.txt
cd notebooks
jupyter notebook 02_EDA_dan_Praproses.ipynb      # jalankan dulu (menghasilkan data_siap_klaster.csv)
jupyter notebook 03_Pemodelan_dan_Evaluasi.ipynb # lalu Tahap 3

Pilih menu Run All pada masing-masing notebook. Notebook harus dijalankan dari folder notebooks/ karena memakai alamat relatif. Hasil dapat diulang (RANDOM_STATE = 42).

Demo web (Streamlit)
bash
pip install -r requirements.txt
streamlit run app.py

Jalankan dari folder utama proyek (yang berisi app.py). Aplikasi punya tujuh halaman: Beranda, Data dan EDA, Pra-pemrosesan, Eksperimen Model (ubah k/init/n_init, bandingkan baseline, K-Means dari nol), Evaluasi (tabel dan grafik Tahap 3), Profil dan Daerah, serta Prediksi (Demo). Model dilatih ulang langsung dari data/Data_Tingkat_Kemiskinan.xlsx dengan alur yang sama seperti notebook (random_state = 42), sehingga hasilnya identik dengan Tahap 3.

Penggunaan AI

Dideklarasikan pada Lembar Pernyataan Penggunaan AI (lampiran laporan).