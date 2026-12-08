"""Fungsi inti untuk aplikasi Streamlit PjBL Machine Learning (Kelompok 5 - Chipmunk).

Semua langkah di sini mengulang persis alur Notebook Tahap 2 dan Tahap 3:
  data mentah -> log(PDRB), log(IKK) -> StandardScaler -> K-Means.
Tidak ada logika baru; aplikasi hanya membuat alur itu bisa dicoba secara interaktif.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_samples, silhouette_score)
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
DATA_XLSX = BASE / "data" / "Data_Tingkat_Kemiskinan.xlsx"
DATA_DICT = BASE / "data" / "data_dictionary.csv"
TABLES = BASE / "tables"
FIGURES = BASE / "figures"

RANDOM_STATE = 42
K_UTAMA = 4
TARGET = "Tingkat_Penduduk_Miskin"
FITUR_ASLI = ["RLS", "IPG", "UHH", "PengeluaranPerKapita", "HLS", "PDRB", "IKK",
              "PengeluaranPerkapita_Rokok"]
FITUR_MODEL = ["RLS", "IPG", "UHH", "PengeluaranPerKapita", "HLS",
               "PDRB_log", "IKK_log", "PengeluaranPerkapita_Rokok"]

# Nama klaster = usulan kelompok (Tahap 3), diurutkan dari tingkat kemiskinan terendah.
NAMA_K4 = ["Maju", "Menengah", "Berkembang", "Sangat tertinggal"]
PALET = ["#7C5CBF", "#E0709A", "#4FB8A0", "#F0A35E", "#5B8FD9", "#B9A3E3",
         "#E8C547", "#A05A8C", "#8c8c8c", "#17a2b8"]


# ---------------------------------------------------------------- data
def load_raw() -> pd.DataFrame:
    return pd.read_excel(DATA_XLSX)


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Matriks fitur model: log pada PDRB dan IKK (keputusan Tahap 2)."""
    X = raw[FITUR_ASLI].copy()
    X["PDRB_log"] = np.log(X.pop("PDRB"))
    X["IKK_log"] = np.log(X.pop("IKK"))
    return X[FITUR_MODEL]


def standardize(X: pd.DataFrame):
    scaler = StandardScaler().fit(X)
    return scaler, scaler.transform(X)


# ---------------------------------------------------------------- model
def warna_klaster(urut_miskin: list) -> dict:
    """Warna menurut peringkat kemiskinan: hijau (terendah) ... merah (tertinggi) untuk k = 4."""
    return {cid: PALET[r % len(PALET)] for r, cid in enumerate(urut_miskin)}


def nama_klaster(k: int, urut_miskin: list) -> dict:
    """Beri nama berdasarkan peringkat kemiskinan (terendah -> tertinggi)."""
    if k == K_UTAMA:
        nama = NAMA_K4
    else:
        nama = [f"Tingkat {i + 1}" + (" (kemiskinan terendah)" if i == 0 else
                                       " (kemiskinan tertinggi)" if i == k - 1 else "")
                for i in range(k)]
    return {cid: nama[r] for r, cid in enumerate(urut_miskin)}


def fit_kmeans(Z, k, init="k-means++", n_init=50, seed=RANDOM_STATE):
    return KMeans(n_clusters=k, init=init, n_init=n_init, random_state=seed).fit(Z)


def metrik(Z, labels) -> dict:
    return {
        "Silhouette": float(silhouette_score(Z, labels)),
        "Davies-Bouldin": float(davies_bouldin_score(Z, labels)),
        "Calinski-Harabasz": float(calinski_harabasz_score(Z, labels)),
    }


def urutan_miskin(labels, miskin) -> list:
    """ID klaster diurutkan dari rata-rata kemiskinan terendah."""
    s = pd.Series(np.asarray(miskin)).groupby(np.asarray(labels)).mean().sort_values()
    return [int(i) for i in s.index]


def profil_satuan_asli(raw: pd.DataFrame, labels) -> pd.DataFrame:
    """Rata-rata tiap indikator per klaster dalam satuan asli (PDRB dan IKK bukan log)."""
    d = raw[FITUR_ASLI + [TARGET]].copy()
    d["Klaster"] = np.asarray(labels)
    out = d.groupby("Klaster").mean()
    out.insert(0, "Jumlah daerah", d.groupby("Klaster").size())
    return out.sort_values(TARGET)


def pca_2d(Z, centroids=None):
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(Z)
    P = pca.transform(Z)
    C = pca.transform(centroids) if centroids is not None else None
    return P, C, pca.explained_variance_ratio_


def silhouette_titik(Z, labels):
    return silhouette_samples(Z, labels)


def hierarchical(Z, k, linkage="ward"):
    return AgglomerativeClustering(n_clusters=k, linkage=linkage).fit(Z).labels_


def ari(a, b) -> float:
    return float(adjusted_rand_score(a, b))


# ------------------------------------------------ K-Means dari nol (Tahap 3, bagian 5)
class KMeansDariNol:
    """K-Means hanya dengan numpy: jarak Euclidean, penugasan, pembaruan centroid, k-means++."""

    def __init__(self, k, n_init=10, max_iter=300, tol=1e-6, random_state=0):
        self.k, self.n_init, self.max_iter, self.tol = k, n_init, max_iter, tol
        self.rng = np.random.default_rng(random_state)

    @staticmethod
    def _jarak2(A, B):
        return ((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2)

    def _init_pp(self, X):
        c = [X[self.rng.integers(len(X))]]
        for _ in range(1, self.k):
            d2 = self._jarak2(X, np.array(c)).min(axis=1)
            c.append(X[self.rng.choice(len(X), p=d2 / d2.sum())])
        return np.array(c)

    def _satu_kali(self, X):
        C = self._init_pp(X)
        for _ in range(self.max_iter):
            lab = self._jarak2(X, C).argmin(axis=1)
            C_baru = np.array([X[lab == j].mean(axis=0) if (lab == j).any() else C[j]
                               for j in range(self.k)])
            geser = np.abs(C_baru - C).max()
            C = C_baru
            if geser < self.tol:
                break
        lab = self._jarak2(X, C).argmin(axis=1)
        inertia = self._jarak2(X, C)[np.arange(len(X)), lab].sum()
        return C, lab, inertia

    def fit(self, X):
        terbaik = None
        for _ in range(self.n_init):
            hasil = self._satu_kali(X)
            if terbaik is None or hasil[2] < terbaik[2]:
                terbaik = hasil
        self.centroids_, self.labels_, self.inertia_ = terbaik
        return self

    def predict(self, X):
        return self._jarak2(X, self.centroids_).argmin(axis=1)


# ---------------------------------------------------------------- prediksi
def siapkan_input(nilai: dict, scaler: StandardScaler) -> np.ndarray:
    """Ubah satu baris indikator (satuan asli) menjadi z-score dengan scaler dari data latih."""
    x = pd.DataFrame([{
        "RLS": nilai["RLS"], "IPG": nilai["IPG"], "UHH": nilai["UHH"],
        "PengeluaranPerKapita": nilai["PengeluaranPerKapita"], "HLS": nilai["HLS"],
        "PDRB_log": np.log(nilai["PDRB"]), "IKK_log": np.log(nilai["IKK"]),
        "PengeluaranPerkapita_Rokok": nilai["PengeluaranPerkapita_Rokok"],
    }])[FITUR_MODEL]
    return scaler.transform(x)
