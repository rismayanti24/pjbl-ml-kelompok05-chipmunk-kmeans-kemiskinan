"""Aplikasi Streamlit - PjBL Machine Learning, Kelompok 5 (Chipmunk), Kelas A.

Pengelompokan 514 kabupaten/kota di Indonesia (2024) berdasarkan delapan indikator
sosial ekonomi dengan K-Means (baseline: Hierarchical Clustering).

Jalankan:  streamlit run app.py
"""
import ast

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

import utils as U

st.set_page_config(page_title="Klaster Kabupaten/Kota - Chipmunk", page_icon="🗺️", layout="wide",
                   initial_sidebar_state="expanded")
sns.set_theme(style="whitegrid", rc={"grid.color": "#E6DDF5", "axes.edgecolor": "#CBB9EA",
                                     "axes.labelcolor": "#2E2252", "text.color": "#2E2252",
                                     "xtick.color": "#4A3F72", "ytick.color": "#4A3F72"})
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11})

from matplotlib.colors import LinearSegmentedColormap
BIRU = "#7C5CBF"   # warna utama (lilac)
PINK = "#E0709A"
MINT = "#4FB8A0"
PEACH = "#F0A35E"
CMAP_DIV = LinearSegmentedColormap.from_list("lilac_pink", [BIRU, "#FFFFFF", PINK])
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&display=swap');
:root {--lilac:#7C5CBF; --lilac-mid:#B79CEB; --pink:#E0709A; --pink-soft:#F7B9D4; --plum:#2E2252;}
.stApp {background: linear-gradient(160deg, #FFF8FC 0%, #F8F0FF 52%, #FEEFF6 100%);}
html, body, .stApp, .stMarkdown, p, li, label, button, input, textarea, h1, h2, h3, h4 {font-family: 'Nunito', sans-serif;}
.block-container {padding-top: 2rem; max-width: 1250px;}
h1 {color: var(--plum); font-weight: 800; letter-spacing: -0.02em;}
h2, h3 {color: var(--plum); font-weight: 700; letter-spacing: -0.01em;}
h2 {padding-bottom: .25rem; border-bottom: 3px solid; border-image: linear-gradient(90deg, #B79CEB, #F7B9D4, rgba(247,185,212,0)) 1;}
.kartu {background: rgba(255,255,255,.92); border: 1px solid rgba(183,156,235,.35); border-left: 5px solid var(--lilac-mid);
    border-radius: 14px; padding: .9rem 1.1rem; margin-bottom: .6rem; box-shadow: 0 6px 18px rgba(160,120,220,.12);}
.kartu b {display:block; font-size: .8rem; color: var(--lilac); font-weight: 700; text-transform: uppercase; letter-spacing: .04em;}
.catatan {border-left: 5px solid var(--pink); padding: .6rem .95rem; background: rgba(247,185,212,.28); border-radius: 10px;}
[data-testid="stMetricValue"] {font-weight: 800; color: var(--lilac);
    background: linear-gradient(90deg, #7C5CBF, #D4569A); -webkit-background-clip: text; background-clip: text;
    -webkit-text-fill-color: transparent; width: fit-content;}
[data-testid="stMetricLabel"] {color: var(--plum); opacity: .8;}
button[kind="primary"], .stButton > button {border-radius: 10px;}
/* kotak info -> lilac (warning/success tetap bawaan agar maknanya jelas) */
div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {
    background: rgba(183,156,235,.20); border-left: 5px solid var(--lilac); border-radius: 10px; color: var(--plum);}
div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) * {color: var(--plum);}

/* ===== sidebar: gradasi lilac -> pink, lebih pekat ===== */
section[data-testid="stSidebar"] {
    background:
        radial-gradient(circle at 88% 6%, rgba(255,255,255,.60) 0, rgba(255,255,255,0) 34%),
        radial-gradient(circle at 8% 94%, rgba(255,150,195,.55) 0, rgba(255,150,195,0) 46%),
        linear-gradient(175deg, #BFA6EE 0%, #D9B3EE 46%, #F5B4D2 100%);
    border-right: 1px solid rgba(124,92,191,.25);}
section[data-testid="stSidebar"] > div, [data-testid="stSidebarContent"] {background: transparent;}
section[data-testid="stSidebar"] h1 {color: var(--plum); font-weight: 800; font-size: 1.7rem; padding-bottom: .5rem;}
section[data-testid="stSidebar"] h1::after {content: ""; display: block; width: 56px; height: 4px; margin-top: .45rem;
    border-radius: 4px; background: linear-gradient(90deg, #7C5CBF, #FFFFFF);}
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"], section[data-testid="stSidebar"] small {color: #4A3A7D; opacity: 1;}
section[data-testid="stSidebar"] button svg {color: var(--plum);}

/* menu: sembunyikan lingkaran radio, item jadi pill */
section[data-testid="stSidebar"] div[role="radiogroup"] {gap: .35rem;}
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    padding: .55rem .9rem; border-radius: 12px; width: 100%; cursor: pointer;
    background: rgba(255,255,255,.38); border: 1px solid rgba(255,255,255,.55);
    transition: background .15s, box-shadow .15s;}
section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {display: none;}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:not([data-testid="stMarkdownContainer"]) {display: none;}
section[data-testid="stSidebar"] div[role="radiogroup"] label p {color: var(--plum); font-weight: 600;}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {background: rgba(255,255,255,.70);}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(90deg, #7C5CBF 0%, #C4569F 100%); border-color: transparent;
    box-shadow: 0 6px 16px rgba(124,92,191,.38);}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {color: #FFFFFF; font-weight: 800;}

section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stRadio"]),
section[data-testid="stSidebar"] [data-testid="stRadio"],
section[data-testid="stSidebar"] [data-testid="stRadioGroup"],
section[data-testid="stSidebar"] div[role="radiogroup"],
section[data-testid="stSidebar"] div[role="radiogroup"] > div {width: 100% !important;}
section[data-testid="stSidebar"] div[role="radiogroup"] label {display: flex; box-sizing: border-box;}
header[data-testid="stHeader"] {background: transparent;}

/* kartu info kecil di bawah menu */
.side-info {margin-top: 1.4rem; padding: .9rem 1rem; border-radius: 14px; background: rgba(255,255,255,.55);
    border: 1px solid rgba(255,255,255,.7); color: var(--plum); font-size: .88rem; line-height: 1.5;}
.side-info b {display: block; font-size: .72rem; letter-spacing: .05em; text-transform: uppercase; color: var(--lilac); margin-bottom: .25rem;}
.side-info span {display: inline-block; margin: .15rem .3rem 0 0; padding: .1rem .55rem; border-radius: 999px;
    background: rgba(124,92,191,.14); font-weight: 700; font-size: .8rem;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# =============================================================== data & model (cache)
@st.cache_data(show_spinner=False)
def muat():
    raw = U.load_raw()
    X = U.build_features(raw)
    scaler, Z = U.standardize(X)
    return raw, X, Z


@st.cache_resource(show_spinner=False)
def muat_scaler():
    raw = U.load_raw()
    X = U.build_features(raw)
    scaler, _ = U.standardize(X)
    return scaler


@st.cache_data(show_spinner="Melatih K-Means...")
def latih(k, init, n_init, seed):
    raw, X, Z = muat()
    km = U.fit_kmeans(Z, k, init, n_init, seed)
    lab = km.labels_
    urut = U.urutan_miskin(lab, raw[U.TARGET])
    return {
        "labels": lab, "centroids": km.cluster_centers_, "inertia": float(km.inertia_),
        "metrik": U.metrik(Z, lab), "urut": urut,
        "nama": U.nama_klaster(k, urut),
        "ukuran": np.bincount(lab).tolist(),
    }


@st.cache_data(show_spinner=False)
def tabel(nama_file):
    return pd.read_csv(U.TABLES / nama_file)


def muat_gambar(nama):
    path = U.FIGURES / nama
    if path.exists():
        st.image(str(path))
    else:
        st.warning(f"Gambar {nama} tidak ditemukan.")


def parse_ukuran(s):
    try:
        return ast.literal_eval(s)
    except Exception:
        return s


def tampil_fig(fig):
    try:
        st.pyplot(fig, width="stretch")
    except TypeError:
        st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def kartu(judul, isi):
    st.markdown(f'<div class="kartu"><b>{judul}</b>{isi}</div>', unsafe_allow_html=True)


raw, X, Z = muat()
UTAMA = latih(U.K_UTAMA, "k-means++", 50, U.RANDOM_STATE)

# =============================================================== sidebar
HALAMAN = ["Beranda", "Data dan EDA", "Pra-pemrosesan", "Eksperimen Model",
           "Evaluasi", "Profil dan Daerah", "Prediksi (Demo)"]
st.sidebar.title("🗺️ Klaster Daerah")
st.sidebar.caption("PjBL Machine Learning · Kelompok 5 (Chipmunk) · Kelas A")
IKON = {"Beranda": "🏠", "Data dan EDA": "📊", "Pra-pemrosesan": "🧹", "Eksperimen Model": "🧪",
        "Evaluasi": "📈", "Profil dan Daerah": "🗺️", "Prediksi (Demo)": "🎯"}
halaman = st.sidebar.radio("Navigasi", HALAMAN, label_visibility="collapsed",
                           format_func=lambda h: f"{IKON[h]}  {h}")
_raw_side, _, _ = muat()
st.sidebar.markdown(
    f'<div class="side-info"><b>Ringkasan proyek</b>'
    f'<span>{len(_raw_side)} daerah</span><span>8 indikator</span><span>k = {U.K_UTAMA}</span><br>'
    f'Data 2024 · K-Means dengan baseline Hierarchical</div>', unsafe_allow_html=True)


# =============================================================== 1. Beranda
def halaman_beranda():
    st.title("Pengelompokan Kabupaten/Kota di Indonesia")
    st.subheader("Berdasarkan indikator sosial ekonomi dengan K-Means")
    st.write("Mengelompokkan **514 kabupaten/kota** (data 2024) berdasarkan **delapan indikator** sosial ekonomi. "
             "Tingkat kemiskinan tidak dipakai saat pengelompokan, hanya untuk memeriksa hasilnya.")

    a, b = st.columns(2)
    with a:
        kartu("Pertanyaan yang dijawab", "Daerah mana saja yang mirip secara sosial ekonomi?")
    with b:
        kartu("Siapa yang butuh hasil ini", "Perencana program daerah dan peneliti.")

    m = UTAMA["metrik"]
    c = st.columns(5)
    c[0].metric("Daerah", len(raw))
    c[1].metric("Fitur klastering", 8)
    c[2].metric("Silhouette", f"{m['Silhouette']:.3f}")
    c[3].metric("Davies-Bouldin", f"{m['Davies-Bouldin']:.3f}")
    c[4].metric("Kestabilan (ARI uji)", "0,914")

    st.markdown("#### Alur kerja")
    alur = ["Data", "EDA", "Pra-proses", "K-Means", "Evaluasi"]
    kol = st.columns(len(alur))
    for i, (kl, nama) in enumerate(zip(kol, alur), start=1):
        kl.markdown(f'<div class="kartu" style="text-align:center"><b>Langkah {i}</b>{nama}</div>',
                    unsafe_allow_html=True)

    with st.expander("Tim dan dosen pengampu"):
        st.table(pd.DataFrame({
            "NIM": ["2401020016", "2401020021", "2401020030", "2401020041", "2401020042"],
            "Nama": ["Dhini Khairunnisa", "Erlinda Amira Putri Sudarmono", "Nikita Arzetty Siregar",
                     "Rismayanti (Ketua)", "Alya Noviyani"]}))
        st.caption("Dosen pengampu: Marisha Pertiwi, S.Tr.Kom., M.Kom.")


def footer():
    st.divider()
    st.caption("Sumber data: BPS via Kaggle (ranataliaselvira) · Lisensi CC0 · "
               "Hanya demonstrasi model, bukan alat kebijakan.")


# =============================================================== 2. Data dan EDA
def halaman_eda():
    st.title("Data dan Eksplorasi (EDA)")
    st.caption("Sumber: Kaggle (ranataliaselvira), bersumber dari BPS · Lisensi CC0 · Diakses 2 Desember 2026")

    t1, t2, t3, t4, t5 = st.tabs(["Data", "Statistik", "Sebaran dan pencilan", "Korelasi", "Kualitas data"])

    with t1:
        c = st.columns(3)
        c[0].metric("Baris", raw.shape[0])
        c[1].metric("Kolom", raw.shape[1])
        c[2].metric("Fitur klastering", 8)
        cari = st.text_input("Cari daerah", placeholder="mis. Tanjung Pinang")
        tampil = raw[raw["Kabupaten_Kota"].str.contains(cari, case=False, regex=False)] if cari else raw
        st.dataframe(tampil, hide_index=True)
        st.markdown("**Kamus data**")
        st.dataframe(pd.read_csv(U.DATA_DICT), hide_index=True)
        st.caption("Satuan PengeluaranPerKapita, PDRB, dan PengeluaranPerkapita_Rokok tidak dijelaskan di sumber, "
                   "jadi disebut sebagai satuan data.")

    with t2:
        kol = [U.TARGET] + U.FITUR_ASLI
        d = raw[kol].describe().T[["mean", "50%", "std", "min", "max"]]
        d.columns = ["Rata-rata", "Median", "Std", "Min", "Maks"]
        d["Skewness"] = raw[kol].skew()
        st.dataframe(d.style.format("{:,.2f}"))
        st.markdown(
            "**Cara membaca:** skewness mendekati 0 berarti simetris; di atas sekitar 1 berarti ada ekor panjang ke kanan. "
            "PDRB (±5,9) dan IKK (±5,7) sangat miring: rata-rata PDRB jauh di atas mediannya, "
            "tanda ada beberapa daerah dengan nilai sangat besar.")

    with t3:
        var = st.selectbox("Variabel", [U.TARGET] + U.FITUR_ASLI)
        a, b = st.columns(2)
        with a:
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            sns.histplot(raw[var], bins=30, kde=True, ax=ax, color=BIRU)
            ax.set_title(f"Distribusi {var}")
            ax.set_xlabel("")
            tampil_fig(fig)
        with b:
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            sns.boxplot(x=raw[var], ax=ax, color="#CDBBEE")
            ax.set_title(f"Boxplot {var}")
            ax.set_xlabel("")
            tampil_fig(fig)
        q1, q3 = raw[var].quantile(.25), raw[var].quantile(.75)
        iqr = q3 - q1
        mask = (raw[var] < q1 - 1.5 * iqr) | (raw[var] > q3 + 1.5 * iqr)
        st.write(f"Pencilan menurut aturan IQR: **{int(mask.sum())}** dari {len(raw)} daerah.")
        with st.expander("Lihat 10 nilai tertinggi"):
            st.dataframe(raw.nlargest(10, var)[["Kabupaten_Kota", var]], hide_index=True)
        st.info("Pencilan **tidak dihapus**: daerah-daerah itu nyata (mis. kota besar dengan PDRB tinggi, "
                "kabupaten Papua dengan IKK tinggi) dan perlu ikut dikelompokkan. Pengaruhnya dikurangi dengan log.")

    with t4:
        kol = [U.TARGET] + U.FITUR_ASLI
        kor = raw[kol].corr()
        a, b = st.columns([3, 2])
        with a:
            fig, ax = plt.subplots(figsize=(7, 5.6))
            sns.heatmap(kor, annot=True, fmt=".2f", cmap=CMAP_DIV, center=0, vmin=-1, vmax=1,
                        square=True, ax=ax, annot_kws={"size": 10})
            ax.set_title("Korelasi Pearson")
            tampil_fig(fig)
        with b:
            kt = kor[U.TARGET].drop(U.TARGET).sort_values()
            fig, ax = plt.subplots(figsize=(5, 4))
            kt.plot(kind="barh", ax=ax, color=[PINK if v > 0 else BIRU for v in kt])
            ax.set_title("Korelasi dengan kemiskinan")
            tampil_fig(fig)
        st.markdown(
            "- Pengeluaran per kapita (−0,66), UHH (−0,56), dan RLS (−0,54) berkorelasi **negatif** dengan kemiskinan; "
            "IKK **positif** (0,56).\n"
            "- RLS dan HLS sangat berkaitan (0,78): pendidikan bisa \"terhitung dua kali\" dalam jarak K-Means. "
            "Pengaruhnya diuji di halaman *Evaluasi → Sensitivitas fitur*.")

    with t5:
        c = st.columns(3)
        c[0].metric("Data kosong", int(raw.isna().sum().sum()))
        c[1].metric("Baris duplikat", int(raw.duplicated().sum()))
        c[2].metric("Nama daerah unik", f"{raw['Kabupaten_Kota'].nunique()} dari {len(raw)}")
        st.write("Data bersih, jadi tidak ada imputasi atau penghapusan baris. "
                 "Jumlah baris (514) dan fitur (8) memenuhi syarat minimum tugas (500 baris, 5 fitur).")


# =============================================================== 3. Pra-pemrosesan
def halaman_praproses():
    st.title("Pra-pemrosesan")
    st.markdown("Keputusan pra-pemrosesan dan alasannya (dari Notebook Tahap 2).")
    daftar = [
        ("Tidak ada imputasi/penghapusan baris", "Tidak ada data kosong dan duplikat"),
        ("Pencilan tidak dihapus", "Daerah-daerah tersebut nyata dan perlu ikut dikelompokkan"),
        ("Log pada PDRB dan IKK", "Skewness ±5,9 dan ±5,7; log menekan pengaruh nilai ekstrem pada jarak"),
        ("Standarisasi 8 fitur", "K-Means berbasis jarak, skala fitur sangat berbeda"),
        ("Kemiskinan bukan fitur", "Dipakai hanya untuk menilai apakah klaster masuk akal"),
        ("Semua 8 fitur dipertahankan", "Pengaruh fitur berkaitan (RLS-HLS) diuji di Tahap 3"),
        ("Analisis utama pada seluruh data", "Tujuan klastering menggambarkan seluruh daerah"),
        ("Validasi 80/20 berulang 30 kali", "Mencegah kebocoran data dan menguji kestabilan klaster"),
    ]
    with st.container(border=True):
        for no, (keputusan, alasan) in enumerate(daftar, start=1):
            st.markdown(f"✅ **{no}. {keputusan}**  \n<span style='opacity:.75;font-size:.9rem'>{alasan}</span>",
                        unsafe_allow_html=True)
    st.success("**Tanpa kebocoran data:** pada validasi, scaler dan K-Means hanya dipelajari dari data latih.")

    st.markdown("### Efek transformasi log")
    v = st.radio("Variabel", ["PDRB", "IKK"], horizontal=True)
    log_v = np.log(raw[v])
    a, b = st.columns(2)
    with a:
        fig, ax = plt.subplots(figsize=(5.5, 3.5))
        sns.histplot(raw[v], bins=30, kde=True, ax=ax, color=PINK)
        ax.set_title(f"{v} asli (skewness {raw[v].skew():.2f})")
        ax.set_xlabel("")
        tampil_fig(fig)
    with b:
        fig, ax = plt.subplots(figsize=(5.5, 3.5))
        sns.histplot(log_v, bins=30, kde=True, ax=ax, color=BIRU)
        ax.set_title(f"{v} setelah log (skewness {log_v.skew():.2f})")
        ax.set_xlabel("")
        tampil_fig(fig)
    st.caption("IKK masih agak miring setelah log karena beberapa daerah di Papua (mis. Puncak) bernilai sangat tinggi.")

    st.markdown("### Standarisasi")
    st.latex(r"z = \dfrac{x - \bar{x}}{s}")
    st.write("Setelah standarisasi, tiap fitur berrata-rata 0 dan simpangan baku 1, sehingga tidak ada fitur yang "
             "mendominasi jarak hanya karena angkanya besar.")
    a, b = st.columns(2)
    with a:
        st.markdown("**Sebelum** (nilai fitur model, satuan asli/log)")
        st.dataframe(X.describe().T[["mean", "std", "min", "max"]].style.format("{:,.2f}"))
    with b:
        st.markdown("**Sesudah** (z-score)")
        zz = pd.DataFrame(Z, columns=U.FITUR_MODEL)
        st.dataframe(zz.describe().T[["mean", "std", "min", "max"]].style.format("{:,.2f}"))

    st.markdown("### Mencegah kebocoran data")
    st.markdown(
        "Standarisasi untuk **analisis utama** dipelajari dari seluruh 514 daerah karena tujuannya menggambarkan semua daerah. "
        "Untuk **validasi**, data dibagi 80% latih dan 20% uji; `StandardScaler` dan K-Means hanya dipelajari dari data latih, "
        "lalu data uji hanya di-*transform* dan di-*predict*. Pembagian diulang 30 kali.")
    n_split = st.slider("Coba satu pembagian (nomor acak)", 0, 29, 0)
    from sklearn.model_selection import ShuffleSplit
    from sklearn.preprocessing import StandardScaler
    tr, te = list(ShuffleSplit(n_splits=30, test_size=0.2, random_state=U.RANDOM_STATE).split(X))[n_split]
    sc = StandardScaler().fit(X.iloc[tr])
    bukti = pd.DataFrame({"Rata-rata latih": sc.transform(X.iloc[tr]).mean(axis=0),
                          "Rata-rata uji": sc.transform(X.iloc[te]).mean(axis=0)}, index=U.FITUR_MODEL)
    st.write(f"Latih: **{len(tr)}** daerah · Uji: **{len(te)}** daerah · Irisan: **{len(set(tr) & set(te))}**")
    st.dataframe(bukti.style.format("{:.3f}"))
    st.caption("Rata-rata latih tepat 0 karena scaler dipelajari dari data itu; rata-rata uji tidak persis 0, "
               "tanda data uji tidak ikut menentukan aturan standarisasi.")


# =============================================================== 4. Eksperimen Model
def halaman_eksperimen():
    st.title("Eksperimen Model")
    st.markdown("Ubah hiperparameter dan lihat hasilnya langsung. Pengaturan bawaan = model utama Tahap 3.")

    with st.container(border=True):
        st.markdown("**Pengaturan K-Means**")
        p = st.columns(4)
        k = p[0].slider("Jumlah klaster (k)", 2, 10, U.K_UTAMA)
        init = p[1].selectbox("init", ["k-means++", "random"])
        n_init = p[2].select_slider("n_init", [1, 5, 10, 20, 50], value=50)
        seed = p[3].number_input("random_state", 0, 9999, U.RANDOM_STATE, step=1)

    h = latih(k, init, int(n_init), int(seed))
    lab = h["labels"]
    nama = h["nama"]

    c = st.columns(5)
    c[0].metric("Silhouette", f"{h['metrik']['Silhouette']:.3f}", help="Makin besar makin baik (−1 sampai 1)")
    c[1].metric("Davies-Bouldin", f"{h['metrik']['Davies-Bouldin']:.3f}", help="Makin kecil makin baik")
    c[2].metric("Calinski-Harabasz", f"{h['metrik']['Calinski-Harabasz']:.1f}", help="Makin besar makin baik")
    c[3].metric("Inertia", f"{h['inertia']:,.1f}")
    c[4].metric("Klaster terbesar", f"{max(h['ukuran']) / len(lab):.0%}")
    if h["metrik"]["Silhouette"] < 0.26:
        st.markdown('<div class="catatan">Silhouette di bawah 0,26: struktur klaster <b>lemah</b>. Daerah di Indonesia lebih '
                    'mirip kontinum daripada kelompok yang terpisah tegas. Ini temuan jujur proyek, bukan kesalahan aplikasi.</div>',
                    unsafe_allow_html=True)

    t1, t2, t3, t4 = st.tabs(["Peta klaster (PCA)", "Profil", "Bandingkan baseline", "K-Means dari nol"])

    with t1:
        warna = U.warna_klaster(h["urut"])
        P, C, var = U.pca_2d(Z, h["centroids"])
        fig, ax = plt.subplots(figsize=(8, 5.6))
        for cid in h["urut"]:
            m = lab == cid
            ax.scatter(P[m, 0], P[m, 1], s=24, color=warna[cid], alpha=.8,
                       label=f"{cid} · {nama[cid]} ({m.sum()})", edgecolor="none")
        ax.scatter(C[:, 0], C[:, 1], marker="X", s=190, c="black", label="Centroid")
        ax.set_xlabel(f"PC1 ({var[0]:.0%})")
        ax.set_ylabel(f"PC2 ({var[1]:.0%})")
        ax.legend(title="Klaster", fontsize=8)
        ax.set_title("Sebaran daerah pada dua komponen utama")
        tampil_fig(fig)
        st.caption(f"Dua komponen menangkap {var.sum():.0%} varians; gambar 2D hanya ringkasan, klastering tetap di 8 dimensi. "
                   "Tumpang tindih di gambar tidak otomatis berarti tumpang tindih di 8 dimensi.")

    with t2:
        prof = U.profil_satuan_asli(raw, lab)
        prof.insert(0, "Nama", [nama[i] for i in prof.index])
        st.dataframe(prof.style.format({c: "{:,.2f}" for c in prof.columns if c not in ("Nama", "Jumlah daerah")}))
        z = pd.DataFrame(Z, columns=U.FITUR_MODEL)
        z["Klaster"] = lab
        zm = z.groupby("Klaster").mean().loc[h["urut"]]
        zm.index = [f"{i} · {nama[i]}" for i in zm.index]
        fig, ax = plt.subplots(figsize=(9, 0.6 * k + 1.6))
        sns.heatmap(zm, annot=True, fmt=".2f", cmap=CMAP_DIV, center=0, ax=ax, annot_kws={"size": 10})
        ax.set_title("Rata-rata z-score per klaster (merah = di atas rata-rata nasional; urut kemiskinan naik)")
        ax.set_ylabel("")
        tampil_fig(fig)
        if k != U.K_UTAMA:
            st.caption("Nama klaster hanya diberikan untuk k = 4 (usulan kelompok); selain itu klaster diurutkan menurut kemiskinan.")

    with t3:
        link = st.selectbox("Linkage Hierarchical", ["ward", "complete", "average", "single"])
        lab_h = U.hierarchical(Z, k, link)
        mh = U.metrik(Z, lab_h)
        tb = pd.DataFrame({
            "K-Means": {**h["metrik"], "ARI vs K-Means": 1.0, "Ukuran klaster": str(sorted(h["ukuran"], reverse=True))},
            f"Hierarchical ({link})": {**mh, "ARI vs K-Means": U.ari(lab, lab_h),
                                       "Ukuran klaster": str(sorted(np.bincount(lab_h).tolist(), reverse=True))},
        })
        st.dataframe(tb)
        if link in ("average", "single"):
            st.warning("Linkage average/single sering tampak 'lebih baik' di Silhouette, tetapi menyesatkan: "
                       "menghasilkan satu klaster raksasa dan klaster berisi 1 daerah. Pembanding yang adil adalah **Ward**.")
        else:
            st.caption("Ward menghasilkan klaster berukuran seimbang seperti K-Means, jadi pembanding yang adil.")

    with t4:
        st.markdown("Inti K-Means (jarak Euclidean, penugasan, pembaruan centroid, inisialisasi k-means++) ditulis ulang "
                    "dengan numpy dan dibandingkan dengan scikit-learn.")
        if st.button("Jalankan K-Means dari nol"):
            with st.spinner("Menghitung..."):
                kn = U.KMeansDariNol(k, n_init=int(n_init), random_state=int(seed)).fit(Z)
            a, b = st.columns(2)
            a.metric("Inertia dari nol", f"{kn.inertia_:,.2f}")
            b.metric("Inertia scikit-learn", f"{h['inertia']:,.2f}")
            st.metric("ARI (dari nol vs scikit-learn)", f"{U.ari(lab, kn.labels_):.4f}",
                      help="1,0 berarti pengelompokan identik")
            st.caption("Pada n_init besar kedua versi menemukan minimum yang sama (ARI = 1,0); "
                       "pada n_init kecil hasil bisa berbeda tipis karena urutan bilangan acak berbeda.")


# =============================================================== 5. Evaluasi
def halaman_evaluasi():
    st.title("Evaluasi")
    st.info("**Temuan utama:** k = 4 dipilih demi keterbacaan, meski k = 3 punya Silhouette lebih tinggi "
            "(0,253 dibanding 0,203). Semua Silhouette di bawah 0,26, jadi struktur klaster tergolong lemah.")
    g = st.tabs(["Pemilihan k", "Tuning hiperparameter", "Perbandingan baseline", "Kestabilan dan sensitivitas"])
    t = [None] * 6
    with g[0]:
        t[0] = st.container()
    with g[1]:
        t[1] = st.container()
    with g[2]:
        t[2] = st.container()
    with g[3]:
        st.subheader("Validasi 30 pembagian")
        t[3] = st.container()
        st.subheader("Sensitivitas fitur")
        t[4] = st.container()
        st.subheader("k = 3 vs k = 4")
        t[5] = st.container()

    with t[0]:
        d = tabel("01_pemilihan_k.csv")
        fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
        ax[0].plot(d["k"], d["Inertia"], "o-", color=BIRU); ax[0].set_title("Elbow (inertia)")
        ax[1].plot(d["k"], d["Silhouette"], "o-", color=MINT); ax[1].set_title("Silhouette (makin besar makin baik)")
        ax[2].plot(d["k"], d["Davies-Bouldin"], "o-", color=PINK); ax[2].set_title("Davies-Bouldin (makin kecil makin baik)")
        for a in ax:
            a.set_xlabel("k")
            a.axvline(U.K_UTAMA, color="gray", ls="--", lw=1)
        tampil_fig(fig)
        st.dataframe(d.set_index("k").style.format({"Inertia": "{:,.1f}", "Silhouette": "{:.3f}",
                                                    "Davies-Bouldin": "{:.3f}", "Calinski-Harabasz": "{:.1f}"}))
        st.markdown(
            "- **k = 3** unggul di tiga metrik sekaligus (Silhouette 0,253; DB 1,242; CH 174,6).\n"
            "- Kurva Elbow tidak punya siku tajam: mendukung k kecil (3 atau 4) tetapi tidak menunjuk satu angka.\n"
            "- Semua Silhouette < 0,26: struktur klaster lemah. Garis putus-putus = k yang dipilih (4).")

    with t[1]:
        d = tabel("02_tuning_hiperparameter.csv")
        st.markdown("Grid: **k** ∈ {2..6} × **init** ∈ {k-means++, random} × **n_init** ∈ {1, 10, 50}; "
                    "tiap kombinasi dijalankan dengan 10 `random_state` (0-9) untuk melihat kestabilan.")
        kpilih = st.multiselect("Filter k", sorted(d["k"].unique()), default=[3, 4])
        dd = d[d["k"].isin(kpilih)] if kpilih else d
        st.dataframe(dd.style.format({c: "{:.4f}" for c in dd.columns if c not in ("k", "init", "n_init")}),
                     hide_index=True)
        st.markdown(
            "- **Hati-hati dengan k = 2 dan n_init = 1**: Silhouette rata-rata tampak tinggi (0,367) tetapi std sangat besar (0,167). "
            "Itu tanda ketidakstabilan, bukan model bagus.\n"
            "- Untuk k = 3 dan 4, pengaruh `init` kecil; yang menentukan kestabilan adalah `n_init`.\n"
            "- **Pilihan:** `k-means++`, `n_init = 50` (std inertia mendekati 0: semua seed menemukan solusi yang sama).")

    with t[2]:
        d = tabel("03_perbandingan_metode.csv").copy()
        d["Ukuran klaster"] = d["Ukuran klaster"].map(lambda s: str(parse_ukuran(s)))
        st.dataframe(d.set_index("Metode").style.format({"Silhouette": "{:.3f}", "Davies-Bouldin": "{:.3f}",
                                                         "Calinski-Harabasz": "{:.1f}", "ARI vs K-Means": "{:.3f}"}))
        st.warning("Average dan single tampak sangat baik tetapi menyesatkan: satu klaster berisi 498 atau 511 daerah dan sisanya "
                   "hanya 1-8 daerah. Pembanding yang adil adalah **Ward**: K-Means lebih baik di ketiga metrik "
                   "(Silhouette 0,203 vs 0,167; DB 1,453 vs 1,507; CH 165,1 vs 140,5).")
        st.markdown("**Ward vs K-Means untuk tiap k**")
        w = tabel("04_ward_vs_kmeans_per_k.csv")
        fig, ax = plt.subplots(figsize=(7, 3.4))
        ax.plot(w["k"], w["Sil. K-Means"], "o-", label="K-Means", color=BIRU)
        ax.plot(w["k"], w["Sil. Ward"], "s--", label="Ward", color=PINK)
        ax.set_xlabel("k"); ax.set_ylabel("Silhouette"); ax.legend()
        tampil_fig(fig)
        st.dataframe(w.set_index("k").style.format({c: "{:.3f}" for c in w.columns if c not in ("k", "Ukuran Ward", "Ukuran K-Means")}))
        with st.expander("Dendrogram (Ward)"):
            muat_gambar("07_dendrogram.png")

    with t[3]:
        d = tabel("05_validasi_30_split.csv")
        c = st.columns(4)
        c[0].metric("ARI uji rata-rata", f"{d['ARI uji vs model penuh'].mean():.3f}")
        c[1].metric("ARI uji minimum", f"{d['ARI uji vs model penuh'].min():.3f}")
        c[2].metric("Silhouette latih", f"{d['Silhouette latih'].mean():.3f}")
        c[3].metric("Silhouette uji", f"{d['Silhouette uji'].mean():.3f}")
        fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
        ax[0].plot(d["split"], d["Silhouette latih"], "o-", label="latih", color=BIRU, ms=3)
        ax[0].plot(d["split"], d["Silhouette uji"], "s-", label="uji", color=PEACH, ms=3)
        ax[0].set_title("Silhouette latih vs uji"); ax[0].legend(); ax[0].set_xlabel("pembagian")
        ax[1].bar(d["split"], d["ARI uji vs model penuh"], color=BIRU)
        ax[1].set_ylim(0, 1.05); ax[1].set_title("ARI uji vs model penuh"); ax[1].set_xlabel("pembagian")
        tampil_fig(fig)
        st.markdown("Silhouette latih dan uji tidak berbeda jauh dan ARI tinggi, jadi **tidak ada tanda overfitting** dan klaster stabil. "
                    "Satu pembagian (nomor 30) hanya mengisi 3 klaster di data uji karena klaster Papua kecil (18 daerah).")
        with st.expander("Tabel lengkap"):
            st.dataframe(d, hide_index=True)

    with t[4]:
        d = tabel("07_sensitivitas_fitur.csv").copy()
        d["Ukuran klaster"] = d["Ukuran klaster"].map(lambda s: str(parse_ukuran(s)))
        st.dataframe(d.set_index("Skenario").style.format({"Silhouette": "{:.3f}", "Davies-Bouldin": "{:.3f}", "ARI vs model utama": "{:.3f}"}))
        fig, ax = plt.subplots(figsize=(8, 3))
        dd = d.iloc[1:]
        ax.barh(dd["Skenario"], dd["ARI vs model utama"], color=BIRU)
        ax.set_xlim(0, 1); ax.set_xlabel("ARI terhadap model utama (makin rendah = fitur makin menentukan)")
        ax.invert_yaxis()
        tampil_fig(fig)
        st.markdown("Membuang HLS (ARI 0,875) atau IKK (0,946) hampir tidak mengubah hasil. **PDRB_log paling menentukan** "
                    "(ARI turun ke 0,458), sehingga klaster sebagian menggambarkan skala ekonomi daerah, bukan hanya kesejahteraan penduduk.")

    with t[5]:
        d = tabel("08_banding_k3_k4.csv").copy()
        d["Ukuran klaster"] = d["Ukuran klaster"].map(lambda s: str(parse_ukuran(s)))
        st.dataframe(d.set_index("k").T)
        st.markdown(
            "**Dikorbankan dengan k = 4:** Silhouette 0,253 → 0,203; DB 1,242 → 1,453.  \n"
            "**Didapat:** klaster terbesar turun dari 69% ke 42%, kestabilan sedikit lebih baik (ARI 0,914 vs 0,901), "
            "dan pemisahan kemiskinan lebih jelas (Kruskal-Wallis H 177,6 vs 131,6).  \n"
            "Kelompok memilih k = 4 untuk keterbacaan, dengan catatan terbuka bahwa k = 3 lebih unggul pada metrik internal.")


# =============================================================== 6. Profil dan Daerah
def halaman_profil():
    st.title("Profil Klaster dan Jelajah Daerah")
    st.info("**Temuan utama:** median kemiskinan naik rapi mengikuti urutan klaster (6,2% → 8,7% → 13,7% → 33,1%), "
            "jadi klaster masuk akal secara substansi. Ini bukan bukti sebab-akibat.")
    lab, nama = UTAMA["labels"], UTAMA["nama"]
    urut = UTAMA["urut"]
    warna = U.warna_klaster(urut)
    hasil = pd.DataFrame({"Kabupaten_Kota": raw["Kabupaten_Kota"], "Klaster": lab,
                          "Nama klaster": [nama[i] for i in lab],
                          U.TARGET: raw[U.TARGET],
                          "Silhouette titik": U.silhouette_titik(Z, lab)})

    t1, t2, t3 = st.tabs(["Profil klaster", "Cari daerah", "Daerah perbatasan"])

    with t1:
        cols = st.columns(len(urut))
        prof = U.profil_satuan_asli(raw, lab)
        deskripsi = {
            "Maju": "Capaian tertinggi hampir semua indikator; PDRB rata-rata terbesar.",
            "Menengah": "Capaian di tengah; pengeluaran rokok per kapita paling tinggi.",
            "Berkembang": "Pendidikan mirip Menengah, tetapi UHH, pengeluaran, dan PDRB jauh lebih rendah.",
            "Sangat tertinggal": "RLS hanya ±4,3 tahun, IKK sangat tinggi; seluruhnya di Tanah Papua.",
        }
        for col, cid in zip(cols, urut):
            with col, st.container(border=True):
                st.markdown(f"<div style='font-weight:600;font-size:1.05rem;color:{warna[cid]}'>● {nama[cid]}</div>",
                            unsafe_allow_html=True)
                st.metric("Jumlah daerah", int(prof.loc[cid, "Jumlah daerah"]))
                st.metric("Kemiskinan rata-rata", f"{prof.loc[cid, U.TARGET]:.1f}%")
                st.caption(deskripsi[nama[cid]])
        st.markdown("**Rata-rata indikator per klaster (satuan asli)**")
        p2 = prof.copy()
        p2.insert(0, "Nama", [nama[i] for i in p2.index])
        st.dataframe(p2.style.format({c: "{:,.2f}" for c in p2.columns if c not in ("Nama", "Jumlah daerah")}))
        a, b = st.columns(2)
        with a:
            z = pd.DataFrame(Z, columns=U.FITUR_MODEL)
            z["Klaster"] = lab
            zm = z.groupby("Klaster").mean().loc[urut]
            zm.index = [nama[i] for i in zm.index]
            fig, ax = plt.subplots(figsize=(7, 3.4))
            sns.heatmap(zm, annot=True, fmt=".2f", cmap=CMAP_DIV, center=0, ax=ax, annot_kws={"size": 10})
            ax.set_title("Rata-rata z-score per klaster")
            ax.set_ylabel("")
            tampil_fig(fig)
        with b:
            fig, ax = plt.subplots(figsize=(6, 3.4))
            sns.boxplot(x=hasil["Nama klaster"], y=hasil[U.TARGET], order=[nama[i] for i in urut],
                        palette=[warna[i] for i in urut], ax=ax, hue=hasil["Nama klaster"], legend=False)
            ax.set_xlabel(""); ax.set_ylabel("Tingkat penduduk miskin (%)")
            ax.set_title("Kemiskinan per klaster (bukan fitur)")
            plt.setp(ax.get_xticklabels(), fontsize=8)
            tampil_fig(fig)
        st.markdown(
            "Median kemiskinan naik rapi mengikuti urutan klaster (6,2% → 8,7% → 13,7% → 33,1%); Kruskal-Wallis H = 177,6, "
            "ε² = 0,34. Klaster **masuk akal**, tetapi bukan bukti sebab-akibat, dan validasi ini tidak sepenuhnya independen "
            "karena kemiskinan berkorelasi dengan beberapa fitur. Nama klaster adalah usulan kelompok, bukan label resmi.")

    with t2:
        a, b = st.columns([2, 1])
        cari = a.text_input("Cari kabupaten/kota", placeholder="mis. Tanjung Pinang, Batam, Puncak")
        filt = b.multiselect("Filter klaster", [nama[i] for i in urut], default=[])
        d = hasil
        if cari:
            d = d[d["Kabupaten_Kota"].str.contains(cari, case=False, regex=False)]
        if filt:
            d = d[d["Nama klaster"].isin(filt)]
        st.write(f"{len(d)} daerah")
        st.dataframe(d.sort_values("Kabupaten_Kota"), hide_index=True,
                     column_config={"Silhouette titik": st.column_config.NumberColumn(format="%.3f"),
                                    U.TARGET: st.column_config.NumberColumn(format="%.2f")})
        st.download_button("Unduh hasil klaster (CSV)", hasil.to_csv(index=False).encode("utf-8"),
                           file_name="hasil_klaster_kmeans.csv", mime="text/csv")

    with t3:
        st.markdown("Silhouette titik mendekati 0 atau negatif berarti daerah berada di **perbatasan** klaster. "
                    "Pada penerapan nyata sebaiknya diperlakukan sebagai 'perbatasan', bukan dipaksa ke satu label.")
        batas = st.slider("Tampilkan daerah dengan Silhouette titik ≤", -0.2, 0.2, 0.0, 0.01)
        lemah = hasil[hasil["Silhouette titik"] <= batas].sort_values("Silhouette titik")
        st.write(f"**{len(lemah)}** dari {len(hasil)} daerah ({len(lemah) / len(hasil):.1%})")
        a, b = st.columns([2, 1])
        a.dataframe(lemah, hide_index=True,
                    column_config={"Silhouette titik": st.column_config.NumberColumn(format="%.3f")})
        b.dataframe(lemah.groupby("Nama klaster").size().rename("Jumlah").reset_index(), hide_index=True)
        st.caption("Pada batas 0: 27 daerah (5,3%), terbanyak di klaster Berkembang (zona peralihan paling longgar).")


# =============================================================== 7. Prediksi
def halaman_prediksi():
    st.title("Prediksi Klaster (Demo)")
    st.markdown("Masukkan delapan indikator sebuah daerah. Model utama (K-Means, k = 4) menaruhnya ke klaster dengan "
                "**centroid terdekat**. Data baru distandarisasi dengan scaler dari 514 daerah, persis seperti saat pelatihan.")

    scaler = muat_scaler()
    cent = UTAMA["centroids"]
    nama, urut = UTAMA["nama"], UTAMA["urut"]
    warna = U.warna_klaster(urut)

    pilihan = ["Median nasional"] + sorted(raw["Kabupaten_Kota"].tolist())
    preset = st.selectbox("Isi nilai awal dari", pilihan,
                          help="Pilih sebuah daerah untuk mengisi form dengan datanya, lalu ubah nilainya.")
    if preset == "Median nasional":
        awal = raw[U.FITUR_ASLI].median()
    else:
        awal = raw.loc[raw["Kabupaten_Kota"] == preset, U.FITUR_ASLI].iloc[0]

    label = {"RLS": "RLS (tahun)", "IPG": "IPG", "UHH": "UHH (tahun)",
             "PengeluaranPerKapita": "Pengeluaran per kapita", "HLS": "HLS (tahun)",
             "PDRB": "PDRB", "IKK": "IKK", "PengeluaranPerkapita_Rokok": "Pengeluaran rokok per kapita"}
    nilai = {}
    with st.form("form_prediksi"):
        kolom = st.columns(4)
        for i, f in enumerate(U.FITUR_ASLI):
            lo, hi = float(raw[f].min()), float(raw[f].max())
            with kolom[i % 4]:
                nilai[f] = st.number_input(label[f], min_value=1e-6, value=float(awal[f]),
                                           step=(hi - lo) / 200, format="%.2f",
                                           key=f"in_{f}_{preset}", help=f"Rentang data: {lo:,.2f} - {hi:,.2f}")
        st.form_submit_button("Prediksi klaster", type="primary")
    luar = [label[f] for f in U.FITUR_ASLI if not (raw[f].min() <= nilai[f] <= raw[f].max())]
    if luar:
        st.warning("Di luar rentang data latih: " + ", ".join(luar) + ". Prediksi tetap dihitung, tetapi kurang dapat diandalkan (ekstrapolasi).")

    z = U.siapkan_input(nilai, scaler)
    jarak = np.sqrt(((z[:, None, :] - cent[None, :, :]) ** 2).sum(axis=2))[0]
    pred = int(jarak.argmin())
    urutan = np.argsort(jarak)
    j1, j2 = jarak[urutan[0]], jarak[urutan[1]]
    rasio = j1 / j2

    st.divider()
    a, b = st.columns([1, 2])
    with a:
        st.markdown("### Hasil")
        st.markdown(f"<div style='font-size:2rem;font-weight:700;color:{warna[pred]}'>{nama[pred]}</div>",
                    unsafe_allow_html=True)
        st.write(f"Klaster **{pred}** · jarak ke centroid {j1:.2f}")
        if rasio > 0.8:
            st.markdown(f'<div class="catatan">Daerah ini <b>di perbatasan</b> dengan klaster <b>{nama[int(urutan[1])]}</b> '
                        f'(jarak {j2:.2f}; rasio {rasio:.2f}). Penempatannya tidak tegas.</div>', unsafe_allow_html=True)
        else:
            st.success(f"Cukup jelas: jarak ke klaster terdekat kedua ({nama[int(urutan[1])]}) = {j2:.2f}.")
        if preset != "Median nasional":
            asli = int(UTAMA["labels"][raw.index[raw["Kabupaten_Kota"] == preset][0]])
            st.caption(f"Klaster {preset} pada hasil Tahap 3: {nama[asli]}"
                       + (" (sama)." if asli == pred else " (berbeda karena nilai diubah)."))
    with b:
        fig, ax = plt.subplots(figsize=(7, 3))
        urut_j = [i for i in urut]
        ax.barh([nama[i] for i in urut_j], [jarak[i] for i in urut_j],
                color=[warna[i] if i == pred else "#DDD3EE" for i in urut_j])
        ax.set_xlabel("Jarak ke centroid (ruang z-score; makin kecil makin dekat)")
        ax.invert_yaxis()
        tampil_fig(fig)

    st.markdown("**Profil z-score input dibanding centroid klaster terpilih**")
    prof = pd.DataFrame({"Input": z[0], f"Centroid {nama[pred]}": cent[pred]}, index=U.FITUR_MODEL)
    fig, ax = plt.subplots(figsize=(9, 3.2))
    prof.plot(kind="bar", ax=ax, color=["#2E2252", warna[pred]], width=.75)
    ax.axhline(0, color="gray", lw=.8)
    ax.set_ylabel("z-score"); plt.setp(ax.get_xticklabels(), rotation=25, ha="right", fontsize=8)
    tampil_fig(fig)
    st.caption("Ini hanya demonstrasi model, bukan alat kebijakan. Klaster hanya menggambarkan kemiripan indikator, "
           "bukan penyebab kemiskinan.")


# =============================================================== router
{
    "Beranda": halaman_beranda,
    "Data dan EDA": halaman_eda,
    "Pra-pemrosesan": halaman_praproses,
    "Eksperimen Model": halaman_eksperimen,
    "Evaluasi": halaman_evaluasi,
    "Profil dan Daerah": halaman_profil,
    "Prediksi (Demo)": halaman_prediksi,
}[halaman]()
footer()