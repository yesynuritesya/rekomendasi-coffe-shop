
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

# Konfigurasi halaman
st.set_page_config(
    page_title="Rekomendasi Coffee Shop Genteng",
    page_icon="☕",
    layout="wide"
)

# Judul aplikasi
st.title("Rekomendasi Coffee Shop Genteng")
st.write(
    "Temukan coffee shop di Kecamatan Genteng "
    "berdasarkan preferensi kamu."
)

# Lokasi dataset
DATA_FILE = Path(__file__).parent / "data_coffee_shop.xlsx"

# Batas normalisasi berdasarkan dataset
PRICE_MIN = 10000
PRICE_MAX = 185000

RATING_MIN = 3.9
RATING_MAX = 5.0

# Daftar fitur CBF
FITUR = [
    "Harga Normalisasi",
    "Rating Normalisasi",
    "Pagi",
    "Siang",
    "Sore",
    "Malam",
    "24 Jam",
    "Area outdoor",
    "Indoor"
]

# Membaca dataset
@st.cache_data
def load_data():
    df = pd.read_excel(
        DATA_FILE,
        sheet_name="list coffe shop",
        usecols="A:G",
        nrows=35
    )

    df.columns = df.columns.str.strip()

    # Normalisasi harga
    df["Harga Normalisasi"] = (
        (df["Harga (max)"] - PRICE_MIN)
        / (PRICE_MAX - PRICE_MIN)
    ).clip(0, 1)

    # Normalisasi rating
    df["Rating Normalisasi"] = (
        (df["Rating"] - RATING_MIN)
        / (RATING_MAX - RATING_MIN)
    ).clip(0, 1)

    # One-Hot Encoding jam buka
    kategori_jam = [
        "Pagi", "Siang", "Sore", "Malam", "24 Jam"
    ]

    for jam in kategori_jam:
        df[jam] = (
            df["Jam Buka"]
            .fillna("")
            .str.strip()
            .str.lower()
            .eq(jam.lower())
            .astype(int)
        )

    # Encoding fasilitas
    df["Area outdoor"] = (
        df["Area outdoor"]
        .fillna("Tidak tersedia")
        .str.strip()
        .str.lower()
        .eq("tersedia")
        .astype(int)
    )

    df["Indoor"] = (
        df["Indoor"]
        .fillna("Tidak tersedia")
        .str.strip()
        .str.lower()
        .eq("tersedia")
        .astype(int)
    )

    return df


# Menampilkan error jika dataset tidak ditemukan
if not DATA_FILE.exists():
    st.error("File data_coffee_shop.xlsx tidak ditemukan.")
    st.stop()

df = load_data()

# Input preferensi pengguna
st.subheader("Masukkan Preferensi Kamu")

with st.form("form_preferensi"):

    harga = st.number_input(
        "Harga acuan preferensi (Rp)",
        min_value=10000,
        max_value=185000,
        value=50000,
        step=5000
    )

    rating = st.slider(
        "Rating acuan preferensi",
        min_value=3.9,
        max_value=5.0,
        value=4.7,
        step=0.1
    )

    jam_buka = st.selectbox(
        "Preferensi jam buka",
        ["Pagi", "Siang", "Sore", "Malam", "24 Jam"]
    )

    outdoor = st.selectbox(
        "Preferensi area outdoor",
        ["Tersedia", "Tidak tersedia"]
    )

    indoor = st.selectbox(
        "Preferensi indoor",
        ["Tersedia", "Tidak tersedia"]
    )

    submit = st.form_submit_button(
        "Cari Rekomendasi"
    )


# Proses Content-Based Filtering
if submit:

    # Normalisasi preferensi pengguna
    harga_norm = (
        (harga - PRICE_MIN)
        / (PRICE_MAX - PRICE_MIN)
    )

    rating_norm = (
        (rating - RATING_MIN)
        / (RATING_MAX - RATING_MIN)
    )

    # One-Hot Encoding preferensi jam
    jam_vector = [
        1 if jam == jam_buka else 0
        for jam in ["Pagi", "Siang", "Sore", "Malam", "24 Jam"]
    ]

    # Binary Encoding fasilitas
    outdoor_vector = 1 if outdoor == "Tersedia" else 0
    indoor_vector = 1 if indoor == "Tersedia" else 0

    # Vektor preferensi pengguna
    user_preference = np.array(
        [
            harga_norm,
            rating_norm,
            *jam_vector,
            outdoor_vector,
            indoor_vector
        ],
        dtype=float
    )

    # Vektor fitur setiap coffee shop
    item_features = df[FITUR].to_numpy(dtype=float)

    # Menghitung Dot Product
    dot_products = np.dot(
        item_features,
        user_preference
    )

    # Menghitung Norm Item
    norm_items = np.linalg.norm(
        item_features,
        axis=1
    )

    # Menghitung Norm Preferensi
    norm_preferensi = np.linalg.norm(
        user_preference
    )

    # Menghitung Cosine Similarity
    penyebut = norm_items * norm_preferensi

    cosine_similarity = np.divide(
        dot_products,
        penyebut,
        out=np.zeros_like(dot_products),
        where=penyebut != 0
    )

    # Menyimpan hasil perhitungan
    hasil = df.copy()

    hasil["Dot Product"] = dot_products
    hasil["Norm Item"] = norm_items
    hasil["Norm Preferensi"] = norm_preferensi
    hasil["Cosine Similarity"] = cosine_similarity

    # Mengurutkan rekomendasi
    hasil = hasil.sort_values(
        by="Cosine Similarity",
        ascending=False,
        kind="stable"
    ).reset_index(drop=True)

    hasil["Ranking"] = (
        hasil["Cosine Similarity"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    # Menampilkan 5 rekomendasi teratas
    top_5 = hasil.head(5)

    st.subheader("Hasil Rekomendasi")

    st.success("Berikut 5 coffee shop yang paling sesuai berdasarkan nilai kemiripan.")

    for _, row in top_5.iterrows():

        with st.container(border=True):

            st.subheader(
                f"#{row['Ranking']} - {row['Nama coffe shop']}"
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Harga Maksimal Menu",
                f"Rp{row['Harga (max)']:,.0f}"
            )

            col2.metric(
                "Rating",
                f"{row['Rating']:.1f} / 5.0"
            )

            col3.metric(
                "Cosine Similarity",
                f"{row['Cosine Similarity']:.4f}"
            )

            st.write(
                f"Jam buka: {row['Jam Buka'] or 'Tidak diketahui'}"
            )

            st.write(
                f"Outdoor: {'Tersedia' if row['Area outdoor'] == 1 else 'Tidak tersedia'}"
            )

            st.write(
                f"Indoor: {'Tersedia' if row['Indoor'] == 1 else 'Tidak tersedia'}"
            )

    st.caption(
        "Catatan: hasil diurutkan berdasarkan Cosine Similarity. "
        "Harga dan rating digunakan sebagai atribut preferensi, "
        "bukan sebagai filter batas mutlak."
    )
