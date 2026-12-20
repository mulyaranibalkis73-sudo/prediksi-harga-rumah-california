import streamlit as st
import pandas as pd
import joblib
import json
import os

# KONFIGURASI HALAMAN
st.set_page_config(
    page_title="Prediksi Harga Rumah California",
    page_icon="🏠",
    layout="centered"
)

MODEL_PATH = "model_california_housing.pkl"
INFO_PATH = "model_info.json"

# MEMUAT MODEL DENGAN CACHING
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

# MEMUAT INFORMASI MODEL
def load_info():
    with open(INFO_PATH, "r") as file:
        return json.load(file)

# MEMUAT MODEL DAN MENANGANI ERROR
try:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError

    model = load_model()

except FileNotFoundError:
    st.error(
        "File model tidak ditemukan. "
        "Pastikan model_california_housing.pkl "
        "berada satu folder dengan app.py."
    )
    st.stop()


except Exception as e:
    import traceback

    st.error("Gagal memuat model!")
    st.write("Jenis error:", type(e).__name__)
    st.write("Detail error:", repr(e))

    with st.expander("Lihat detail kesalahan"):
        st.code(traceback.format_exc())

    st.stop()


# MEMUAT INFORMASI MODEL
try:
    info = load_info()
except Exception as e:
    st.error(f"Gagal membaca informasi model: {e}")
    st.stop()

# JUDUL APLIKASI
st.title("🏠 Prediksi Harga Rumah California")

st.write(
    "Aplikasi ini digunakan untuk memperkirakan "
    "harga rumah berdasarkan karakteristik rumah "
    "dan lokasi di California."
)

st.divider()

# INFORMASI MODEL
st.subheader("Informasi Model")

st.write("Dataset:", info["dataset"])
st.write("Algoritma:", info["algoritma"])
st.write("Target:", info["target"])
st.write("Jumlah fitur:", info["jumlah_fitur"])

st.write("MAE:", f"${info['MAE']:,.2f}")
st.write("RMSE:", f"${info['RMSE']:,.2f}")
st.write("R2:", f"{info['R2']:.4f}")

st.divider()

# INPUT DATA PENGGUNA
st.subheader("Masukkan Data Rumah")

longitude = st.number_input(
    "Longitude",
    min_value=-125.0,
    max_value=-114.0,
    value=-119.0,
    step=0.01
)

latitude = st.number_input(
    "Latitude",
    min_value=32.0,
    max_value=42.0,
    value=35.0,
    step=0.01
)

housing_median_age = st.number_input(
    "Usia Median Rumah (Tahun)",
    min_value=1.0,
    max_value=52.0,
    value=29.0,
    step=1.0
)

total_rooms = st.number_input(
    "Total Ruangan",
    min_value=1,
    max_value=50000,
    value=2600
)

total_bedrooms = st.number_input(
    "Total Kamar Tidur",
    min_value=1,
    max_value=10000,
    value=530
)

population = st.number_input(
    "Jumlah Penduduk",
    min_value=1,
    max_value=50000,
    value=1200
)

households = st.number_input(
    "Jumlah Rumah Tangga",
    min_value=1,
    max_value=10000,
    value=500
)

median_income = st.number_input(
    "Pendapatan Median (Skala Dataset)",
    min_value=0.0,
    max_value=20.0,
    value=3.8,
    step=0.1
)

ocean_proximity = st.selectbox(
    "Kedekatan dengan Laut",
    [
        "<1H OCEAN",
        "INLAND",
        "ISLAND",
        "NEAR BAY",
        "NEAR OCEAN"
    ]
)

st.divider()

# TOMBOL PREDIKSI
if st.button("Prediksi Harga Rumah", type="primary"):

    try:
        # MEMBUAT DATA INPUT
        data_baru = pd.DataFrame([{
            "longitude": longitude,
            "latitude": latitude,
            "housing_median_age": housing_median_age,
            "total_rooms": total_rooms,
            "total_bedrooms": total_bedrooms,
            "population": population,
            "households": households,
            "median_income": median_income,
            "ocean_proximity": ocean_proximity
        }])

        # VALIDASI INPUT
        if total_bedrooms > total_rooms:
            st.error(
                "Jumlah kamar tidur tidak boleh "
                "melebihi jumlah seluruh ruangan."
            )
            st.stop()

        # MELAKUKAN PREDIKSI
        hasil = float(model.predict(data_baru)[0])

        # MENAMPILKAN HASIL
        st.subheader("Hasil Prediksi")

        st.success(
            f"Estimasi harga rumah: ${hasil:,.2f}"
        )

        # VISUALISASI HASIL
        grafik = pd.DataFrame(
            {"Harga Prediksi (USD)": [hasil]},
            index=["Rumah"]
        )

        st.bar_chart(grafik)

        st.caption(
            "Hasil merupakan estimasi berdasarkan "
            "model regresi dan data historis California Housing."
        )

    except Exception as e:
        st.error(f"Prediksi gagal dilakukan: {e}")

st.divider()

st.caption(
    "Proyek Praktikum 10 – Multiple Linear Regression "
    "dan Streamlit."
)
