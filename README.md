
# Prediksi Harga Rumah California

## Deskripsi
Proyek ini merupakan aplikasi prediksi harga rumah
menggunakan dataset California Housing Prices.

Aplikasi dibangun menggunakan algoritma
Multiple Linear Regression dan Streamlit.

## Dataset
Sumber:
https://www.kaggle.com/datasets/camnugent/california-housing-prices

## Algoritma
Multiple Linear Regression

## Target Prediksi
median_house_value

## Fitur
1. longitude
2. latitude
3. housing_median_age
4. total_rooms
5. total_bedrooms
6. population
7. households
8. median_income
9. ocean_proximity

## Preprocessing
- Median Imputation untuk data numerik.
- Most Frequent Imputation untuk data kategorikal.
- One Hot Encoding untuk ocean_proximity.
- Pipeline menggunakan Scikit-learn.

## Evaluasi Model
- MAE: Lihat hasil model_info.json
- RMSE: Lihat hasil model_info.json
- R2: Lihat hasil model_info.json

## Library
- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit

## Cara Menjalankan
1. Instal library:
   pip install -r requirements.txt

2. Jalankan aplikasi:
   streamlit run app.py

## File Model
model_california_housing.pkl

## Aplikasi
Aplikasi dibuat menggunakan Streamlit Community Cloud.
