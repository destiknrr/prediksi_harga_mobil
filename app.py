import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ── Load model & fitur ──────────────────────────────────────
model    = joblib.load('model_prediksi_harga_mobil.pkl')
features = joblib.load('features.pkl')

# ── Kurs konversi USD → IDR ──────────────────────────────────
KURS_DEFAULT = 16_300  # 1 USD ≈ Rp 16.300

def format_rupiah(nilai: float) -> str:
    """Format angka ke format Rupiah: Rp 1.234.567.890"""
    return "Rp {:,.0f}".format(nilai).replace(",", ".")

# ── Konfigurasi Halaman ──────────────────────────────────────
st.set_page_config(
    page_title='Prediksi Harga Mobil',
    page_icon='🚗',
    layout='wide'
)

# ── Header ──────────────────────────────────────────────────
st.title('🚗 Prediksi Harga Mobil')
st.markdown('Sistem prediksi harga mobil berbasis **Machine Learning (Linear Regression)**')
st.divider()

# ── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown('### 🚗 Tentang Aplikasi')
    st.info(
        'Aplikasi ini memprediksi harga mobil berdasarkan '
        'spesifikasi teknis menggunakan algoritma Linear Regression.'
    )
    st.markdown('---')

    st.markdown('**💱 Kurs yang Digunakan**')
    kurs = st.number_input(
        'Kurs USD → IDR',
        min_value=10_000,
        max_value=25_000,
        value=KURS_DEFAULT,
        step=100,
        help='Sesuaikan kurs jika diperlukan'
    )
    st.caption('1 USD = ' + format_rupiah(kurs))

    st.markdown('---')
    st.markdown('**Dibuat untuk:**')
    st.markdown('Final Project Mata Kuliah Sains Data')
    st.markdown('**Nama :** *Desti Karmini Nurdatillah*')
    st.markdown('**NPM  :** *237006001*')

# ── Layout dua kolom ────────────────────────────────────────
col_input, col_result = st.columns([1, 1], gap='large')

with col_input:
    st.subheader('📋 Input Spesifikasi Mobil')

    vehicle_type = st.selectbox(
        'Tipe Kendaraan',
        options=['Passenger', 'Car Truck'],
        help='Pilih tipe kendaraan'
    )
    vehicle_type_enc = 0 if vehicle_type == 'Passenger' else 1

    engine_size = st.slider(
        'Ukuran Mesin (Liter)', min_value=1.0, max_value=6.0,
        value=2.0, step=0.1
    )
    horsepower = st.slider(
        'Tenaga Mesin (HP)', min_value=70, max_value=450,
        value=150, step=5
    )
    curb_weight = st.number_input(
        'Berat Kendaraan (ton)', min_value=1.5, max_value=6.0,
        value=2.8, step=0.1
    )
    fuel_capacity = st.number_input(
        'Kapasitas Tangki (Galon)', min_value=10.0, max_value=35.0,
        value=15.0, step=0.5
    )
    wheelbase = st.number_input(
        'Jarak Sumbu Roda / Wheelbase (inch)', min_value=90.0, max_value=140.0,
        value=103.0, step=0.5
    )
    width = st.number_input(
        'Lebar Kendaraan (inch)', min_value=60.0, max_value=85.0,
        value=68.0, step=0.5
    )
    fuel_efficiency = st.slider(
        'Efisiensi Bahan Bakar (mpg)', min_value=10, max_value=50,
        value=28, step=1
    )

    predict_btn = st.button('🔍 Hitung Harga Mobil', use_container_width=True, type='primary')

with col_result:
    st.subheader('💰 Perkiraan Harga Mobil')

    if predict_btn:
        input_data = pd.DataFrame([{
            'Engine_size'     : engine_size,
            'Horsepower'      : horsepower,
            'Curb_weight'     : curb_weight,
            'Fuel_capacity'   : fuel_capacity,
            'Wheelbase'       : wheelbase,
            'Width'           : width,
            'Fuel_efficiency' : fuel_efficiency,
            'Vehicle_type_enc': vehicle_type_enc
        }])[features]

        pred_usd_ribu   = max(model.predict(input_data)[0], 0)  # dalam $000
        pred_usd_penuh  = pred_usd_ribu * 1000                  # USD penuh
        pred_idr        = pred_usd_penuh * kurs                 # IDR
        error_idr       = pred_idr * 0.10                       # ±10%

        # ── Tampilan harga utama ──────────────────────────────
        st.metric(
            label='Estimasi Harga (Rupiah)',
            value=format_rupiah(pred_idr),
            delta='±' + format_rupiah(error_idr) + ' (estimasi error ~10%)'
        )

        # ── Info konversi ─────────────────────────────────────
        st.success(
            '**' + format_rupiah(pred_idr) + '**\n\n'
            'Setara USD: **${:,.0f}**  (kurs {} / USD)'.format(
                pred_usd_penuh, format_rupiah(kurs)
            )
        )

        # ── Tabel spesifikasi ─────────────────────────────────
        st.markdown('---')
        st.markdown('**Spesifikasi yang diinput:**')
        spec_df = pd.DataFrame({
            'Variabel': [
                'Tipe Kendaraan', 'Ukuran Mesin', 'Tenaga (HP)',
                'Berat', 'Kapasitas Tangki', 'Wheelbase',
                'Lebar', 'Efisiensi BBM'
            ],
            'Nilai': [
                vehicle_type,
                '{} L'.format(engine_size),
                '{} HP'.format(horsepower),
                '{} ton'.format(curb_weight),
                '{} gal'.format(fuel_capacity),
                '{} in'.format(wheelbase),
                '{} in'.format(width),
                '{} mpg'.format(fuel_efficiency)
            ]
        })
        st.dataframe(spec_df, use_container_width=True, hide_index=True)

        st.info(
            'ℹ️ Prediksi dihasilkan oleh model Linear Regression. '
            'Kurs USD → IDR dapat disesuaikan di sidebar kiri.'
        )

    else:
        st.info('👈 Isi spesifikasi mobil di sebelah kiri, lalu klik **Hitung Harga Mobil**.')
        st.markdown('---')
        st.markdown('''
**Panduan Penggunaan:**
1. Pilih tipe kendaraan
2. Atur spesifikasi teknis menggunakan slider dan input
3. *(Opsional)* Sesuaikan kurs USD → IDR di sidebar
4. Klik tombol **Hitung Harga Mobil**
5. Hasil prediksi dalam **Rupiah (IDR)** akan tampil di area ini
        ''')