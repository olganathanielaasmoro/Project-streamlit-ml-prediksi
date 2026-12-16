from pathlib import Path
import altair as alt
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Iris & Harga Rumah", page_icon="🌸", layout="wide")
# Tema warna langsung dari app.py, tanpa config.toml
TEMA = {"base": "light", "primaryColor": "#DB2777", "textColor": "#172554",
        "backgroundColor": "#FFFFFF", "secondaryBackgroundColor": "#EEF4FF"}
for kunci_tema, warna_tema in TEMA.items():
    st._config.set_option(f"theme.{kunci_tema}", warna_tema)
FOLDER = Path(__file__).parent
FITUR_IRIS = ["Panjang sepal (cm)", "Lebar sepal (cm)", "Panjang petal (cm)", "Lebar petal (cm)"]


BIRU = "#2563EB"
SKALA_BIRU = alt.Scale(range=["#60A5FA", "#DB2777", "#1E3A8A"])
CONTOH = {
    "Contoh Setosa": [5.1, 3.5, 1.4, 0.2],
    "Contoh Versicolor": [6.0, 2.9, 4.5, 1.5],
    "Contoh Virginica": [6.5, 3.0, 5.5, 2.0],
}
GAYA = """
<style>
.stApp {background: linear-gradient(135deg, #E0EEFF 0%, #FFFFFF 45%, #FFE4F1 100%); color: #172554;}
header[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebar"] {background: linear-gradient(180deg, #BFDBFE, #FBCFE8);}
[data-testid="stSidebar"] label[data-baseweb="radio"] {
    background: rgba(255,255,255,.8); width: 100%; margin-bottom: .45rem;
    padding: .6rem .8rem; border-radius: 12px; color: #172554;
}
[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) {
    background: #FFFFFF; box-shadow: 0 0 0 2px #DB2777, 0 6px 14px rgba(219,39,119,.25);
}
.banner {
    background: linear-gradient(110deg, #2563EB, #DB2777); border-radius: 22px;
    padding: 1.8rem 2rem; margin-bottom: 1.4rem; box-shadow: 0 12px 28px rgba(37,99,235,.25);
}
.banner h1 {color: white; margin: 0; padding: 0; font-size: 2rem;}
.banner p {color: white; margin: .5rem 0 0; font-size: 1.05rem;}
.kartu {
    background: white; border-radius: 18px; padding: 1.3rem; min-height: 13rem;
    border-top: 7px solid #2563EB; box-shadow: 0 8px 20px rgba(23,37,84,.1);
}
.kartu.pink {border-top-color: #DB2777;}
.kartu .ikon {font-size: 2.4rem;}
.kartu b {display: block; font-size: 1.2rem; margin: .4rem 0;}
h2, h3 {color: #1D4ED8;}
[data-testid="stMetric"] {
    background: white; border-radius: 16px; padding: .9rem 1.1rem;
    border-left: 7px solid #DB2777; box-shadow: 0 6px 16px rgba(23,37,84,.1);
}
.stButton button, .stDownloadButton button {
    background: linear-gradient(90deg, #2563EB, #DB2777); border: none; color: white;
    border-radius: 999px; padding: .6rem 2.2rem; font-weight: 600;
}
.stButton button:hover, .stDownloadButton button:hover {color: white; filter: brightness(1.1);}
[data-testid="stAlert"] {
    background: linear-gradient(90deg, #DBEAFE, #FCE7F3); border-radius: 16px;
    border: 2px solid #F9A8D4; font-size: 1.15rem;
}
</style>
"""
st.markdown(GAYA, unsafe_allow_html=True)


def banner(judul, keterangan):
    st.markdown(f'<div class="banner"><h1>{judul}</h1><p>{keterangan}</p></div>',
                unsafe_allow_html=True)


def catat(model, masukan, hasil):
    """Menyimpan setiap prediksi selama sesi browser masih terbuka."""
    st.session_state.setdefault("riwayat", []).append({
        "Model": model,
        "Input": ", ".join(str(v) for v in masukan),
        "Hasil": str(hasil),
    })


def isi_contoh(kunci):
    pilihan = st.session_state[f"contoh_{kunci}"]
    for i, nilai in enumerate(CONTOH[pilihan]):
        st.session_state[f"{kunci}{i}"] = nilai


@st.cache_resource
def muat(nama):
    return joblib.load(FOLDER / nama)


def ambil(nama):
    if not (FOLDER / nama).exists():
        st.error(f"File {nama} belum ada. Taruh di folder yang sama dengan app.py.")
        st.stop()
    return muat(nama)


def input_iris(kunci):
    st.subheader("Masukkan ukuran bunga")
    st.selectbox("Isi cepat dengan contoh", list(CONTOH), key=f"contoh_{kunci}",
                 on_change=isi_contoh, args=(kunci,))
    batas = [(4.0, 8.0), (2.0, 4.5), (1.0, 7.0), (0.1, 2.5)]
    kolom = st.columns(2)
    data = []
    for i, (label, (bawah, atas)) in enumerate(zip(FITUR_IRIS, batas)):
        st.session_state.setdefault(f"{kunci}{i}", CONTOH["Contoh Setosa"][i])
        nilai = kolom[i % 2].slider(label, bawah, atas, step=0.1, key=f"{kunci}{i}")
        data.append(round(nilai, 1))
    return data


def grafik_peluang(kelas, peluang):
    df = pd.DataFrame({"Spesies": kelas, "Peluang": peluang})
    st.altair_chart(alt.Chart(df).mark_bar().encode(
        x=alt.X("Peluang", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        y=alt.Y("Spesies", title=None),
        color=alt.Color("Spesies", legend=None, scale=SKALA_BIRU),
        tooltip=["Spesies", alt.Tooltip("Peluang", format=".2%")],
    ), width="stretch")


def halaman_beranda():
    banner("🌸 Prediksi Iris & Harga Rumah 🏠", "Tiga model machine learning dalam satu aplikasi.")
    info = [
        ("", "🌷", "KNN", "Menentukan spesies iris dari bunga latih yang ukurannya paling mirip."),
        ("pink", "🌺", "Naive Bayes", "Menghitung peluang tiap spesies iris memakai distribusi Gaussian."),
        ("", "🏡", "Regresi Linear", "Memperkirakan harga rumah dari luas, kamar, usia, dan jarak ke kota."),
    ]
    for kolom, (warna, ikon, judul, isi) in zip(st.columns(3), info):
        kolom.markdown(f'<div class="kartu {warna}"><span class="ikon">{ikon}</span>'
                       f'<b>{judul}</b>{isi}</div>', unsafe_allow_html=True)
    st.write("")
    st.info("Pilih menu di samping untuk mulai mencoba.")


def halaman_knn():
    banner("🌷 K-Nearest Neighbors", "Klasifikasi spesies iris dari tetangga terdekat.")
    paket = ambil("model_knn_iris.pkl")
    model, scaler = paket["model"], paket["scaler"]
    a, b, c = st.columns(3)
    a.metric("Akurasi uji", f"{paket['akurasi']:.2%}")
    b.metric("Nilai K", model.n_neighbors)
    c.metric("Latih : uji", paket["skenario"])
    data = input_iris("knn")
    if not st.button("Prediksi", type="primary", key="btn_knn"):
        return
    z = scaler.transform([data])
    hasil = model.predict(z)[0]
    catat("KNN", data, hasil)
    st.success(f"Hasil prediksi: **{hasil}**")

    st.subheader("Peluang dari suara tetangga")
    grafik_peluang(model.classes_, model.predict_proba(z)[0])

    latih = pd.DataFrame(scaler.inverse_transform(model._fit_X), columns=FITUR_IRIS)
    latih["Spesies"] = model.classes_[model._y]
    jarak, idx = model.kneighbors(z)

    st.subheader("Posisi bunga kamu di antara data latih")
    x, y = FITUR_IRIS[2], FITUR_IRIS[3]
    titik = alt.Chart(latih).mark_circle(size=70, opacity=0.7).encode(x=x, y=y, color=alt.Color("Spesies", scale=SKALA_BIRU), tooltip=FITUR_IRIS + ["Spesies"])
    baru = alt.Chart(pd.DataFrame([data], columns=FITUR_IRIS)).mark_point(shape="diamond", size=300, filled=True, color="#0D2240").encode(x=x, y=y)
    st.altair_chart(titik + baru, width="stretch")
    st.caption("Belah ketupat hitam adalah data yang kamu masukkan. Jarak KNN dihitung dari keempat ukuran.")

    with st.expander("Lihat tetangga terdekat"):
        st.dataframe(latih.iloc[idx[0]].assign(Jarak=jarak[0]), hide_index=True)


def halaman_nb():
    banner("🌺 Gaussian Naive Bayes", "Klasifikasi spesies iris berdasarkan peluang.")
    paket = ambil("model_nb_iris.pkl")
    model = paket["model"]
    a, b = st.columns(2)
    a.metric("Akurasi uji", f"{paket['akurasi']:.2%}")
    b.metric("Latih : uji", paket["skenario"])
    data = input_iris("nb")
    if not st.button("Prediksi", type="primary", key="btn_nb"):
        return
    hasil = model.predict([data])[0]
    catat("Naive Bayes", data, hasil)
    st.success(f"Hasil prediksi: **{hasil}**")

    st.subheader("Peluang tiap spesies")
    grafik_peluang(model.classes_, model.predict_proba([data])[0])

    st.subheader("Perbandingan dengan rata-rata tiap spesies (cm)")
    tabel = pd.DataFrame(model.theta_, columns=FITUR_IRIS, index=model.classes_)
    tabel.loc["Data kamu"] = data
    st.dataframe(tabel.style.format("{:.2f}"))


def halaman_regresi():
    banner("🏡 Perkiraan Harga Rumah", "Model regresi linear dengan lima ciri rumah.")
    paket = ambil("model_regresi.pkl")
    model = paket["model"]
    a, b, c = st.columns(3)
    a.metric("R²", f"{paket['r2']:.3f}")
    b.metric("MAE", f"{paket['mae']:.1f} juta")
    c.metric("RMSE", f"{paket['rmse']:.1f} juta")

    kiri, kanan = st.columns(2)
    nama = ["Luas (m²)", "Jumlah kamar", "Jumlah kamar mandi", "Usia rumah (tahun)", "Jarak ke pusat kota (km)"]
    data = [
        kiri.number_input(nama[0], min_value=1, value=250),
        kanan.number_input(nama[1], min_value=1, value=5),
        kiri.number_input(nama[2], min_value=1, value=3),
        kanan.number_input(nama[3], min_value=0, value=3),
        kiri.number_input(nama[4], min_value=0.0, value=19.0),
    ]
    if not st.button("Prediksi", type="primary", key="btn_rumah"):
        return
    harga = model.predict([data]).item()
    if harga <= 0:
        st.warning("Hasil di luar jangkauan model. Periksa kembali data rumah.")
        return
    catat("Regresi", data, f"{harga:.2f} juta")
    st.success(f"Perkiraan harga: **Rp{harga * 1_000_000:,.0f}**".replace(",", "."))

    st.subheader("Dari mana angka ini berasal?")
    koef = model.coef_.ravel()
    rinci = pd.DataFrame({"Fitur": nama, "Nilai": data, "Koefisien (juta)": koef})
    rinci["Kontribusi (juta)"] = rinci["Nilai"] * rinci["Koefisien (juta)"]
    st.altair_chart(alt.Chart(rinci).mark_bar().encode(
        x="Kontribusi (juta)",
        y=alt.Y("Fitur", sort=None, title=None),
        color=alt.condition("datum['Kontribusi (juta)'] > 0", alt.value(BIRU), alt.value("#EC4899")),
        tooltip=["Fitur", "Kontribusi (juta)"],
    ), width="stretch")
    st.dataframe(rinci, hide_index=True)
    st.caption(f"Harga = {model.intercept_.item():.2f} (konstanta) + jumlah semua kontribusi, dalam juta rupiah.")


def halaman_riwayat():
    banner("🕘 Riwayat Prediksi", "Semua prediksi selama sesi ini.")
    riwayat = st.session_state.get("riwayat", [])
    if not riwayat:
        st.info("Belum ada prediksi. Coba salah satu model lewat menu di samping.")
        return
    tabel = pd.DataFrame(riwayat)
    a, b = st.columns(2)
    a.metric("Jumlah prediksi", len(tabel))
    b.metric("Model yang dicoba", tabel["Model"].nunique())
    st.dataframe(tabel, hide_index=True)
    st.download_button("Unduh CSV", tabel.to_csv(index=False), "riwayat_prediksi.csv", "text/csv")
    if st.button("Hapus riwayat"):
        st.session_state["riwayat"] = []
        st.rerun()


def halaman_tentang():
    banner("📘 Tentang Data dan Model", "Penjelasan dataset dan ukuran evaluasi.")
    st.subheader("Dataset Iris")
    st.write("Berisi 150 bunga dari tiga spesies, masing-masing 50 bunga, dengan empat ukuran dalam cm.")
    st.subheader("Dataset Harga Rumah")
    st.write("Berisi 1.500 data rumah dengan lima fitur. Targetnya adalah harga dalam juta rupiah.")
    st.subheader("Cara membaca ukuran evaluasi")
    st.table(pd.DataFrame({
        "Ukuran": ["Akurasi", "R²", "MAE", "RMSE"],
        "Arti": [
            "Persentase data uji yang ditebak benar.",
            "Seberapa besar variasi harga yang dijelaskan model (maksimal 1).",
            "Rata-rata selisih mutlak antara harga asli dan prediksi.",
            "Mirip MAE, tetapi kesalahan besar diberi bobot lebih.",
        ],
    }))


HALAMAN = {"Beranda": halaman_beranda, "KNN Iris": halaman_knn,
           "Naive Bayes Iris": halaman_nb, "Harga Rumah": halaman_regresi,
           "Riwayat": halaman_riwayat, "Tentang": halaman_tentang}
HALAMAN[st.sidebar.radio("Menu", list(HALAMAN))]()