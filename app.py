"""Jalankan:  py -m streamlit run app_v2.py"""
import os
from collections import Counter

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             mean_absolute_error, mean_squared_error, r2_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler

st.set_page_config(page_title="Demo Machine Learning", page_icon="📊", layout="wide")

FOLDER = os.path.dirname(os.path.abspath(__file__))
FILE_CSV = {"Iris": os.path.join(FOLDER, "Data_Iris.csv"),
            "Balance Scale": os.path.join(FOLDER, "Data_Balance.csv")}
FILE_RUMAH = os.path.join(FOLDER, "DatasetHargaRumah.xlsx")
SKENARIO = {"Skenario 1 (80:20)": 0.2, "Skenario 2 (70:30)": 0.3, "Skenario 3 (60:40)": 0.4}
KETERANGAN = {"L": "Timbangan miring ke kiri", "R": "Timbangan miring ke kanan",
              "B": "Timbangan seimbang"}
INK, TEAL, AMBER, INDIGO = "#14213D", "#0E7C86", "#E9A23B", "#4C5FD5"
WARNA = [TEAL, AMBER, INDIGO, "#D1495B", "#6B7A8F"]

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,700;12..96,800&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
html,body,[class*="css"],.stApp,button,input,select{font-family:'Plus Jakarta Sans',system-ui,sans-serif}
.stApp{background:#F4F6FA;color:#14213D}
#MainMenu,footer{visibility:hidden}
header[data-testid="stHeader"]{background:transparent}
.block-container{padding-top:2rem;padding-bottom:4rem;max-width:1200px}
h1,h2,h3{font-family:'Bricolage Grotesque',sans-serif;letter-spacing:-.02em;color:#14213D}
section[data-testid="stSidebar"]{background:#fff;border-right:1px solid #DDE3EE}
.merek{font-family:'Bricolage Grotesque',sans-serif;font-weight:800;font-size:1.3rem}
.sub{color:#5B6785;font-size:.85rem;margin-bottom:10px}
.kepala{background:#14213D;color:#fff;padding:28px 32px;border-radius:18px;margin-bottom:22px;position:relative;overflow:hidden}
.kepala::after{content:"";position:absolute;right:-40px;top:-40px;width:200px;height:200px;border-radius:50%;border:28px solid rgba(14,124,134,.55)}
.kepala::before{content:"";position:absolute;right:90px;bottom:-34px;width:90px;height:90px;border-radius:50%;background:rgba(233,162,59,.9)}
.kepala h1{color:#fff;font-size:2.1rem;font-weight:800;margin:0 0 6px;padding:0;position:relative;z-index:1}
.kepala p{color:#C9D3E6;margin:0 0 16px;position:relative;z-index:1;max-width:600px}
.chips{display:flex;gap:10px;flex-wrap:wrap;position:relative;z-index:1}
.chip{background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.18);border-radius:999px;padding:6px 14px;font-size:.85rem;font-weight:600}
.chip b{color:#E9A23B;margin-right:5px}
.kartu{background:#fff;border:1px solid #DDE3EE;border-top:5px solid #0E7C86;border-radius:16px;padding:22px;height:100%}
.kartu h3{margin:0 0 8px;font-size:1.3rem}
.kartu p{color:#3B4766;margin:0 0 12px;line-height:1.55}
.kartu .data{font-size:.85rem;font-weight:600;color:#5B6785}
.langkah{background:#fff;border:1px solid #DDE3EE;border-radius:14px;padding:16px 18px;height:100%}
.langkah .no{display:inline-flex;width:28px;height:28px;border-radius:50%;background:#0E7C86;color:#fff;font-weight:700;align-items:center;justify-content:center;margin-bottom:8px}
.langkah b{display:block;margin-bottom:4px}
.langkah span{color:#3B4766;font-size:.92rem;line-height:1.5}
.hasil{background:#fff;border:1px solid #DDE3EE;border-left:8px solid #0E7C86;border-radius:16px;padding:22px 26px;margin-bottom:16px}
.hasil .kecil{color:#5B6785;font-size:.88rem;font-weight:600}
.hasil .besar{font-family:'Bricolage Grotesque',sans-serif;font-size:2.8rem;font-weight:800;line-height:1.1;margin:4px 0 6px}
.hasil .ket{color:#3B4766}
.paham{background:#FFF7E8;border:1px solid #F3D9A4;border-radius:14px;padding:14px 18px;margin:12px 0;color:#14213D;line-height:1.6}
.paham b{color:#8A5A00}
.pl{margin:10px 0}
.pl .r{display:flex;justify-content:space-between;font-weight:600;font-size:.92rem;margin-bottom:4px}
.pl .j{background:#E6EBF3;border-radius:99px;height:10px;overflow:hidden}
.pl .i{height:100%;border-radius:99px}
div[data-testid="stMetric"]{background:#fff;border:1px solid #DDE3EE;border-radius:14px;padding:16px 18px}
div[data-testid="stMetricLabel"] p{color:#5B6785;font-weight:600}
div[data-testid="stMetricValue"]{font-family:'Bricolage Grotesque',sans-serif;font-weight:800}
button[data-baseweb="tab"]{font-weight:600;padding:10px 18px}
button[data-baseweb="tab"][aria-selected="true"]{color:#0E7C86}
div[data-baseweb="tab-highlight"]{background-color:#0E7C86!important;height:3px}
div[data-testid="stExpander"]{background:#fff;border:1px solid #DDE3EE;border-radius:14px}
div[data-testid="stAlert"]{border-radius:14px}
div[data-testid="stDataFrame"]{border:1px solid #DDE3EE;border-radius:12px;overflow:hidden}
:focus-visible{outline:3px solid #E9A23B!important;outline-offset:2px}
@media(max-width:720px){.kepala h1{font-size:1.6rem}.hasil .besar{font-size:2.2rem}}
</style>""", unsafe_allow_html=True)


def kepala(judul, isi, chip=()):
    c = "".join(f'<span class="chip"><b>{a}</b>{b}</span>' for a, b in chip)
    st.markdown(f'<div class="kepala"><h1>{judul}</h1><p>{isi}</p><div class="chips">{c}</div></div>',
                unsafe_allow_html=True)


def kartu_hasil(label, ket, warna, judul="Hasil prediksi"):
    st.markdown(f'<div class="hasil" style="border-left-color:{warna}"><div class="kecil">{judul}</div>'
                f'<div class="besar" style="color:{warna}">{label}</div><div class="ket">{ket}</div></div>',
                unsafe_allow_html=True)


def batang(kelas, p, warna):
    st.markdown(f'<div class="pl"><div class="r"><span>{kelas}</span><span>{p:.1%}</span></div>'
                f'<div class="j"><div class="i" style="width:{p * 100:.1f}%;background:{warna}"></div></div></div>',
                unsafe_allow_html=True)


def paham(teks, judul="Artinya"):
    st.markdown(f'<div class="paham"><b>{judul}:</b> {teks}</div>', unsafe_allow_html=True)


CARA_KERJA = {
    "KNN": "1. Semua atribut disamakan skalanya (0 sampai 1) dengan MinMaxScaler.\n"
           "2. Hitung jarak euclidean dari data baru ke semua data latih.\n"
           "3. Ambil K data terdekat, lalu kelas terbanyak menjadi hasilnya.",
    "Naive Bayes": "1. Pelajari peluang awal tiap kelas dari data latih.\n"
                   "2. Hitung rata-rata dan varians tiap atribut per kelas (distribusi Gaussian).\n"
                   "3. Kelas dengan peluang terbesar menjadi hasilnya.",
    "Regresi": "1. Cari hubungan linear antara 5 atribut rumah dan harganya.\n"
               "2. Harga = intercept + (koefisien × nilai atribut), dijumlahkan semua.\n"
               "3. Kesalahan model diukur dengan MAE, RMSE, dan R².",
}
ANALOGI = {
    "KNN": "Seperti bertanya pada tetangga. Kalau sebagian besar tetangga terdekat Anda berkelas A, "
           "kemungkinan besar Anda juga berkelas A.",
    "Naive Bayes": "Seperti detektif yang menghitung peluang. Dari ciri-ciri yang ada, kelas mana yang paling masuk akal?",
    "Regresi": "Seperti menarik garis lurus terbaik di antara titik-titik data, lalu memakai garis itu untuk menaksir harga.",
}


def beranda():
    kepala("Demo Aplikasi Machine Learning",
           "Tiga metode, tiga dataset. Coba prediksi data baru, lalu lihat seberapa bisa dipercaya hasilnya.",
           [("3", "metode"), ("3", "dataset"), ("3", "skenario data uji")])
    isi = [("KNN", "Klasifikasi berdasarkan tetangga terdekat.", "Data: Iris dan Balance Scale", TEAL),
           ("Naive Bayes", "Klasifikasi berdasarkan peluang.", "Data: Iris dan Balance Scale", AMBER),
           ("Regresi Linear", "Memperkirakan angka, yaitu harga rumah.", "Data: Harga Rumah", INDIGO)]
    for kol, (n, a, d, w) in zip(st.columns(3, gap="medium"), isi):
        kol.markdown(f'<div class="kartu" style="border-top-color:{w}"><h3>{n}</h3><p>{a}</p>'
                     f'<div class="data">{d}</div></div>', unsafe_allow_html=True)
    st.subheader("Alur kerja")
    langkah = [("Baca data", "Dataset dimuat dari file CSV atau Excel."),
               ("Bagi data", "Sebagian untuk belajar (latih), sisanya untuk ujian (uji)."),
               ("Latih model", "Model mempelajari pola dari data latih."),
               ("Evaluasi", "Model diuji dengan data yang belum pernah dilihat."),
               ("Prediksi", "Masukkan data baru dan lihat tebakan model.")]
    for i, (kol, (j, t)) in enumerate(zip(st.columns(5, gap="small"), langkah), 1):
        kol.markdown(f'<div class="langkah"><div class="no">{i}</div><b>{j}</b><span>{t}</span></div>',
                     unsafe_allow_html=True)
    st.subheader("Perbedaan klasifikasi dan regresi")
    c1, c2 = st.columns(2, gap="medium")
    c1.markdown('<div class="paham"><b>Klasifikasi</b> menebak kategori. Contoh: bunga ini jenis setosa, '
                'atau timbangan ini miring ke kiri.</div>', unsafe_allow_html=True)
    c2.markdown('<div class="paham"><b>Regresi</b> menebak angka. Contoh: rumah dengan ciri tertentu '
                'harganya sekitar 500 juta.</div>', unsafe_allow_html=True)
    with st.expander("Istilah penting"):
        st.markdown("- **Data latih**: data untuk belajar.\n- **Data uji**: data untuk menguji, tidak dipakai saat belajar.\n"
                    "- **Akurasi**: persentase tebakan yang benar.\n- **K**: jumlah tetangga yang dilihat KNN.\n"
                    "- **MAE**: rata-rata selisih tebakan dengan harga asli.\n"
                    "- **R²**: seberapa baik model menjelaskan variasi harga (maksimal 1).")
    st.caption("Pilih model di menu sebelah kiri untuk mulai.")


@st.cache_data
def baca_klasifikasi(path):
    df = pd.read_csv(path, sep=None, engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    df = df[[c for c in df.columns if c.lower() != "id"]]
    target = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])][0]
    return df, [c for c in df.columns if c != target], target


def peta_sebaran(df, target, fx, fy, qx, qy, warna, jitter):
    rng = np.random.default_rng(0)
    p = pd.DataFrame({"x": df[fx].astype(float), "y": df[fy].astype(float), "Kelas": df[target].astype(str)})
    if jitter:
        p["x"] += rng.uniform(-.18, .18, len(p))
        p["y"] += rng.uniform(-.18, .18, len(p))
    sk = alt.Scale(domain=list(warna), range=list(warna.values()))
    pts = alt.Chart(p).mark_circle(size=55, opacity=.65).encode(
        x=alt.X("x:Q", title=fx, scale=alt.Scale(zero=False)), y=alt.Y("y:Q", title=fy, scale=alt.Scale(zero=False)),
        color=alt.Color("Kelas:N", scale=sk), tooltip=["Kelas", "x", "y"])
    q = alt.Chart(pd.DataFrame({"x": [qx], "y": [qy], "Ket": ["Data baru"]})).mark_point(
        shape="diamond", size=420, filled=True, color=INK, stroke="white", strokeWidth=2).encode(
        x="x:Q", y="y:Q", tooltip=["Ket"])
    return (pts + q).properties(height=380).interactive()


def peta_confusion(cm, kelas):
    d = pd.DataFrame([{"Aktual": a, "Prediksi": b, "Jumlah": int(cm[i][j])}
                      for i, a in enumerate(kelas) for j, b in enumerate(kelas)])
    base = alt.Chart(d).encode(x=alt.X("Prediksi:N", sort=kelas), y=alt.Y("Aktual:N", sort=kelas))
    rect = base.mark_rect().encode(color=alt.Color("Jumlah:Q", scale=alt.Scale(range=["#EEF2F8", TEAL]), legend=None))
    teks = base.mark_text(fontSize=20, fontWeight="bold").encode(
        text="Jumlah:Q", color=alt.condition(alt.datum.Jumlah > d["Jumlah"].max() / 2, alt.value("white"), alt.value(INK)))
    return (rect + teks).properties(height=260)


def halaman_klasifikasi(metode):
    tersedia = [n for n, p in FILE_CSV.items() if os.path.exists(p)]
    if not tersedia:
        st.error(f"Data tidak ditemukan. Taruh Data_Iris.csv atau Data_Balance.csv di folder: {FOLDER}")
        st.stop()
    st.sidebar.divider()
    nama = st.sidebar.radio("Dataset", tersedia)

    df, kolom, target = baca_klasifikasi(FILE_CSV[nama])
    x = df[kolom].to_numpy(dtype=float)
    y = df[target].astype(str).to_numpy(dtype=object)
    knn = metode == "KNN"
    scaler = MinMaxScaler().fit(x)
    xs = scaler.transform(x) if knn else x

    hasil = {}
    for s, ukuran in SKENARIO.items():
        a, b, c, d = train_test_split(xs, y, test_size=ukuran, random_state=0)
        if knn:
            daftar = [accuracy_score(d, KNeighborsClassifier(k, metric="euclidean").fit(a, c).predict(b))
                      for k in range(1, 21)]
            k = daftar.index(max(daftar)) + 1
            model = KNeighborsClassifier(k, metric="euclidean").fit(a, c)
        else:
            daftar, k = None, None
            model = GaussianNB().fit(a, c)
        hasil[s] = dict(model=model, k=k, daftar=daftar, latih=(a, c), uji=(b, d),
                        akurasi=accuracy_score(d, model.predict(b)))
    terbaik = max(hasil, key=lambda s: hasil[s]["akurasi"])  # skenario dengan akurasi tertinggi
    skenario = st.sidebar.selectbox(
        "Skenario pembagian data", list(SKENARIO), index=list(SKENARIO).index(terbaik),
        key=f"skenario{metode}{nama}", format_func=lambda s: f"{s} ★ terbaik" if s == terbaik else s,
        help="Contoh 80:20 artinya 80% data untuk belajar, 20% untuk menguji. Otomatis memilih skenario terbaik.")
    h = hasil[skenario]

    kepala(f"{metode} pada data {nama}", ANALOGI[metode],
           [(len(df), "data"), (len(h["latih"][1]), "data latih"), (len(h["uji"][1]), "data uji"),
            (f"{h['akurasi']:.1%}", "akurasi" + (" (terbaik)" if skenario == terbaik else ""))])
    with st.expander("Cara kerja metode ini"):
        st.markdown(CARA_KERJA[metode])
    tab1, tab2, tab3, tab4 = st.tabs(["Prediksi", "Peta data", "Evaluasi", "Data"])

    with tab1:
        kiri, kanan = st.columns(2, gap="large")
        with kiri.container(border=True):
            st.markdown("**Atur nilai atribut**")
            nilai = []
            for j, nm in enumerate(kolom):
                lo, hi, med = float(x[:, j].min()), float(x[:, j].max()), float(np.median(x[:, j]))
                if nama == "Iris":
                    nilai.append(st.slider(nm, lo, hi, med, 0.1, key=f"{metode}{nama}{j}"))
                else:
                    nilai.append(st.slider(nm, int(lo), int(hi), int(med), key=f"{metode}{nama}{j}"))
            if knn:
                st.divider()
                k = st.slider("Nilai K (jumlah tetangga)", 1, 20, h["k"], key=f"k{nama}{skenario}",
                              help="Nilai awal adalah K dengan akurasi terbaik.")
        model = h["model"]
        if knn:
            model = KNeighborsClassifier(k, metric="euclidean").fit(*h["latih"])
        q = np.array([nilai], dtype=float)
        if knn:
            q = scaler.transform(q)
        warna = {str(c): WARNA[i % len(WARNA)] for i, c in enumerate(model.classes_)}
        proba = model.predict_proba(q)[0]
        pred = str(model.predict(q)[0])
        with kanan:
            kartu_hasil(pred, KETERANGAN.get(pred, "Kelas hasil tebakan model"), warna[pred])
            st.markdown("**Peluang tiap kelas**")
            for kelas, p in zip(model.classes_, proba):
                batang(kelas, float(p), warna[str(kelas)])
        if knn:
            jarak, idx = model.kneighbors(q)
            hitung = Counter(h["latih"][1][idx[0]])
            rincian = ", ".join(f"{n} tetangga berkelas <b>{c}</b>" for c, n in hitung.most_common())
            paham(f"Dari {k} data latih yang paling mirip dengan input Anda, {rincian}. "
                  f"Kelas terbanyak menang, jadi hasilnya <b>{pred}</b>.", "Alasan model")
        else:
            urut = np.argsort(proba)[::-1]
            if len(urut) > 1:
                paham(f"Model menghitung peluang setiap kelas dari ciri-ciri yang Anda masukkan. "
                      f"Kelas <b>{model.classes_[urut[0]]}</b> paling besar ({proba[urut[0]]:.1%}), "
                      f"mengungguli <b>{model.classes_[urut[1]]}</b> ({proba[urut[1]]:.1%}).", "Alasan model")
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown("**Prediksi di semua skenario**")
            st.dataframe(pd.DataFrame(
                [{"Skenario": s, "Prediksi": str(v["model"].predict(q)[0])} for s, v in hasil.items()]),
                hide_index=True, use_container_width=True)
        with c2:
            if knn:
                st.markdown(f"**{k} tetangga terdekat**")
                tabel = pd.DataFrame(scaler.inverse_transform(h["latih"][0][idx[0]]).round(2), columns=kolom)
                tabel[target] = h["latih"][1][idx[0]]
                tabel["Jarak"] = jarak[0].round(3)
                st.dataframe(tabel, hide_index=True, use_container_width=True)

    with tab2:
        st.subheader("Posisi data baru di antara data lain")
        c1, c2 = st.columns(2)
        fx = c1.selectbox("Sumbu X", kolom, index=0)
        fy = c2.selectbox("Sumbu Y", kolom, index=min(1, len(kolom) - 1))
        qx, qy = nilai[kolom.index(fx)], nilai[kolom.index(fy)]
        st.altair_chart(peta_sebaran(df, target, fx, fy, qx, qy, warna, nama != "Iris"), use_container_width=True)
        paham("Setiap titik berwarna adalah satu data, warnanya menunjukkan kelas. Berlian hitam adalah data baru "
              "dari slider. Makin dekat berlian ke satu kelompok warna, makin besar peluang model memilih kelas itu."
              + (" Titik digeser sedikit agar tidak menumpuk." if nama != "Iris" else ""), "Cara membaca")

    with tab3:
        b, d = h["uji"]
        y_pred = model.predict(b)
        m1, m2 = st.columns([1, 2], gap="medium")
        m1.metric("Akurasi", f"{accuracy_score(d, y_pred):.1%}")
        m2.info(f"Artinya, {int((d == y_pred).sum())} dari {len(d)} data uji ditebak dengan benar.")
        if knn:
            st.subheader("Akurasi untuk setiap nilai K")
            st.line_chart(pd.DataFrame({s: v["daftar"] for s, v in hasil.items()}, index=range(1, 21)),
                          color=[TEAL, AMBER, INDIGO], x_label="Nilai K", y_label="Akurasi")
            st.caption(f"K terbaik di skenario ini: {h['k']} ({h['akurasi']:.1%}). "
                       "Tiap garis adalah satu skenario pembagian data.")
        st.subheader("Perbandingan skenario")
        st.dataframe(pd.DataFrame(
            [{"Skenario": s, "K": v["k"] or "-", "Akurasi (%)": round(v["akurasi"] * 100, 1),
              "Terbaik": "★" if s == terbaik else ""}
             for s, v in hasil.items()]).astype(str), hide_index=True, use_container_width=True)
        st.caption(f"Skenario terbaik: {terbaik} dengan akurasi {hasil[terbaik]['akurasi']:.1%}"
                   + (f" (K = {hasil[terbaik]['k']})." if knn else "."))
        kelas = list(model.classes_)
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.subheader("Confusion matrix")
            st.altair_chart(peta_confusion(confusion_matrix(d, y_pred, labels=kelas), kelas),
                            use_container_width=True)
            paham("Baris adalah kelas asli, kolom adalah tebakan model. Angka di diagonal (kiri atas ke kanan bawah) "
                  "adalah tebakan yang benar. Angka di luar diagonal adalah kesalahan.", "Cara membaca")
        with c2:
            st.subheader("Classification report")
            st.dataframe(pd.DataFrame(classification_report(d, y_pred, output_dict=True, zero_division=0)).T.round(2),
                         use_container_width=True)
            paham("<b>Precision</b>: dari semua tebakan suatu kelas, berapa yang benar. "
                  "<b>Recall</b>: dari semua data asli suatu kelas, berapa yang berhasil ditemukan. "
                  "<b>F1</b>: gabungan keduanya.", "Istilah")
        if not knn:
            with st.expander("Parameter model"):
                st.write("Prior", pd.DataFrame(model.class_prior_, index=kelas, columns=["Prior"]))
                st.write("Rata-rata", pd.DataFrame(model.theta_, index=kelas, columns=kolom))
                st.write("Varians", pd.DataFrame(model.var_, index=kelas, columns=kolom))

    with tab4:
        st.subheader("Jumlah data per kelas")
        st.bar_chart(df[target].value_counts(), color=TEAL)
        st.subheader("Isi dataset")
        st.dataframe(df, use_container_width=True)
        st.subheader("Ringkasan statistik")
        st.dataframe(df.describe().round(2), use_container_width=True)


def halaman_regresi():
    if not os.path.exists(FILE_RUMAH):
        st.error(f"Data tidak ditemukan. Taruh DatasetHargaRumah.xlsx di folder: {FOLDER}")
        st.stop()
    st.sidebar.divider()
    ukuran = st.sidebar.slider("Ukuran data uji", 0.1, 0.5, 0.2, 0.05,
                               help="0,2 artinya 20% data dipakai untuk menguji model.")
    df = pd.read_excel(FILE_RUMAH)
    fitur, target = list(df.columns[:5]), df.columns[5]
    x, y = df[fitur].to_numpy(dtype=float), df[target].to_numpy(dtype=float)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=ukuran, random_state=0)
    model = LinearRegression().fit(x_train, y_train)
    y_pred = model.predict(x_test)

    kepala("Regresi Linear: harga rumah", ANALOGI["Regresi"],
           [(len(df), "data"), (len(y_train), "data latih"), (len(y_test), "data uji"),
            (f"{r2_score(y_test, y_pred):.2f}", "R²")])
    with st.expander("Cara kerja metode ini"):
        st.markdown(CARA_KERJA["Regresi"])
    tab1, tab2, tab3 = st.tabs(["Prediksi", "Evaluasi", "Data"])
    with tab1:
        kiri, kanan = st.columns(2, gap="large")
        with kiri.container(border=True):
            st.markdown("**Isi atribut rumah**")
            nilai = [st.number_input(n, min_value=0.0, value=float(df[n].median()), step=1.0) for n in fitur]
        harga = float(model.predict([nilai])[0])
        with kanan:
            kartu_hasil(f"{harga:,.0f} juta", f"Rumah dengan atribut yang Anda isi", INDIGO, "Perkiraan harga")
            paham(f"Model menjumlahkan kontribusi tiap atribut ditambah nilai dasar (intercept) "
                  f"{model.intercept_:,.1f}. Batang di bawah menunjukkan atribut mana yang paling menaikkan "
                  f"atau menurunkan harga.", "Cara model menghitung")
        kontribusi = pd.DataFrame({"Atribut": fitur + ["Intercept"],
                                   "Kontribusi": list(model.coef_ * np.array(nilai)) + [model.intercept_]})
        kontribusi["Arah"] = np.where(kontribusi["Kontribusi"] >= 0, "Menaikkan", "Menurunkan")
        st.subheader("Rincian harga")
        st.altair_chart(alt.Chart(kontribusi).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("Atribut:N", sort=None, title=None), x=alt.X("Kontribusi:Q", title="Kontribusi (juta)"),
            color=alt.Color("Arah:N", scale=alt.Scale(domain=["Menaikkan", "Menurunkan"], range=[TEAL, "#D1495B"])),
            tooltip=["Atribut", alt.Tooltip("Kontribusi:Q", format=",.1f")]).properties(height=240),
            use_container_width=True)
        st.markdown("**Koefisien tiap atribut**")
        st.dataframe(pd.DataFrame({"Atribut": fitur, "Koefisien": model.coef_.round(3)}),
                     hide_index=True, use_container_width=True)
        st.caption("Koefisien menunjukkan berapa juta harga berubah jika atribut itu naik satu satuan.")
    with tab2:
        mse = mean_squared_error(y_test, y_pred)
        angka = {"MAE": mean_absolute_error(y_test, y_pred), "MSE": mse,
                 "RMSE": np.sqrt(mse), "R²": r2_score(y_test, y_pred)}
        for kol, (n, v) in zip(st.columns(4, gap="medium"), angka.items()):
            kol.metric(n, f"{v:,.3f}")
        st.info(f"Rata-rata tebakan meleset sekitar {angka['MAE']:,.0f} juta. "
                f"Model menjelaskan {angka['R²']:.1%} variasi harga pada data uji.")
        paham("<b>MAE</b> adalah rata-rata selisih tebakan dengan harga asli. <b>RMSE</b> mirip MAE tetapi lebih "
              "menghukum kesalahan besar. <b>R²</b> makin mendekati 1 berarti model makin pas.", "Istilah")
        st.subheader("Harga aktual vs prediksi")
        p = pd.DataFrame({"Aktual": y_test, "Prediksi": y_pred})
        lo, hi = float(min(p.min())), float(max(p.max()))
        titik = alt.Chart(p).mark_circle(size=70, opacity=.7, color=INDIGO).encode(
            x=alt.X("Aktual:Q", scale=alt.Scale(zero=False)), y=alt.Y("Prediksi:Q", scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip("Aktual:Q", format=",.1f"), alt.Tooltip("Prediksi:Q", format=",.1f")])
        garis = alt.Chart(pd.DataFrame({"x": [lo, hi], "y": [lo, hi]})).mark_line(
            color=AMBER, strokeDash=[6, 4], strokeWidth=2).encode(x="x:Q", y="y:Q")
        st.altair_chart((garis + titik).properties(height=380).interactive(), use_container_width=True)
        st.caption("Garis putus-putus adalah prediksi sempurna. Makin dekat titik ke garis, makin tepat tebakannya.")
    with tab3:
        st.subheader("Isi dataset")
        st.dataframe(df, use_container_width=True)
        st.subheader("Hubungan atribut dengan harga")
        pilih = st.selectbox("Atribut", fitur)
        st.scatter_chart(df, x=pilih, y=target, color=TEAL)
        st.subheader("Korelasi Pearson")
        st.dataframe(df.corr(numeric_only=True).round(2), use_container_width=True)
        st.caption("Angka mendekati 1 atau -1 berarti hubungannya kuat. Mendekati 0 berarti hampir tidak berhubungan.")


st.sidebar.markdown('<div class="merek">ML Demo</div><div class="sub">Klasifikasi dan regresi</div>',
                    unsafe_allow_html=True)
menu = st.sidebar.radio("Pilih model", ["Beranda", "KNN", "Naive Bayes", "Regresi Harga Rumah"])
if menu == "Beranda":
    beranda()
elif menu == "Regresi Harga Rumah":
    halaman_regresi()
else:
    halaman_klasifikasi(menu)