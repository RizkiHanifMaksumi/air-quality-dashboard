# Air Quality Monitoring & Analytics Dashboard — Kelapa Gading, Jakarta

Dashboard Streamlit untuk Tubes Data Sains dan Analisis Data: membandingkan SPKU (referensi) dengan
Low-Cost Sensor (LCS), lalu menerjemahkan hasilnya menjadi interpretasi dan rekomendasi otomatis.

## Struktur folder
```
air_quality_dashboard/
├── app.py                  # aplikasi utama: sidebar, filter, 7 halaman, interpretasi & rekomendasi
├── src/
│   ├── data_processing.py  # baca semua sheet, pemetaan kolom, sinkronisasi waktu, cleaning, missing, outlier
│   └── analysis.py         # ISPU, MAE/RMSE/MAPE/Pearson, kalibrasi, Shapiro, t-test, ANOVA, Chi-Square, McNemar
├── data/                   # file Excel dibaca otomatis dari sini (file pertama .xlsx)
├── .streamlit/config.toml  # tema biru tua–putih–abu-abu
├── requirements.txt
└── README.md
```

## Cara menjalankan
```bash
cd air_quality_dashboard
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Browser terbuka di http://localhost:8501. File Excel lain (format kolom sama) bisa diunggah lewat sidebar.

## Halaman
1. Overview Kualitas Udara – KPI, status terkini berwarna, tren PM2.5 dengan pita kategori, suhu & kelembapan
2. Analisis Polutan – statistik, tren, profil per jam, heatmap jam × tanggal, polutan dominan (sub-indeks ISPU)
3. Perbandingan SPKU vs LCS – MAE, RMSE, MAPE, bias, Pearson, scatter 1:1, selisih per jam, simulasi kalibrasi
4. Pola Lingkungan – heatmap korelasi, suhu/kelembapan/gas/angin vs PM2.5, pola harian z-score
5. Analisis Statistik – Shapiro-Wilk, Pearson (+Spearman), paired t-test (+Wilcoxon), ANOVA (+Levene, Kruskal-Wallis, Tukey), Chi-Square (+cek frekuensi harapan) dan McNemar/kappa
6. Informasi & Rekomendasi – jawaban 6 pertanyaan utama + rekomendasi berbasis data + unduh Excel
7. Data & Kualitas Data – struktur sheet, log cleaning, missing value, outlier, tabel detail + unduh CSV/Excel

## Catatan metodologi
- Kunci penggabungan: `waktu (WIB)`, dibulatkan ke jam penuh; deret jam direindeks untuk mendeteksi jam hilang.
- Missing value tidak diimputasi; analisis memakai pasangan data yang tersedia.
- Outlier (IQR 1,5×) hanya ditandai, tidak dibuang; hanya nilai di luar rentang fisik yang dikosongkan.
- Kategori memakai titik batas ISPU (Permen LHK P.14/2020) pada data per jam sebagai pendekatan.
