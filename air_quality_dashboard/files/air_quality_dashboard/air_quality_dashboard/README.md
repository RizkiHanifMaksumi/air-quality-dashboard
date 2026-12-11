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

## Halaman (setiap halaman: kotak INTINYA di atas, grafik di dalam tab, INTERPRETASI di bawah tiap grafik)
1. Overview – gauge status terkini, KPI, tren PM2.5, suhu & kelembapan, ringkasan harian, proporsi kategori
2. Analisis Polutan – ringkasan statistik, tren, profil per jam & heatmap, polutan dominan (sub-indeks ISPU)
3. SPKU vs LCS – MAE/RMSE/MAPE/bias/Pearson, time series & scatter, bias per periode hari, kalibrasi SLR & MLR (+ uji hold-out)
4. Pola Lingkungan – heatmap korelasi, suhu/kelembapan/gas/angin vs PM2.5, pola harian
5. Analisis Statistik – Shapiro-Wilk, Pearson, paired t-test + Welch (hari kerja vs akhir pekan), ANOVA (SPKU & LCS), Chi-Square, McNemar, catatan autokorelasi
6. Informasi & Rekomendasi – rekomendasi berprioritas per pemangku kepentingan, pola jam & hari, peringatan dini (episode), jawaban 6 pertanyaan, unduh Excel
7. Data & Kualitas Data – struktur sheet, log cleaning, missing, outlier, detail data + unduh CSV/Excel

Sidebar: navigasi, ⚙️ Filter (tanggal, jam, SPKU/LCS, Raw/Valid, polutan), 📂 Data & imputasi (unggah file, imputasi seperti laporan).

## Catatan metodologi
- Kunci penggabungan: `waktu (WIB)`, dibulatkan ke jam penuh; deret jam direindeks untuk mendeteksi jam hilang.
- Missing value tidak diimputasi; analisis memakai pasangan data yang tersedia.
- Outlier (IQR 1,5×) hanya ditandai, tidak dibuang; hanya nilai di luar rentang fisik yang dikosongkan.
- Kategori memakai titik batas ISPU (Permen LHK P.14/2020) pada data per jam sebagai pendekatan.
