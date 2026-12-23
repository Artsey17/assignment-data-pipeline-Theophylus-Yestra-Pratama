# Data Preparation & Pipeline Project — Automobile Dataset

**Program:** ReWork Academy — AI Engineering Bootcamp  
**Peserta:** Theophylus Yestra Pratama/AI-78       
**Repository:** `assignment-data-pipeline-Theophylus-Yestra-Pratama`

Project ini membangun pipeline **ETL (Extract, Transform, Load)** menggunakan Python, Pandas, dan NumPy untuk mengolah dataset otomotif mentah (`automobileEDA_dirty_training.csv`) menjadi processed dataset yang bersih, terstandarisasi, dan siap digunakan untuk tahap analisis maupun pemodelan Machine Learning dalam satu kali eksekusi.

![Data Flow Diagram](documentation/data-flow-diagram.png)

---

## 1. Deskripsi & Sumber Dataset

| Informasi | Detail |
|---|---|
| **Sumber Dataset** | `Dataset_Sesi_3.zip` — ReWork Academy AI Engineering Bootcamp (diadaptasi dari *UCI Automobile Dataset / 1985 Auto Imports Database*) |
| **Input Pipeline** | `data/raw/automobileEDA_dirty_training.csv` |
| **Deskripsi** | Dataset tabular berisi spesifikasi teknis kendaraan (merek, tipe bodi, penggerak roda, dimensi, mesin, konsumsi bahan bakar), tingkat risiko asuransi (`symboling`), harga (`price`), dan tanggal transaksi (`transaction_date`). |
| **Prinsip Data** | Dataset mentah di `data/raw/` tidak pernah ditimpa atau diubah; seluruh hasil pengolahan disimpan sebagai file baru di `data/processed/`. |

---

## 2. Struktur Folder Project

```text
assignment-data-pipeline-Theophylus-Yestra-Pratama/
├── data/
│   ├── raw/
│   │   └── automobileEDA_dirty_training.csv   # Dataset mentah (read-only)
│   └── processed/
│       └── automobileEDA_processed.csv        # Hasil otomatis dari pipeline.py
├── src/
│   └── pipeline.py                            # Script utama ETL pipeline
├── documentation/
│   ├── data-flow-diagram.png                  # Diagram alur pengolahan data
│   └── make_diagram.py                        # Script generator diagram
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 3. Kondisi Awal Dataset & Permasalahan yang Ditemukan

Hasil inspeksi awal terhadap `automobileEDA_dirty_training.csv`:

| Aspek Pemeriksaan | Temuan |
|---|---|
| **Ukuran Awal Dataset** | **205 baris × 30 kolom** |
| **Missing Values** | Ditemukan pada 7 kolom: `stroke` (4), `price` (3), `horsepower` (3), `transaction_date` (2), `make` (2), `num-of-doors` (2), `horsepower-binned` (1) — total **17 nilai kosong**. |
| **Duplicate Records** | **4 baris duplikat eksak** (baris 203–206 mengulang baris sebelumnya). |
| **Tipe Data Belum Sesuai** | `transaction_date` masih bertipe `object` (teks); `num-of-doors` dan `num-of-cylinders` berbentuk kata (`two`, `four`, `twelve`) alih-alih numerik (`int`). |
| **Penulisan Kategori Tidak Konsisten** | • `make`: kombinasi huruf kapital & spasi berlebih (`ALFA-ROMERO`, `Audi`, `BMW`, `dodge  `, `mercury  `, `porsche  `) → 27 variasi untuk 22 merek.<br>• `body-style`: `SEDAN`, `Sedan`, `sedan` (7 variasi → seharusnya 5).<br>• `drive-wheels`: `RWD`, `AWD`, `rwd`, `fwd`, `4wd`.<br>• `fuel-system`: `MPFI`, `Mpfi`, `mpfi` (10 variasi → seharusnya 8). |
| **Permasalahan Lain** | • **Format tanggal campuran** dalam `transaction_date`: `YYYY-MM-DD`, `DD/MM/YYYY`, `MM-DD-YYYY`, dan `DD-Mon-YYYY`.<br>• Nilai desimal panjang sisa imputasi sebelumnya pada `horsepower` (`104.256...`), `peak-rpm` (`5125.369...`), dan `bore` (`3.3297...`).<br>• Indikasi *label noise* (mis. `Audi` di blok spesifikasi honda, `BMW` di blok mitsubishi, `toyota` di blok peugot) dan kemungkinan typo numerik (`stroke` 2.19 vs 3.19) — dicatat sebagai temuan, tidak diubah paksa karena tidak ada *ground truth* di dalam pipeline. |

---

## 4. Data Cleaning yang Dilakukan Beserta Alasannya

| No | Permasalahan | Kolom | Metode Cleaning | Alasan Pemilihan Metode | Dampak |
|---|---|---|---|---|---|
| 1 | Spasi berlebih & kapitalisasi tidak seragam | 10 kolom kategorikal (`make`, `body-style`, `drive-wheels`, `fuel-system`, dll.) | `.str.strip()` dan `.str.lower()` (kecuali `horsepower-binned` tetap `Low/Medium/High`) | Dilakukan **sebelum** deduplikasi agar variasi seperti `'dodge  '` dan `'dodge'` dikenali sebagai nilai yang sama. | `make`: 27→22, `body-style`: 7→5, `fuel-system`: 10→8, `drive-wheels`: 5→4 |
| 2 | Baris terduplikasi | Seluruh kolom | `drop_duplicates()` | Data duplikat membiaskan distribusi statistik dan berisiko menyebabkan *data leakage* antara data latih & uji. | **−4 baris** (205 → 201) |
| 3 | Format tanggal campuran | `transaction_date` | Parsing eksplisit berbasis Regex per pola format | Menghindari ambiguitas *auto-parser* Pandas yang rentan menukar hari dan bulan (mis. `06/01/2025`). | `object` → `datetime64` (ISO `YYYY-MM-DD`) |
| 4 | Angka ditulis sebagai teks | `num-of-cylinders`, `num-of-doors` | Mapping kamus kata → bilangan bulat (`int`) | Jumlah pintu dan silinder secara alami bersifat numerik/ordinal sehingga bisa langsung dipakai oleh model. | `object` → `int64` |
| 5 | Missing values pada target | `price` | **Drop rows** (`dropna`) | `price` adalah variabel target utama. Mengimputasi target akan menciptakan label buatan yang menurunkan kualitas evaluasi model. | **−3 baris** (201 → 198) |
| 6 | Missing values numerik | `horsepower`, `stroke` | **Imputasi Median** (+ pembulatan `int` untuk `horsepower`) | Distribusi `horsepower` condong ke kanan (*skewed*, maks 262 hp). Median jauh lebih tahan terhadap *outlier* dibanding mean. | 3 + 4 nilai terisi |
| 7 | Missing values kategorikal berkorelasi | `num-of-doors` | **Modus per grup `body-style`** | Jumlah pintu sangat bergantung pada tipe bodi (kedua baris kosong bertipe `sedan`, sehingga diisi `four`). | 2 nilai terisi |
| 8 | Missing values kategori turunan | `horsepower-binned` | **Equal-width binning** dari `horsepower` (3 bin) | Menjaga konsistensi matematis antara nilai `horsepower` dan kategori bin-nya tanpa mengubah label lama yang sudah ada. | 1 nilai terisi |
| 9 | Missing values merek | `make` | Isi dengan kategori `'unknown'` | Merek tidak bisa ditebak secara akurat tanpa referensi eksternal; kategori eksplisit lebih jujur secara rekayasa data. | 1 nilai terisi |
| 10 | Missing values tanggal | `transaction_date` | Dipertahankan sebagai `NaT` | Bukan fitur wajib pemodelan harga; mengimputasi tanggal akan merekayasa waktu transaksi. | 2 nilai tetap `NaT` |

---

## 5. Data Transformation

| Kolom | Metode Transformasi | Alasan Pemilihan Kolom | Kolom Baru / Perubahan |
|---|---|---|---|
| `price`, `horsepower`, `engine-size`, `curb-weight`, `city-mpg`, `highway-mpg` | **Min-Max Scaling** `((x - min) / (max - min))` | Kolom numerik utama memiliki skala sangat berbeda (mis. `price` 5.118–45.400 vs `city-mpg` 13–49). Menyamakan ke rentang `[0, 1]` mencegah dominasi fitur pada model berbasis jarak/gradien. | 6 kolom baru berakhiran `_scaled` (kolom asli dipertahankan untuk kemudahan audit & perbandingan) |
| `body-style`, `drive-wheels`, `aspiration`, `engine-location`, `engine-type`, `fuel-system` | **One-Hot Encoding** (`pd.get_dummies`) | Variabel kategorikal nominal tanpa urutan alami dengan kardinalitas rendah. | 27 kolom biner (`0`/`1`) berformat `<kolom>_<nilai>` |
| `horsepower-binned` | **Ordinal Encoding** (`Low=0, Medium=1, High=2`) | Memiliki tingkatan urutan alami sehingga representasi ordinal mempertahankan informasi level tenaga. | `horsepower-binned_ordinal` |
| `make` | **Frequency Encoding** (proporsi kemunculan) | Memiliki kardinalitas tinggi (22+ merek). One-hot akan membuat dimensi terlalu *sparse*. | `make_freq` |
| `transaction_date` | **Ekstraksi Fitur Temporal** | Memudahkan analisis musiman dan pola transaksi harian. | `transaction_month`, `transaction_dayofweek` |

### Contoh Perbandingan Sebelum vs Sesudah Transformasi

**1. Min-Max Scaling (Numerik)**

| `price` | `price_scaled` | `horsepower` | `horsepower_scaled` | `engine-size` | `engine-size_scaled` | `city-mpg` | `city-mpg_scaled` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 13495.0 | 0.2080 | 111 | 0.2944 | 130 | 0.2604 | 21 | 0.2222 |
| 16500.0 | 0.2826 | 111 | 0.2944 | 130 | 0.2604 | 21 | 0.2222 |
| 16500.0 | 0.2826 | 154 | 0.4953 | 152 | 0.3434 | 19 | 0.1667 |

**2. Encoding (Kategorikal)**

| `body-style` | `body-style_hatchback` | `body-style_sedan` | `drive-wheels` | `drive-wheels_rwd` | `horsepower-binned` | `horsepower-binned_ordinal` | `make` | `make_freq` |
|---|---:|---:|---|---:|---|---:|---|---:|
| convertible | 0 | 0 | rwd | 1 | Medium | 1 | alfa-romero | 0.0152 |
| hatchback | 1 | 0 | rwd | 1 | Medium | 1 | alfa-romero | 0.0152 |
| sedan | 0 | 1 | fwd | 0 | Medium | 1 | audi | 0.0354 |

---

## 6. Jumlah Data Sebelum dan Sesudah Diproses

| Tahap | Jumlah Baris | Jumlah Kolom | Keterangan |
|---|---:|---:|---|
| **Raw Dataset** | 205 | 30 | Data mentah awal |
| **Setelah Deduplikasi** | 201 | 30 | −4 baris duplikat eksak |
| **Setelah Cleaning** | **198** | 30 | −3 baris dengan `price` kosong |
| **Processed Dataset (Final)** | **198** | **67** | +37 kolom hasil scaling, encoding, & fitur tanggal |

---

## 7. Penjelasan Singkat Alur ETL

Pipeline di `src/pipeline.py` mengikuti arsitektur **ETL (Extract, Transform, Load)** yang modular:

| Tahap ETL | Function di `pipeline.py` | Proses |
|---|---|---|
| **Extract** | `load_data()` | Membaca dataset mentah dari `data/raw/automobileEDA_dirty_training.csv` tanpa mengubah file asli. |
| **Transform** | `inspect_data()` → `clean_data()` → `transform_data()` → `validate_data()` | Memeriksa kondisi awal data, membersihkan masalah kualitas data, melakukan normalisasi & encoding, serta memvalidasi hasil akhir. |
| **Load** | `save_data()` | Menyimpan hasil akhir ke `data/processed/automobileEDA_processed.csv`. |

Seluruh fungsi dirangkai dalam `run_pipeline()` sehingga dapat dieksekusi *end-to-end* dalam satu perintah.

---

## 8. Cara Menginstal Dependency & Menjalankan Pipeline

```bash
# 1. (Opsional) Buat dan aktifkan virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows

# 2. Instal seluruh dependency
pip install -r requirements.txt

# 3. Jalankan pipeline end-to-end dari folder root project
python src/pipeline.py

# 4. (Opsional) Buat ulang Data Flow Diagram
python documentation/make_diagram.py
```

---

## 9. Lokasi Processed Dataset

Output pipeline tersimpan otomatis di:  
`data/processed/automobileEDA_processed.csv` (**198 baris × 67 kolom**).
