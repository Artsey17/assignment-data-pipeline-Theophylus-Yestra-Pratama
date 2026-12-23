"""
Automobile Data Preparation & ETL Pipeline
==========================================
ReWork Academy — AI Engineering Bootcamp (Individual Assignment)

Alur ETL:
    Extract   : load_data()       -> Membaca raw CSV dari data/raw/ (read-only)
    Transform : inspect_data()    -> Memeriksa struktur, tipe data, missing, duplikat, kategori
                clean_data()      -> Menangani inkonsistensi teks, duplikat, format tanggal, tipe data, missing values
                transform_data()  -> Min-Max Scaling, One-Hot/Ordinal/Frequency Encoding, fitur tanggal
                validate_data()   -> Validasi kualitas output sebelum disimpan
    Load      : save_data()       -> Menyimpan hasil ke data/processed/automobileEDA_processed.csv

Cara menjalankan dari root project:
    python src/pipeline.py
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Konfigurasi Path & Parameter Pipeline
# --------------------------------------------------------------------------- #
ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT_DIR / "data" / "raw" / "automobileEDA_dirty_training.csv"
PROCESSED_PATH = ROOT_DIR / "data" / "processed" / "automobileEDA_processed.csv"

CATEGORICAL_COLS = [
    "make",
    "aspiration",
    "num-of-doors",
    "body-style",
    "drive-wheels",
    "engine-location",
    "engine-type",
    "num-of-cylinders",
    "fuel-system",
    "horsepower-binned",
]

WORD_TO_NUMBER = {
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "eight": 8,
    "twelve": 12,
}

MINMAX_COLS = [
    "price",
    "horsepower",
    "engine-size",
    "curb-weight",
    "city-mpg",
    "highway-mpg",
]

ONEHOT_COLS = [
    "body-style",
    "drive-wheels",
    "aspiration",
    "engine-location",
    "engine-type",
    "fuel-system",
]

HP_BIN_ORDER = {"Low": 0, "Medium": 1, "High": 2}

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("automobile_pipeline")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)


def _print_section(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


# --------------------------------------------------------------------------- #
# 1. EXTRACT — Membaca Dataset Mentah
# --------------------------------------------------------------------------- #
def load_data(path: Path = RAW_PATH) -> pd.DataFrame:
    """Membaca dataset CSV mentah secara read-only tanpa mengubah file asli."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset mentah tidak ditemukan di: {path}")
    df = pd.read_csv(path)
    log.info("Loaded %s -> %d baris x %d kolom", path.name, df.shape[0], df.shape[1])
    return df


# --------------------------------------------------------------------------- #
# 2. TRANSFORM (A) — Pemeriksaan Awal Dataset (Data Inspection)
# --------------------------------------------------------------------------- #
def inspect_data(df: pd.DataFrame, title: str = "DATA INSPECTION (RAW)") -> dict:
    """Menampilkan laporan kualitas awal dataset ke terminal."""
    _print_section(title)

    print("\n[1] Lima baris pertama dataset:")
    print(df.head())

    print(f"\n[2] Jumlah baris dan kolom: {df.shape[0]} baris x {df.shape[1]} kolom")

    print("\n[3] Nama setiap kolom:")
    print(list(df.columns))

    print("\n[4] Tipe data setiap kolom:")
    print(df.dtypes.to_string())

    missing = df.isna().sum()
    missing_nonzero = missing[missing > 0]
    print("\n[5] Jumlah missing values pada setiap kolom (> 0):")
    print(missing_nonzero.to_string() if not missing_nonzero.empty else "  Tidak ada missing values")

    n_dup = int(df.duplicated().sum())
    print(f"\n[6] Jumlah duplicate records: {n_dup}")

    print("\n[7] Nilai unik pada kolom kategorikal:")
    for col in [c for c in CATEGORICAL_COLS if c in df.columns]:
        values = sorted(map(repr, df[col].dropna().unique()))
        print(f"  - {col} ({len(values)}): {', '.join(values)}")

    print("\n[8] Ringkasan statistik kolom numerik:")
    print(df.describe().T[["min", "mean", "50%", "max"]])

    return {
        "shape": df.shape,
        "missing_total": int(missing.sum()),
        "missing_by_col": missing_nonzero.to_dict(),
        "duplicates": n_dup,
    }


# --------------------------------------------------------------------------- #
# 3. TRANSFORM (B) — Pembersihan Data (Data Cleaning)
# --------------------------------------------------------------------------- #
def _parse_mixed_date(value) -> pd.Timestamp:
    """Mem-parsing 4 format tanggal campuran di kolom `transaction_date` secara deterministik."""
    if pd.isna(value):
        return pd.NaT
    text = str(value).strip()
    patterns = [
        (r"^\d{4}-\d{2}-\d{2}$", "%Y-%m-%d"),        # 2025-01-05
        (r"^\d{2}/\d{2}/\d{4}$", "%d/%m/%Y"),        # 06/01/2025
        (r"^\d{2}-\d{2}-\d{4}$", "%m-%d-%Y"),        # 01-07-2025
        (r"^\d{2}-[A-Za-z]{3}-\d{4}$", "%d-%b-%Y"),  # 08-Jan-2025
    ]
    for regex, fmt in patterns:
        if re.match(regex, text):
            return pd.to_datetime(text, format=fmt)
    return pd.NaT


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Membersihkan teks kategorikal, duplikat, tipe data, dan missing values."""
    _print_section("DATA CLEANING")
    df = df.copy()

    rows_before = len(df)
    missing_before = int(df.isna().sum().sum())
    modified_cols: list[str] = []

    # 3.1 Standarisasi teks kategorikal (trim spasi & huruf kecil) SEBELUM deduplikasi
    for col in CATEGORICAL_COLS:
        df[col] = df[col].astype("string").str.strip()
        if col != "horsepower-binned":
            df[col] = df[col].str.lower()
        modified_cols.append(col)
    df = df.replace({pd.NA: np.nan})
    log.info("Standarisasi spasi & huruf kecil selesai pada %d kolom kategorikal", len(CATEGORICAL_COLS))

    # 3.2 Hapus baris terduplikasi
    df = df.drop_duplicates().reset_index(drop=True)
    duplicates_removed = rows_before - len(df)
    log.info("Menghapus %d baris duplikat", duplicates_removed)

    # 3.3 Perbaiki tipe data (tanggal & jumlah silinder)
    df["transaction_date"] = df["transaction_date"].apply(_parse_mixed_date)
    df["num-of-cylinders"] = df["num-of-cylinders"].map(WORD_TO_NUMBER).astype(int)
    modified_cols.extend(["transaction_date", "num-of-cylinders"])
    log.info("Parsing transaction_date -> datetime64 dan num-of-cylinders -> int")

    # 3.4 Tangani missing values sesuai karakteristik tiap kolom
    # a) price adalah target variabel -> hapus baris kosong agar tidak membuat label buatan
    before_price_drop = len(df)
    df = df.dropna(subset=["price"]).reset_index(drop=True)
    price_dropped = before_price_drop - len(df)
    log.info("Menghapus %d baris dengan missing price (target variabel)", price_dropped)

    # b) horsepower & stroke -> imputasi median (tahan terhadap outlier)
    for col in ["horsepower", "stroke"]:
        n_miss = int(df[col].isna().sum())
        median_val = float(df[col].median())
        df[col] = df[col].fillna(median_val)
        modified_cols.append(col)
        log.info("Imputasi %d missing %s dengan median = %.2f", n_miss, col, median_val)
    df["horsepower"] = df["horsepower"].round().astype(int)

    # c) num-of-doors -> imputasi modus berdasarkan body-style, lalu konversi ke int
    n_doors_miss = int(df["num-of-doors"].isna().sum())
    df["num-of-doors"] = df.groupby("body-style")["num-of-doors"].transform(
        lambda s: s.fillna(s.mode().iloc[0])
    )
    df["num-of-doors"] = df["num-of-doors"].map(WORD_TO_NUMBER).astype(int)
    log.info("Imputasi %d missing num-of-doors dengan modus per body-style -> int", n_doors_miss)

    # d) horsepower-binned -> isi yang kosong dengan equal-width binning dari horsepower
    n_hpbin_miss = int(df["horsepower-binned"].isna().sum())
    bins = np.linspace(df["horsepower"].min(), df["horsepower"].max(), 4)
    derived_bins = pd.cut(
        df["horsepower"],
        bins=bins,
        labels=["Low", "Medium", "High"],
        include_lowest=True,
    ).astype(str)
    df["horsepower-binned"] = df["horsepower-binned"].fillna(derived_bins)
    log.info("Mengisi %d missing horsepower-binned berdasarkan binning horsepower", n_hpbin_miss)

    # e) make -> isi dengan kategori eksplisit 'unknown'
    n_make_miss = int(df["make"].isna().sum())
    df["make"] = df["make"].fillna("unknown")
    log.info("Mengisi %d missing make dengan 'unknown'", n_make_miss)

    # f) transaction_date -> dibiarkan NaT (tidak merekayasa tanggal transaksi)
    n_date_miss = int(df["transaction_date"].isna().sum())
    log.info("Membiarkan %d missing transaction_date sebagai NaT (tidak direkayasa)", n_date_miss)

    rows_after = len(df)
    missing_after = int(df.isna().sum().sum())
    unique_modified = sorted(set(modified_cols))

    print("\nRingkasan Data Cleaning:")
    print(f"  - Jumlah baris sebelum cleaning          : {rows_before}")
    print(f"  - Jumlah baris sesudah cleaning          : {rows_after}")
    print(f"  - Jumlah baris duplikat dihapus          : {duplicates_removed}")
    print(f"  - Jumlah baris missing price dihapus     : {price_dropped}")
    print(f"  - Total missing values sebelum cleaning  : {missing_before}")
    print(f"  - Total missing values sesudah cleaning  : {missing_after} (hanya transaction_date)")
    print(f"  - Kolom yang mengalami perubahan ({len(unique_modified)})   : {', '.join(unique_modified)}")

    return df


# --------------------------------------------------------------------------- #
# 4. TRANSFORM (C) — Transformasi Data (Data Transformation)
# --------------------------------------------------------------------------- #
def min_max_scale(series: pd.Series) -> pd.Series:
    """Normalisasi Min-Max ke rentang [0, 1]."""
    value_range = series.max() - series.min()
    if value_range == 0:
        return pd.Series(0.0, index=series.index)
    return (series - series.min()) / value_range


def transform_data(df: pd.DataFrame) -> pd.DataFrame:
    """Melakukan normalisasi Min-Max, encoding kategorikal, dan ekstraksi fitur tanggal."""
    _print_section("DATA TRANSFORMATION")
    df = df.copy()

    # 4.1 Normalisasi Min-Max pada fitur numerik berskala besar
    for col in MINMAX_COLS:
        df[f"{col}_scaled"] = min_max_scale(df[col])
    log.info("Min-Max Scaling selesai pada kolom: %s", ", ".join(MINMAX_COLS))

    # 4.2 Ordinal Encoding untuk kategori bertingkat (Low < Medium < High)
    df["horsepower-binned_ordinal"] = df["horsepower-binned"].map(HP_BIN_ORDER).astype(int)
    log.info("Ordinal Encoding selesai pada: horsepower-binned -> horsepower-binned_ordinal")

    # 4.3 Frequency Encoding untuk kategori high-cardinality (make: 22+ merek)
    freq_map = df["make"].value_counts(normalize=True)
    df["make_freq"] = df["make"].map(freq_map)
    log.info("Frequency Encoding selesai pada: make -> make_freq")

    # 4.4 One-Hot Encoding untuk kategori nominal low-cardinality
    dummies = pd.get_dummies(df[ONEHOT_COLS], prefix=ONEHOT_COLS, dtype=int)
    df = pd.concat([df, dummies], axis=1)
    log.info(
        "One-Hot Encoding selesai pada %d kolom -> menghasilkan %d kolom biner",
        len(ONEHOT_COLS),
        dummies.shape[1],
    )

    # 4.5 Ekstraksi fitur temporal dari transaction_date
    df["transaction_month"] = df["transaction_date"].dt.month.astype("Int64")
    df["transaction_dayofweek"] = df["transaction_date"].dt.dayofweek.astype("Int64")
    log.info("Ekstraksi fitur tanggal selesai: transaction_month, transaction_dayofweek")

    print("\nContoh perbandingan sebelum vs sesudah transformasi (5 baris pertama):")
    preview_cols = [
        "price",
        "price_scaled",
        "horsepower",
        "horsepower_scaled",
        "horsepower-binned",
        "horsepower-binned_ordinal",
        "make",
        "make_freq",
    ]
    print(df[preview_cols].head())

    return df


# --------------------------------------------------------------------------- #
# 5. VALIDASI KUALITAS DATA (Data Quality Gate)
# --------------------------------------------------------------------------- #
def validate_data(df: pd.DataFrame) -> None:
    """Memastikan dataset hasil akhir memenuhi standar kualitas sebelum disimpan."""
    feature_cols = df.drop(
        columns=["transaction_date", "transaction_month", "transaction_dayofweek"]
    )
    assert not feature_cols.isna().any().any(), "Masih ditemukan missing values pada kolom fitur!"
    assert not df.duplicated().any(), "Masih ditemukan baris duplikat!"
    for col in MINMAX_COLS:
        scaled = df[f"{col}_scaled"]
        assert scaled.min() >= 0.0 and scaled.max() <= 1.0, f"{col}_scaled di luar rentang [0, 1]!"
    log.info("Validasi kualitas data LOLOS (0 missing fitur, 0 duplikat, skala [0, 1] valid)")


# --------------------------------------------------------------------------- #
# 6. LOAD — Menyimpan Processed Dataset
# --------------------------------------------------------------------------- #
def save_data(df: pd.DataFrame, path: Path = PROCESSED_PATH) -> Path:
    """Menyimpan processed dataset sebagai file baru di data/processed/."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, date_format="%Y-%m-%d")
    log.info(
        "Processed dataset tersimpan di %s (%d baris x %d kolom)",
        path.relative_to(ROOT_DIR),
        df.shape[0],
        df.shape[1],
    )
    return path


# --------------------------------------------------------------------------- #
# END-TO-END PIPELINE
# --------------------------------------------------------------------------- #
def run_pipeline() -> pd.DataFrame:
    """Menjalankan seluruh tahapan ETL dalam satu kali eksekusi."""
    raw_df = load_data()                                  # Extract
    inspect_data(raw_df, "DATA INSPECTION (RAW)")         # Transform: Inspect
    clean_df = clean_data(raw_df)                         # Transform: Clean
    processed_df = transform_data(clean_df)               # Transform: Transform
    validate_data(processed_df)                           # Quality Gate
    save_data(processed_df)                               # Load

    _print_section("PIPELINE SELESAI (RINGKASAN)")
    print(f"Dataset mentah   : {raw_df.shape[0]} baris x {raw_df.shape[1]} kolom")
    print(f"Dataset diproses : {processed_df.shape[0]} baris x {processed_df.shape[1]} kolom")
    print(f"Lokasi output    : {PROCESSED_PATH.relative_to(ROOT_DIR)}")
    return processed_df


if __name__ == "__main__":
    run_pipeline()
