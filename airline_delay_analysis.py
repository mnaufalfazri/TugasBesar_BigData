# ============================================================
#  FINAL PROJECT — AI & BIG DATA
#  Topik  : Prediksi Keterlambatan Penerbangan (Airline Delay)
#  Versi  : LOCAL (VS Code / Jupyter Notebook)
#  Tools  : PySpark, Scikit-learn, Matplotlib, Seaborn
# ============================================================
#
#  CARA MENJALANKAN:
#  Lihat README_LOCAL.md untuk panduan instalasi lengkap.
#  Jalankan: python airline_delay_local.py
#  Atau buka sebagai Jupyter: jupyter notebook
# ============================================================


# ╔══════════════════════════════════════════════════════════╗
# ║  FASE 0 — IMPORT & KONFIGURASI PATH                     ║
# ╚══════════════════════════════════════════════════════════╝

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import (
    col,
    avg,
    count,
    when,
    isnan,
    concat,
    lit,
    trim,
    to_date,
    regexp_replace,
    year,
    month,
    dayofmonth,
    dayofweek,
    min as spark_min,
    max as spark_max,
)
from pyspark.sql.types import IntegerType, DoubleType, StringType

from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
)

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
    classification_report,
)

warnings.filterwarnings("ignore")
plt.rcParams["figure.dpi"] = 130
plt.rcParams["font.family"] = "DejaVu Sans"

# ─────────────────────────────────────────────
#  ⚙️  KONFIGURASI PATH — SESUAIKAN DI SINI
# ─────────────────────────────────────────────
# Ganti dengan path folder dataset di laptop Anda
# Contoh Windows : r"C:\Users\NamaAnda\Documents\TUBES BIG DATA"
# Contoh Mac/Linux: "/Users/NamaAnda/Documents/TUBES BIG DATA"

BASE_DIR = (
    r"E:\TELKOM THINGS\SEMESTER 6\Big Data\tubes\air_line_analysis"  # ← GANTI INI
)
DATASET_PATH = os.path.join(BASE_DIR, "*.csv")
OUTPUT_PATH = os.path.join(BASE_DIR, "output")
os.makedirs(OUTPUT_PATH, exist_ok=True)

print("✅ Library berhasil diimport.")
print(f"📂 Dataset path : {DATASET_PATH}")
print(f"📁 Output path  : {OUTPUT_PATH}")


# ╔══════════════════════════════════════════════════════════╗
# ║  FASE 1 — INISIALISASI SPARK & LOAD DATA                ║
# ╚══════════════════════════════════════════════════════════╝

# ------ Cell 1.1 : Buat SparkSession ------
# Memory disesuaikan untuk lokal — ubah "12g" jika RAM laptop < 16GB
# RAM 8GB  → gunakan "4g"
# RAM 16GB → gunakan "8g"  (default)
# RAM 32GB → gunakan "16g"

# Fix winutils Windows — set HADOOP_HOME via kode (tidak perlu set manual di System)
os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PATH"] = os.environ["PATH"] + r";C:\hadoop\bin"

RAM_DRIVER = "6g"  # ← sesuaikan dengan RAM laptop Anda (Anda: 16GB → pakai 6g)
RAM_EXECUTOR = "4g"

spark = (
    SparkSession.builder.appName("AirlineDelayAnalysis_Local")
    .config("spark.driver.memory", RAM_DRIVER)
    .config("spark.executor.memory", RAM_EXECUTOR)
    .config("spark.sql.shuffle.partitions", "100")
    .config("spark.driver.maxResultSize", "4g")
    .config("spark.local.dir", os.path.join(BASE_DIR, "spark_tmp"))
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")
print(f"✅ SparkSession aktif — versi {spark.version}")

# ------ Cell 1.2 : Cek file dataset ------
all_files = sorted([f for f in os.listdir(BASE_DIR) if f.endswith(".csv")])
print(f"\n📂 File CSV ditemukan ({len(all_files)} file):")
for f in all_files:
    size_mb = os.path.getsize(os.path.join(BASE_DIR, f)) / (1024 * 1024)
    print(f"   {f:<20} ({size_mb:.0f} MB)")

# ------ Cell 1.3 : Load semua CSV sekaligus ------
print("\n⏳ Loading dataset... (proses ini 2–5 menit)")

df_raw = spark.read.csv(DATASET_PATH, header=True, inferSchema=True)

total_rows = df_raw.count()
total_cols = len(df_raw.columns)

print(f"\n{'='*55}")
print(f"  DATASET BERHASIL DIMUAT")
print(f"{'='*55}")
print(f"  Total baris  : {total_rows:>15,}")
print(f"  Total kolom  : {total_cols:>15,}")
print(f"{'='*55}\n")

df_raw.printSchema()

# ------ Cell 1.4 : Preview data ------
print("📋 Preview 5 baris pertama:")
df_raw.show(5, truncate=False)

# ------ Cell 1.5 : Statistik deskriptif ------
key_cols = ["ARR_DELAY", "DEP_DELAY", "DISTANCE", "AIR_TIME", "TAXI_IN", "TAXI_OUT"]
key_cols = [c for c in key_cols if c in df_raw.columns]
print("📊 Statistik deskriptif:")
df_raw.select(key_cols).describe().show()


# ╔══════════════════════════════════════════════════════════╗
# ║  FASE 2 — CLEANING DATA                                 ║
# ╚══════════════════════════════════════════════════════════╝

print("🔧 Cleaning dataset...")

# ------ Cell 2.1 : Hapus kolom kosong ------
if "Unnamed: 27" in df_raw.columns:
    df_raw = df_raw.drop("Unnamed: 27")

# ------ Cell 2.2 : Konversi FL_DATE ------
if "FL_DATE" in df_raw.columns:
    df_raw = df_raw.withColumn("FL_DATE", to_date(col("FL_DATE"), "yyyy-MM-dd"))

# ------ Cell 2.3 : Buat fitur waktu dari FL_DATE ------
if "FL_DATE" in df_raw.columns:
    df_raw = (
        df_raw.withColumn("YEAR", year("FL_DATE"))
        .withColumn("MONTH", month("FL_DATE"))
        .withColumn("DAY_OF_MONTH", dayofmonth("FL_DATE"))
        .withColumn("DAY_OF_WEEK", dayofweek("FL_DATE"))
    )

# ------ Cell 2.4 : Cast kolom numerik ------
numeric_cols = [
    "CRS_DEP_TIME",
    "DEP_TIME",
    "DEP_DELAY",
    "TAXI_OUT",
    "WHEELS_OFF",
    "WHEELS_ON",
    "TAXI_IN",
    "CRS_ARR_TIME",
    "ARR_TIME",
    "ARR_DELAY",
    "CANCELLED",
    "DIVERTED",
    "CRS_ELAPSED_TIME",
    "ACTUAL_ELAPSED_TIME",
    "AIR_TIME",
    "DISTANCE",
    "CARRIER_DELAY",
    "WEATHER_DELAY",
    "NAS_DELAY",
    "SECURITY_DELAY",
    "LATE_AIRCRAFT_DELAY",
]

for c in numeric_cols:
    if c in df_raw.columns:
        df_raw = df_raw.withColumn(
            c, regexp_replace(col(c).cast("string"), ",", "").cast(DoubleType())
        )

# Juga bersihkan string kosong/null pada ARR_DELAY
if "ARR_DELAY" in df_raw.columns:
    df_raw = df_raw.withColumn(
        "ARR_DELAY",
        when(
            trim(col("ARR_DELAY").cast("string")).isin(
                "", "NA", "NULL", "null", "None"
            ),
            None,
        )
        .otherwise(col("ARR_DELAY"))
        .cast(DoubleType()),
    )

# ------ Cell 2.5 : Filter data valid ------
# Buang penerbangan yang dibatalkan atau dialihkan
filter_conditions = col("ARR_DELAY").isNotNull()
if "CANCELLED" in df_raw.columns:
    filter_conditions = filter_conditions & (col("CANCELLED") == 0)
if "DIVERTED" in df_raw.columns:
    filter_conditions = filter_conditions & (col("DIVERTED") == 0)

df_clean = df_raw.filter(filter_conditions)

# Filter outlier ekstrem
df_clean = df_clean.filter((col("ARR_DELAY") >= -120) & (col("ARR_DELAY") <= 500))

print(f"\n✅ Data valid setelah cleaning: {df_clean.count():,} baris")

# ------ Cell 2.6 : Cek rentang tahun ------
df_clean.select(
    spark_min("YEAR").alias("tahun_awal"), spark_max("YEAR").alias("tahun_akhir")
).show()

# ------ Cell 2.7 : Analisis missing values ------
print("🔍 Missing values setelah cleaning:")
missing_counts = df_clean.select(
    [
        count(when(col(c).isNull(), c)).alias(c)
        for c in df_clean.columns
        if df_clean.schema[c].dataType.typeName()
        in ("double", "float", "integer", "long")
    ]
)
missing_pd = missing_counts.toPandas().T.reset_index()
missing_pd.columns = ["kolom", "jumlah_missing"]
missing_pd["persen_missing"] = (
    missing_pd["jumlah_missing"] / df_clean.count() * 100
).round(2)
missing_pd = missing_pd[missing_pd["jumlah_missing"] > 0].sort_values(
    "persen_missing", ascending=False
)
print(missing_pd.to_string(index=False))


# ╔══════════════════════════════════════════════════════════╗
# ║  FASE 3 — EKSPLORASI DATA (EDA)                         ║
# ╚══════════════════════════════════════════════════════════╝

print("\n📊 Menyiapkan data visualisasi...")

# ------ Cell 3.1 : Tren per tahun ------
delay_year = (
    df_clean.groupBy("YEAR")
    .agg(
        avg("ARR_DELAY").alias("avg_delay"),
        count("*").alias("total_flights"),
        (count(when(col("ARR_DELAY") > 15, True)) / count("*") * 100).alias(
            "pct_delayed"
        ),
    )
    .orderBy("YEAR")
    .toPandas()
)

print("📅 Tren per tahun:")
print(delay_year.to_string(index=False))

# ------ Cell 3.2 : Statistik per maskapai ------
carrier_stats = (
    df_clean.groupBy("OP_CARRIER")
    .agg(
        avg("ARR_DELAY").alias("avg_delay"),
        count("*").alias("total_flights"),
        (count(when(col("ARR_DELAY") > 15, True)) / count("*") * 100).alias(
            "pct_delayed"
        ),
    )
    .filter(col("total_flights") > 10000)
    .orderBy(col("avg_delay").desc())
    .toPandas()
)

# ------ Cell 3.3 : Delay per jam keberangkatan ------
delay_hour = (
    df_clean.filter(col("CRS_DEP_TIME").isNotNull())
    .withColumn("DEP_HOUR", (col("CRS_DEP_TIME") / 100).cast(IntegerType()))
    .filter((col("DEP_HOUR") >= 0) & (col("DEP_HOUR") <= 23))
    .groupBy("DEP_HOUR")
    .agg(avg("ARR_DELAY").alias("avg_delay"))
    .orderBy("DEP_HOUR")
    .toPandas()
)

# ------ Cell 3.4 : Delay per hari ------
day_names = {
    1: "Senin",
    2: "Selasa",
    3: "Rabu",
    4: "Kamis",
    5: "Jumat",
    6: "Sabtu",
    7: "Minggu",
}

delay_dow = (
    df_clean.filter(col("DAY_OF_WEEK").isNotNull())
    .groupBy("DAY_OF_WEEK")
    .agg(avg("ARR_DELAY").alias("avg_delay"))
    .orderBy("DAY_OF_WEEK")
    .toPandas()
)
delay_dow["hari"] = delay_dow["DAY_OF_WEEK"].map(day_names)

# ------ Cell 3.5 : Top 15 rute delay tertinggi ------
route_delay = (
    df_clean.filter(col("ORIGIN").isNotNull() & col("DEST").isNotNull())
    .withColumn("ROUTE", concat(col("ORIGIN"), lit("→"), col("DEST")))
    .groupBy("ROUTE")
    .agg(avg("ARR_DELAY").alias("avg_delay"), count("*").alias("total_flights"))
    .filter(col("total_flights") > 5000)
    .orderBy(col("avg_delay").desc())
    .limit(15)
    .toPandas()
)

# ------ Cell 3.6 : Heatmap jam vs hari ------
heatmap_spark = (
    df_clean.filter(col("CRS_DEP_TIME").isNotNull() & col("DAY_OF_WEEK").isNotNull())
    .withColumn("DEP_HOUR", (col("CRS_DEP_TIME") / 100).cast(IntegerType()))
    .filter((col("DEP_HOUR") >= 0) & (col("DEP_HOUR") <= 23))
    .groupBy("DAY_OF_WEEK", "DEP_HOUR")
    .agg(avg("ARR_DELAY").alias("avg_delay"))
    .toPandas()
)

heatmap_pivot = heatmap_spark.pivot(
    index="DAY_OF_WEEK", columns="DEP_HOUR", values="avg_delay"
)
heatmap_pivot.index = [day_names.get(i, str(i)) for i in heatmap_pivot.index]


# ╔══════════════════════════════════════════════════════════╗
# ║  FASE 4 — VISUALISASI EDA (5 Grafik)                    ║
# ╚══════════════════════════════════════════════════════════╝

# ------ Grafik 1 : Tren Delay 2009-2019 ------
fig, ax1 = plt.subplots(figsize=(12, 5))
ax1.bar(
    delay_year["YEAR"],
    delay_year["total_flights"] / 1e6,
    color="#BFDBFE",
    alpha=0.7,
    label="Jumlah Penerbangan (juta)",
)
ax1.set_xlabel("Tahun", fontsize=12)
ax1.set_ylabel("Jumlah Penerbangan (juta)", fontsize=12, color="#64748B")
ax1.tick_params(axis="y", labelcolor="#64748B")

ax2 = ax1.twinx()
ax2.plot(
    delay_year["YEAR"],
    delay_year["avg_delay"],
    color="#2563EB",
    marker="o",
    linewidth=2.5,
    markersize=7,
    label="Rata-rata Delay (menit)",
)
ax2.set_ylabel("Rata-rata Delay (menit)", fontsize=12, color="#2563EB")
ax2.tick_params(axis="y", labelcolor="#2563EB")

plt.title(
    "Tren Keterlambatan Penerbangan AS (2009–2019)",
    fontsize=14,
    fontweight="bold",
    pad=15,
)
fig.legend(loc="upper right", bbox_to_anchor=(0.88, 0.88), fontsize=10)
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_PATH, "grafik1_tren_delay_pertahun.png"),
    dpi=150,
    bbox_inches="tight",
)
plt.show()
print("✅ Grafik 1 tersimpan.")

# ------ Grafik 2 : Delay per Maskapai ------
fig, ax = plt.subplots(figsize=(10, 7))
mean_val = carrier_stats["avg_delay"].mean()
colors = ["#DC2626" if x > mean_val else "#2563EB" for x in carrier_stats["avg_delay"]]
bars = ax.barh(
    carrier_stats["OP_CARRIER"],
    carrier_stats["avg_delay"],
    color=colors,
    edgecolor="white",
)
ax.axvline(
    x=mean_val,
    color="#F59E0B",
    linestyle="--",
    linewidth=2,
    label=f"Rata-rata ({mean_val:.1f} mnt)",
)
for bar, val in zip(bars, carrier_stats["avg_delay"]):
    ax.text(
        bar.get_width() + 0.3,
        bar.get_y() + bar.get_height() / 2,
        f"{val:.1f}",
        va="center",
        fontsize=9,
    )
ax.set_xlabel("Rata-rata Delay Kedatangan (menit)", fontsize=12)
ax.set_title(
    "Perbandingan Keterlambatan per Maskapai", fontsize=14, fontweight="bold", pad=15
)
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_PATH, "grafik2_delay_per_maskapai.png"),
    dpi=150,
    bbox_inches="tight",
)
plt.show()
print("✅ Grafik 2 tersimpan.")

# ------ Grafik 3 : Heatmap Jam vs Hari ------
fig, ax = plt.subplots(figsize=(16, 6))
sns.heatmap(
    heatmap_pivot,
    cmap="RdYlGn_r",
    linewidths=0.3,
    linecolor="white",
    cbar_kws={"label": "Rata-rata Delay (menit)"},
    ax=ax,
)
ax.set_xlabel("Jam Keberangkatan", fontsize=12)
ax.set_ylabel("Hari", fontsize=12)
ax.set_title(
    "Heatmap Keterlambatan: Hari vs Jam Keberangkatan",
    fontsize=14,
    fontweight="bold",
    pad=15,
)
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_PATH, "grafik3_heatmap_hari_jam.png"),
    dpi=150,
    bbox_inches="tight",
)
plt.show()
print("✅ Grafik 3 tersimpan.")

# ------ Grafik 4 : Distribusi Delay ------
delay_sample = (
    df_clean.filter((col("ARR_DELAY") >= -60) & (col("ARR_DELAY") <= 240))
    .select("ARR_DELAY")
    .sample(fraction=0.05, seed=42)
    .toPandas()
)

fig, ax = plt.subplots(figsize=(12, 5))
ax.hist(
    delay_sample["ARR_DELAY"],
    bins=80,
    color="#3B82F6",
    edgecolor="white",
    linewidth=0.3,
    alpha=0.85,
)
ax.axvline(
    x=0, color="#22C55E", linestyle="-", linewidth=2, label="Tepat waktu (0 mnt)"
)
ax.axvline(
    x=15, color="#F59E0B", linestyle="--", linewidth=2, label="Batas delay (15 mnt)"
)
ax.set_xlabel("Keterlambatan Kedatangan (menit)", fontsize=12)
ax.set_ylabel("Jumlah Penerbangan (sampel 5%)", fontsize=12)
ax.set_title(
    "Distribusi Keterlambatan Kedatangan Penerbangan",
    fontsize=14,
    fontweight="bold",
    pad=15,
)
ax.legend(fontsize=10)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_PATH, "grafik4_distribusi_delay.png"),
    dpi=150,
    bbox_inches="tight",
)
plt.show()
print("✅ Grafik 4 tersimpan.")

# ------ Grafik 5 : Top 15 Rute ------
fig, ax = plt.subplots(figsize=(10, 8))
colors_r = plt.cm.Reds_r(np.linspace(0.3, 0.9, len(route_delay)))
bars = ax.barh(
    route_delay["ROUTE"], route_delay["avg_delay"], color=colors_r, edgecolor="white"
)
for bar, val in zip(bars, route_delay["avg_delay"]):
    ax.text(
        bar.get_width() + 0.2,
        bar.get_y() + bar.get_height() / 2,
        f"{val:.1f} mnt",
        va="center",
        fontsize=9,
    )
ax.set_xlabel("Rata-rata Delay (menit)", fontsize=12)
ax.set_title(
    "Top 15 Rute dengan Keterlambatan Rata-rata Tertinggi\n" "(min. 5.000 penerbangan)",
    fontsize=13,
    fontweight="bold",
    pad=15,
)
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_PATH, "grafik5_top_rute_delay.png"),
    dpi=150,
    bbox_inches="tight",
)
plt.show()
print("✅ Grafik 5 tersimpan.")
print("\n🎉 Seluruh visualisasi EDA berhasil dibuat.")


# ╔══════════════════════════════════════════════════════════╗
# ║  FASE 5 — PREPROCESSING & FEATURE ENGINEERING           ║
# ╚══════════════════════════════════════════════════════════╝

# ------ Cell 5.1 : Seleksi kolom ------
USE_COLS = [
    "YEAR",
    "MONTH",
    "DAY_OF_MONTH",
    "DAY_OF_WEEK",
    "OP_CARRIER",
    "ORIGIN",
    "DEST",
    "CRS_DEP_TIME",
    "DEP_DELAY",
    "CRS_ARR_TIME",
    "ARR_DELAY",
    "DISTANCE",
]
USE_COLS = [c for c in USE_COLS if c in df_clean.columns]
df = df_clean.select(USE_COLS)

print(f"Kolom yang digunakan : {USE_COLS}")
print(f"Baris sebelum filter : {df.count():,}")

df = df.dropna(subset=["ARR_DELAY"])
df = df.filter((col("ARR_DELAY") >= -120) & (col("ARR_DELAY") <= 720))
print(f"Baris setelah filter : {df.count():,}")

# ------ Cell 5.2 : Label biner ------
df = df.withColumn(
    "IS_DELAYED", when(col("ARR_DELAY") > 15, 1).otherwise(0).cast(IntegerType())
)
print("\n📊 Distribusi label IS_DELAYED:")
df.groupBy("IS_DELAYED").count().orderBy("IS_DELAYED").show()

# ------ Cell 5.3 : Feature engineering ------
df = (
    df.withColumn(
        "DEP_HOUR",
        when(
            col("CRS_DEP_TIME").isNotNull(),
            (col("CRS_DEP_TIME") / 100).cast(IntegerType()),
        ).otherwise(0),
    )
    .withColumn(
        "ARR_HOUR",
        when(
            col("CRS_ARR_TIME").isNotNull(),
            (col("CRS_ARR_TIME") / 100).cast(IntegerType()),
        ).otherwise(0),
    )
    .withColumn("IS_WEEKEND", when(col("DAY_OF_WEEK").isin([6, 7]), 1).otherwise(0))
    .withColumn(
        "IS_PEAK_HOUR", when(col("DEP_HOUR").isin([7, 8, 17, 18, 19]), 1).otherwise(0)
    )
    .withColumn(
        "IS_MORNING",
        when((col("DEP_HOUR") >= 5) & (col("DEP_HOUR") < 12), 1).otherwise(0),
    )
    .withColumn(
        "IS_HOLIDAY_MONTH", when(col("MONTH").isin([11, 12, 1, 7]), 1).otherwise(0)
    )
    .withColumn(
        "DEP_DELAY_CLEAN",
        when(col("DEP_DELAY").isNull(), 0.0).otherwise(
            col("DEP_DELAY").cast(DoubleType())
        ),
    )
    .withColumn(
        "DISTANCE_CLEAN",
        when(col("DISTANCE").isNull(), 0.0).otherwise(
            col("DISTANCE").cast(DoubleType())
        ),
    )
    .fillna({"OP_CARRIER": "UNKNOWN", "ORIGIN": "UNKNOWN", "DEST": "UNKNOWN"})
)

print("✅ Feature engineering selesai.")

# ------ Cell 5.4 : Definisi fitur ------
CATEGORICAL_COLS = ["OP_CARRIER", "ORIGIN", "DEST"]
CATEGORICAL_IDX = [c + "_idx" for c in CATEGORICAL_COLS]
NUMERICAL_COLS = [
    "YEAR",
    "MONTH",
    "DAY_OF_MONTH",
    "DAY_OF_WEEK",
    "DEP_HOUR",
    "ARR_HOUR",
    "IS_WEEKEND",
    "IS_PEAK_HOUR",
    "IS_MORNING",
    "IS_HOLIDAY_MONTH",
    "DEP_DELAY_CLEAN",
    "DISTANCE_CLEAN",
]
ALL_FEATURE_COLS = CATEGORICAL_IDX + NUMERICAL_COLS
LABEL_COL = "IS_DELAYED"
FEATURE_NAMES = [
    "Maskapai",
    "Bandara Asal",
    "Bandara Tujuan",
    "Tahun",
    "Bulan",
    "Tanggal",
    "Hari (1-7)",
    "Jam Berangkat",
    "Jam Tiba (jadwal)",
    "Akhir Pekan",
    "Jam Sibuk",
    "Pagi Hari",
    "Bulan Liburan",
    "Dep. Delay (menit)",
    "Jarak (mil)",
]

# ------ Cell 5.5 : Simpan ke Parquet lokal ------
parquet_path = os.path.join(BASE_DIR, "preprocessed.parquet")
print("💾 Menyimpan ke Parquet lokal...")
df.write.parquet(parquet_path, mode="overwrite")
print(f"✅ Tersimpan di: {parquet_path}")

df_verify = spark.read.parquet(parquet_path)
print(f"Verifikasi — baris terbaca: {df_verify.count():,}")


# ╔══════════════════════════════════════════════════════════╗
# ║  FASE 6 — TRAINING MODEL                                ║
# ╚══════════════════════════════════════════════════════════╝

# ------ Cell 6.1 : Load dari Parquet & split ------
df_model = spark.read.parquet(parquet_path)
train_df, test_df = df_model.randomSplit([0.8, 0.2], seed=42)

train_count = train_df.count()
test_count = test_df.count()
print(
    f"Data train : {train_count:,}  ({train_count/(train_count+test_count)*100:.1f}%)"
)
print(f"Data test  : {test_count:,}   ({test_count/(train_count+test_count)*100:.1f}%)")

# ------ Cell 6.2 : Bangun pipeline ------
string_indexers = [
    StringIndexer(inputCol=c, outputCol=c + "_idx", handleInvalid="keep")
    for c in CATEGORICAL_COLS
]
assembler = VectorAssembler(
    inputCols=ALL_FEATURE_COLS, outputCol="features_raw", handleInvalid="keep"
)
scaler = StandardScaler(
    inputCol="features_raw", outputCol="features", withStd=True, withMean=False
)

# ------ Cell 6.3 : Model 1 — Logistic Regression ------
print("\n🔵 Training Logistic Regression (baseline)...")
lr = LogisticRegression(
    featuresCol="features",
    labelCol=LABEL_COL,
    maxIter=20,
    regParam=0.01,
    elasticNetParam=0.0,
)
pipeline_lr = Pipeline(stages=string_indexers + [assembler, scaler, lr])
model_lr = pipeline_lr.fit(train_df)
pred_lr = model_lr.transform(test_df)
print("✅ Logistic Regression selesai.")

# ------ Cell 6.4 : Model 2 — Random Forest ------
print("\n🌲 Training Random Forest (model utama)...")
print("   (estimasi: 10–30 menit di lokal tergantung CPU & RAM)")
rf = RandomForestClassifier(
    featuresCol="features",
    labelCol=LABEL_COL,
    numTrees=100,
    maxDepth=10,
    minInstancesPerNode=20,
    featureSubsetStrategy="sqrt",
    seed=42,
)
pipeline_rf = Pipeline(stages=string_indexers + [assembler, scaler, rf])
model_rf = pipeline_rf.fit(train_df)
pred_rf = model_rf.transform(test_df)
print("✅ Random Forest selesai.")

# ------ Cell 6.5 : Simpan model ------
model_lr.write().overwrite().save(os.path.join(BASE_DIR, "model_lr"))
model_rf.write().overwrite().save(os.path.join(BASE_DIR, "model_rf"))
print("✅ Model tersimpan ke folder lokal.")


# ╔══════════════════════════════════════════════════════════╗
# ║  FASE 7 — EVALUASI MODEL                                ║
# ╚══════════════════════════════════════════════════════════╝

# ------ Cell 7.1 : Hitung semua metrik ------
evaluators = {
    "AUC-ROC": BinaryClassificationEvaluator(
        labelCol=LABEL_COL, metricName="areaUnderROC"
    ),
    "AUC-PR": BinaryClassificationEvaluator(
        labelCol=LABEL_COL, metricName="areaUnderPR"
    ),
    "Accuracy": MulticlassClassificationEvaluator(
        labelCol=LABEL_COL, metricName="accuracy"
    ),
    "F1-Score": MulticlassClassificationEvaluator(labelCol=LABEL_COL, metricName="f1"),
    "Precision": MulticlassClassificationEvaluator(
        labelCol=LABEL_COL, metricName="weightedPrecision"
    ),
    "Recall": MulticlassClassificationEvaluator(
        labelCol=LABEL_COL, metricName="weightedRecall"
    ),
}

results = {}
for name, pred in [("Logistic Regression", pred_lr), ("Random Forest", pred_rf)]:
    results[name] = {metric: ev.evaluate(pred) for metric, ev in evaluators.items()}

# ------ Cell 7.2 : Tampilkan tabel ------
print("\n" + "=" * 65)
print("  PERBANDINGAN PERFORMA MODEL")
print("=" * 65)
print(f"{'Metrik':<18} {'Logistic Regression':>22} {'Random Forest':>18}")
print("-" * 65)
for metric in ["AUC-ROC", "AUC-PR", "Accuracy", "F1-Score", "Precision", "Recall"]:
    lv = results["Logistic Regression"][metric]
    rv = results["Random Forest"][metric]
    print(f"{metric:<18} {lv:>22.4f} {rv:>18.4f}  {'← ✓' if rv > lv else ''}")
print("=" * 65)

pd.DataFrame(results).round(4).to_csv(
    os.path.join(OUTPUT_PATH, "tabel_evaluasi_model.csv")
)
print("✅ Tabel evaluasi tersimpan.")

# ------ Cell 7.3 : Classification report ------
for name, pred in [("Logistic Regression", pred_lr), ("Random Forest", pred_rf)]:
    pred_pd = pred.select(LABEL_COL, "prediction").toPandas()
    print(f"\n📋 Classification Report — {name}:")
    print(
        classification_report(
            pred_pd[LABEL_COL],
            pred_pd["prediction"],
            target_names=["Tidak Delay", "Delay"],
        )
    )


# ╔══════════════════════════════════════════════════════════╗
# ║  FASE 8 — VISUALISASI HASIL MODEL                       ║
# ╚══════════════════════════════════════════════════════════╝

# ------ Grafik 6 : Confusion Matrix ------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (name, pred) in zip(
    axes, [("Logistic Regression", pred_lr), ("Random Forest", pred_rf)]
):
    pred_pd = pred.select(LABEL_COL, "prediction").toPandas()
    cm = confusion_matrix(pred_pd[LABEL_COL], pred_pd["prediction"])
    disp = ConfusionMatrixDisplay(cm, display_labels=["Tidak Delay", "Delay"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix\n{name}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Prediksi", fontsize=10)
    ax.set_ylabel("Aktual", fontsize=10)
plt.suptitle(
    "Perbandingan Confusion Matrix Kedua Model", fontsize=14, fontweight="bold", y=1.02
)
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_PATH, "grafik6_confusion_matrix.png"),
    dpi=150,
    bbox_inches="tight",
)
plt.show()
print("✅ Grafik 6 tersimpan.")

# ------ Grafik 7 : ROC Curve ------
fig, ax = plt.subplots(figsize=(9, 7))
colors_roc = {"Logistic Regression": "#3B82F6", "Random Forest": "#22C55E"}
for name, pred in [("Logistic Regression", pred_lr), ("Random Forest", pred_rf)]:
    prob_pd = pred.select(LABEL_COL, "probability").toPandas()
    y_true = prob_pd[LABEL_COL].values
    y_prob = np.array([float(p[1]) for p in prob_pd["probability"]])
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    ax.plot(
        fpr,
        tpr,
        color=colors_roc[name],
        linewidth=2.5,
        label=f"{name} (AUC = {auc(fpr, tpr):.4f})",
    )
ax.plot(
    [0, 1],
    [0, 1],
    "k--",
    linewidth=1.5,
    alpha=0.5,
    label="Random Classifier (AUC = 0.50)",
)
ax.fill_between(fpr, tpr, alpha=0.05, color="#22C55E")
ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel("False Positive Rate", fontsize=12)
ax.set_ylabel("True Positive Rate", fontsize=12)
ax.set_title(
    "ROC Curve — Perbandingan Model\nPrediksi Keterlambatan Penerbangan",
    fontsize=13,
    fontweight="bold",
    pad=15,
)
ax.legend(loc="lower right", fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_PATH, "grafik7_roc_curve.png"), dpi=150, bbox_inches="tight"
)
plt.show()
print("✅ Grafik 7 tersimpan.")

# ------ Grafik 8 : Feature Importance ------
importances = model_rf.stages[-1].featureImportances.toArray()
n = len(importances)
names_adj = (
    FEATURE_NAMES[:n]
    if len(FEATURE_NAMES) >= n
    else FEATURE_NAMES + [f"Fitur_{i}" for i in range(len(FEATURE_NAMES), n)]
)
feat_df = pd.DataFrame({"feature": names_adj, "importance": importances}).sort_values(
    "importance", ascending=True
)

fig, ax = plt.subplots(figsize=(10, 7))
colors_fi = [
    "#DC2626" if i >= len(feat_df) - 5 else "#93C5FD" for i in range(len(feat_df))
]
ax.barh(feat_df["feature"], feat_df["importance"], color=colors_fi, edgecolor="white")
for i, (_, row) in enumerate(feat_df.iterrows()):
    ax.text(
        row["importance"] + 0.001,
        i,
        f"{row['importance']*100:.2f}%",
        va="center",
        fontsize=9,
    )
ax.set_xlabel("Feature Importance Score", fontsize=12)
ax.set_title(
    "Feature Importance — Random Forest\n" "(5 fitur terpenting ditandai merah)",
    fontsize=13,
    fontweight="bold",
    pad=15,
)
ax.set_xlim(0, feat_df["importance"].max() * 1.2)
ax.grid(True, axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_PATH, "grafik8_feature_importance.png"),
    dpi=150,
    bbox_inches="tight",
)
plt.show()
print("✅ Grafik 8 tersimpan.")

# ------ Grafik 9 : Perbandingan Metrik ------
metrics_plot = ["AUC-ROC", "Accuracy", "F1-Score", "Precision", "Recall"]
lr_vals = [results["Logistic Regression"][m] for m in metrics_plot]
rf_vals = [results["Random Forest"][m] for m in metrics_plot]
x, width = np.arange(len(metrics_plot)), 0.35

fig, ax = plt.subplots(figsize=(11, 6))
bars1 = ax.bar(
    x - width / 2,
    lr_vals,
    width,
    label="Logistic Regression",
    color="#3B82F6",
    alpha=0.85,
    edgecolor="white",
)
bars2 = ax.bar(
    x + width / 2,
    rf_vals,
    width,
    label="Random Forest",
    color="#22C55E",
    alpha=0.85,
    edgecolor="white",
)
for bar in list(bars1) + list(bars2):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.005,
        f"{bar.get_height():.3f}",
        ha="center",
        va="bottom",
        fontsize=9,
    )
ax.set_ylabel("Skor", fontsize=12)
ax.set_title(
    "Perbandingan Metrik Evaluasi Kedua Model", fontsize=14, fontweight="bold", pad=15
)
ax.set_xticks(x)
ax.set_xticklabels(metrics_plot, fontsize=11)
ax.set_ylim(0, 1.12)
ax.legend(fontsize=11)
ax.grid(True, axis="y", alpha=0.3)
ax.axhline(y=0.8, color="#F59E0B", linestyle="--", linewidth=1.5, alpha=0.7)
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_PATH, "grafik9_perbandingan_metrik.png"),
    dpi=150,
    bbox_inches="tight",
)
plt.show()
print("✅ Grafik 9 tersimpan.")


# ╔══════════════════════════════════════════════════════════╗
# ║  FASE 9 — DEMO PREDIKSI & RINGKASAN                     ║
# ╚══════════════════════════════════════════════════════════╝


# ------ Cell 9.1 : Fungsi prediksi ------
def predict_delay(
    maskapai,
    asal,
    tujuan,
    jam_berangkat,
    hari_dalam_minggu,
    bulan,
    jarak_mil,
    dep_delay_menit=0,
):
    """
    Prediksi apakah penerbangan akan terlambat.
    maskapai: kode maskapai ('AA', 'DL', 'WN', dll)
    asal    : kode bandara asal ('LAX', 'JFK', dll)
    tujuan  : kode bandara tujuan
    """
    row = {
        "YEAR": 2019,
        "MONTH": int(bulan),
        "DAY_OF_MONTH": 15,
        "DAY_OF_WEEK": int(hari_dalam_minggu),
        "OP_CARRIER": str(maskapai),
        "ORIGIN": str(asal),
        "DEST": str(tujuan),
        "CRS_DEP_TIME": int(jam_berangkat) * 100,
        "DEP_DELAY": float(dep_delay_menit),
        "CRS_ARR_TIME": (int(jam_berangkat) + 2) * 100,
        "ARR_DELAY": None,
        "DISTANCE": float(jarak_mil),
        "IS_DELAYED": 0,
        "DEP_HOUR": int(jam_berangkat),
        "ARR_HOUR": int(jam_berangkat) + 2,
        "IS_WEEKEND": 1 if hari_dalam_minggu in [6, 7] else 0,
        "IS_PEAK_HOUR": 1 if jam_berangkat in [7, 8, 17, 18, 19] else 0,
        "IS_MORNING": 1 if 5 <= jam_berangkat < 12 else 0,
        "IS_HOLIDAY_MONTH": 1 if bulan in [11, 12, 1, 7] else 0,
        "DEP_DELAY_CLEAN": float(dep_delay_menit),
        "DISTANCE_CLEAN": float(jarak_mil),
    }
    df_input = spark.createDataFrame([row])
    result = model_rf.transform(df_input).select("prediction", "probability").first()
    label = "TERLAMBAT 🔴" if result["prediction"] == 1.0 else "TEPAT WAKTU 🟢"
    prob = float(result["probability"][1]) * 100
    print(f"\n{'='*55}")
    print(f"  HASIL PREDIKSI PENERBANGAN")
    print(f"{'='*55}")
    print(f"  Rute         : {maskapai} | {asal} → {tujuan}")
    print(f"  Jam berangkat: {jam_berangkat:02d}:00")
    print(f"  Hari         : {day_names.get(hari_dalam_minggu, '?')}")
    print(f"  Bulan        : {bulan}")
    print(f"  Jarak        : {jarak_mil:,} mil")
    print(f"{'='*55}")
    print(f"  STATUS       : {label}")
    print(f"  Probabilitas delay > 15 mnt: {prob:.1f}%")
    print(f"{'='*55}\n")
    return result


# ------ Cell 9.2 : Demo prediksi ------
print("🎯 DEMO PREDIKSI:")
predict_delay("AA", "LAX", "JFK", 17, 5, 12, 2475)  # Jumat sore, Desember
predict_delay("DL", "ATL", "ORD", 8, 2, 4, 718)  # Selasa pagi, April

# ------ Cell 9.3 : Ringkasan output ------
print("\n📁 FILE OUTPUT TERSIMPAN:")
print("=" * 55)
for f in sorted(os.listdir(OUTPUT_PATH)):
    fpath = os.path.join(OUTPUT_PATH, f)
    size = os.path.getsize(fpath) / 1024
    print(f"  {f:<45} {size:>8.1f} KB")
print("=" * 55)

best = max(results, key=lambda m: results[m]["AUC-ROC"])
print(f"""
╔══════════════════════════════════════════════╗
║         RINGKASAN FINAL PROJECT              ║
╠══════════════════════════════════════════════╣
║  Dataset  : Airline Delay AS 2009-2019       ║
║  Records  : {total_rows:>12,} penerbangan    ║
║  Fitur    : {len(ALL_FEATURE_COLS):>12} fitur input          ║
║  Label    : IS_DELAYED (0/1)                 ║
╠══════════════════════════════════════════════╣
║  MODEL TERBAIK : {best:<28}║
║  AUC-ROC : {results[best]['AUC-ROC']:>8.4f}                         ║
║  Accuracy: {results[best]['Accuracy']:>8.4f}                         ║
║  F1-Score: {results[best]['F1-Score']:>8.4f}                         ║
╠══════════════════════════════════════════════╣
║  Big Data Tool : Apache Spark (PySpark)      ║
║  Visualisasi   : Matplotlib + Seaborn        ║
║  Storage       : Parquet (Lokal)             ║
╚══════════════════════════════════════════════╝
""")

spark.stop()
print("✅ SparkSession ditutup. Selesai!")
