from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel
import os

BASE_DIR = r"E:\TELKOM THINGS\SEMESTER 6\Big Data\tubes\air_line_analysis"

spark = SparkSession.builder.appName("DemoPrediction").getOrCreate()

model_rf = PipelineModel.load(os.path.join(BASE_DIR, "model_rf"))

print("Model berhasil dimuat")

day_names = {
    1: "Senin",
    2: "Selasa",
    3: "Rabu",
    4: "Kamis",
    5: "Jumat",
    6: "Sabtu",
    7: "Minggu",
}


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
        "ARR_DELAY": 0.0,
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


predict_delay("AA", "LAX", "JFK", 17, 5, 12, 2475)

predict_delay("DL", "ATL", "ORD", 8, 2, 4, 718)
