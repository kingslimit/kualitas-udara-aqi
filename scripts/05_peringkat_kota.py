"""
05_peringkat_kota.py
Indeks AQI per kota untuk SELURUH periode data, diurutkan dari udara terburuk.

AQI kota = AQI US (EPA 2024) dari RATA-RATA PM2.5 semua hari milik kota itu.
Memakai semua hari yang punya PM2.5 (filter 1-3 saja: duplikat, nilai tidak wajar,
coverage >= 50%). Syarat "minimal 2 gas" TIDAK dipakai, karena indeks ini hanya
membutuhkan PM2.5. Karena itu skrip ini membaca data MENTAH (raw_in), bukan clean_in.

Jalankan:
    docker exec spark /opt/spark/bin/spark-submit /scripts/05_peringkat_kota.py

Keluaran: tabel di layar dan CSV di <BASE>/peringkat_kota (HDFS).
"""
import os

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (DoubleType, IntegerType, LongType, StringType,
                               StructField, StructType)

BASE = os.environ.get("UDARA_BASE", "hdfs://namenode:9000/user/king/airquality")
RAW = f"{BASE}/raw_in"
OUT = f"{BASE}/peringkat_kota"
MIN_COVERAGE = 50.0       # sama dengan 01_bersih_label.py
BATAS_PM25 = 1000.0       # sama dengan 01_bersih_label.py
MIN_HARI = 200            # kota di bawah ini diberi catatan "data tipis"

spark = (SparkSession.builder.appName("05-Peringkat-Kota")
         .config("spark.sql.shuffle.partitions", "8")
         .config("spark.ui.showConsoleProgress", "false").getOrCreate())
spark.sparkContext.setLogLevel("WARN")

skema = StructType([
    StructField("location_id", LongType()), StructField("sensor_id", LongType()),
    StructField("parameter", StringType()), StructField("units", StringType()),
    StructField("date_local", StringType()), StructField("datetime_utc", StringType()),
    StructField("datetime_local", StringType()), StructField("value", DoubleType()),
    StructField("percent_coverage", DoubleType()), StructField("observed_count", IntegerType()),
    StructField("expected_count", IntegerType()),
])
meas = spark.read.option("header", True).schema(skema).csv(f"{RAW}/openaq_measurements.csv")
loc = (spark.read.option("header", True).option("inferSchema", True)
       .csv(f"{RAW}/openaq_locations.csv").select("location_id", "city"))

# PM2.5 saja, filter 1-3 sama seperti skrip 01
pm = (meas.filter(F.col("parameter") == "pm25")
          .dropDuplicates(["location_id", "sensor_id", "date_local"])
          .dropna(subset=["value"])
          .filter((F.col("value") >= 0) & (F.col("value") <= BATAS_PM25))
          .filter(F.least(F.col("percent_coverage"), F.lit(100.0)) >= MIN_COVERAGE))

# satu nilai per stasiun-hari (rata-rata bila ada beberapa sensor), lalu gabung nama kota
harian = (pm.groupBy("location_id", "date_local").agg(F.avg("value").alias("pm25"))
            .join(loc, "location_id", "left")
            .withColumn("tahun", F.substring("date_local", 1, 4)))

# AQI per hari -> persen hari tidak layak (sama dengan label di skrip 01)
BP = [(0.0, 9.0, 0, 50), (9.1, 35.4, 51, 100), (35.5, 55.4, 101, 150),
      (55.5, 125.4, 151, 200), (125.5, 225.4, 201, 300), (225.5, 325.4, 301, 500)]


def aqi_dari(kolom):
    c = F.floor(F.round(kolom * 10, 6)) / 10
    a = None
    for clo, chi, ilo, ihi in BP:
        rumus = F.round((ihi - ilo) / (chi - clo) * (c - clo) + ilo)
        a = F.when(c <= chi, rumus) if a is None else a.when(c <= chi, rumus)
    return a.otherwise(500.0)


harian = harian.withColumn("tidak_layak", F.when(aqi_dari(F.col("pm25")) > 100, 1.0).otherwise(0.0))

kota = (harian.groupBy("city").agg(
    F.countDistinct("location_id").alias("stasiun"),
    F.count("*").alias("hari_data"),
    F.concat_ws(",", F.sort_array(F.collect_set("tahun"))).alias("tahun_ada"),
    F.avg("pm25").alias("pm25_avg"),
    F.avg("tidak_layak").alias("tl_avg")))

kota = (kota.withColumn("rata_pm25", F.round("pm25_avg", 1))
            .withColumn("aqi_kota", aqi_dari(F.col("rata_pm25")).cast("int"))
            .withColumn("persen_tidak_layak", F.round(F.col("tl_avg") * 100, 1))
            .withColumn("kategori",
                        F.when(F.col("aqi_kota") <= 50, "Baik")
                         .when(F.col("aqi_kota") <= 100, "Sedang")
                         .when(F.col("aqi_kota") <= 150, "Tidak Sehat u/ Sensitif")
                         .when(F.col("aqi_kota") <= 200, "Tidak Sehat")
                         .when(F.col("aqi_kota") <= 300, "Sangat Tidak Sehat")
                         .otherwise("Berbahaya"))
            .withColumn("catatan", F.when(F.col("hari_data") < MIN_HARI, "data tipis").otherwise("")))

hasil = (kota.select("city", "aqi_kota", "kategori", "rata_pm25", "persen_tidak_layak",
                     "stasiun", "hari_data", "tahun_ada", "catatan")
             .orderBy(F.col("aqi_kota").desc(), F.col("rata_pm25").desc()).cache())

print("=== INDEKS AQI PER KOTA (PM2.5, seluruh periode), terburuk di atas ===")
print("Jumlah kota:", hasil.count(), "| jumlah hari-stasiun:", harian.count())
hasil.show(200, truncate=False)

hasil.coalesce(1).write.mode("overwrite").option("header", True).csv(OUT)
print("Tersimpan ->", OUT)
spark.stop()
