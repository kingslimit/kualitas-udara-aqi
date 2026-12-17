"""
01_bersih_label.py
Baca CSV mentah dari HDFS -> bersihkan -> ubah ke wide -> hitung AQI PM2.5 -> buat label
(versi 6 parameter: pm25, pm10, no2, o3, so2, co; PM10 dipakai sebagai FITUR, label tetap dari PM2.5)
-> simpan Parquet ke HDFS (clean_in).

Jalankan di container Spark:
    docker exec spark /opt/spark/bin/spark-submit /scripts/01_bersih_label.py

Lokasi data bisa diganti lewat variabel lingkungan UDARA_BASE
(default: hdfs://namenode:9000/user/king/airquality).
"""
import os

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (DoubleType, IntegerType, LongType, StringType,
                               StructField, StructType)

BASE = os.environ.get("UDARA_BASE", "hdfs://namenode:9000/user/king/airquality")
RAW = f"{BASE}/raw_in"
CLEAN = f"{BASE}/clean_in"

MIN_COVERAGE = 50.0   # persen minimal kelengkapan data harian (dibatasi 100)
MIN_FITUR = 2         # minimal jumlah GAS (dari no2, o3, so2, co) yang terisi. PM10 tidak dihitung
                      # di syarat ini supaya aturan sama dengan versi 5 parameter.

spark = (SparkSession.builder.appName("01-Bersih-AQI-Label")
         .config("spark.sql.shuffle.partitions", "8")      # data kecil: 8 partisi cukup
         .config("spark.ui.showConsoleProgress", "false")
         .getOrCreate())
spark.sparkContext.setLogLevel("WARN")

# ---------------------------------------------------------------- 1. baca data
skema = StructType([
    StructField("location_id", LongType()),
    StructField("sensor_id", LongType()),
    StructField("parameter", StringType()),
    StructField("units", StringType()),
    StructField("date_local", StringType()),
    StructField("datetime_utc", StringType()),
    StructField("datetime_local", StringType()),
    StructField("value", DoubleType()),
    StructField("percent_coverage", DoubleType()),
    StructField("observed_count", IntegerType()),
    StructField("expected_count", IntegerType()),
])
meas = spark.read.option("header", True).schema(skema).csv(f"{RAW}/openaq_measurements.csv")
loc = (spark.read.option("header", True).option("inferSchema", True)
       .csv(f"{RAW}/openaq_locations.csv")
       .select("location_id", "name", "city", "provider", "owner", "lat", "lon"))

print("=== 1. DATA MENTAH ===")
meas.printSchema()
n_raw = meas.count()
print("Baris mentah:", n_raw)
print("Nilai kosong per kolom:")
meas.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in meas.columns]).show(truncate=False)
n_dup = n_raw - meas.dropDuplicates(["location_id", "sensor_id", "date_local"]).count()
print("Baris duplikat (lokasi, sensor, tanggal):", n_dup)

# ---------------------------------------------------------------- 2. pembersihan
# a. seragamkan satuan ke ug/m3 (25 C, 1 atm): ug/m3 = ppb * MW / 24.45
faktor = (F.when((F.col("units") == "ppb") & (F.col("parameter") == "no2"), 46.01 / 24.45)
           .when((F.col("units") == "ppb") & (F.col("parameter") == "so2"), 64.07 / 24.45)
           .when((F.col("units") == "ppb") & (F.col("parameter") == "co"), 28.01 / 24.45)
           .otherwise(1.0))
df = (meas.dropDuplicates(["location_id", "sensor_id", "date_local"])
          .dropna(subset=["value"])
          .withColumn("nilai", F.col("value") * faktor))

# b. buang nilai negatif dan di luar batas wajar
batas = (F.when(F.col("parameter") == "pm25", 1000.0)
          .when(F.col("parameter") == "pm10", 2000.0)
          .when(F.col("parameter") == "no2", 1000.0)
          .when(F.col("parameter") == "o3", 1000.0)
          .when(F.col("parameter") == "so2", 2000.0)
          .when(F.col("parameter") == "co", 60000.0))
n_a = df.count()
df = df.filter((F.col("nilai") >= 0) & (F.col("nilai") <= batas))
n_b = df.count()
print(f"Dibuang (negatif / di luar batas wajar): {n_a - n_b}")

# c. kelengkapan data harian (percent_coverage > 100 terjadi pada data sub-jam, dibatasi 100)
df = df.withColumn("cov", F.least(F.col("percent_coverage"), F.lit(100.0)))
df = df.filter(F.col("cov") >= MIN_COVERAGE)
n_c = df.count()
print(f"Dibuang (coverage < {MIN_COVERAGE:.0f}%): {n_b - n_c}")
print(f"Baris long bersih: {n_c}  (dari {n_raw} mentah)")

# ---------------------------------------------------------------- 3. long -> wide
PARAM = ["co", "no2", "o3", "pm10", "pm25", "so2"]
wide = (df.groupBy("location_id", "date_local")
          .pivot("parameter", PARAM)
          .agg(F.avg("nilai")))
print("Baris stasiun-hari (wide):", wide.count())

FITUR = ["no2", "o3", "so2", "co"]
n_fitur = sum(F.col(c).isNotNull().cast("int") for c in FITUR)
wide = (wide.withColumn("n_fitur", n_fitur)
            .filter(F.col("pm25").isNotNull() & (F.col("n_fitur") >= MIN_FITUR)))

# ---------------------------------------------------------------- 4. fitur waktu + kota
tgl = F.to_date("date_local")
wide = (wide.withColumn("tanggal", tgl)
            .withColumn("tahun", F.year(tgl))
            .withColumn("bulan", F.month(tgl))
            .withColumn("hari", F.dayofweek(tgl))
            .join(loc, "location_id", "left"))

# ---------------------------------------------------------------- 5. AQI PM2.5 (batas EPA 2024)
# PM2.5 dipotong ke 1 desimal, lalu interpolasi linear per segmen.
c = F.floor(F.round(F.col("pm25") * 10, 6)) / 10
BP = [(0.0, 9.0, 0, 50), (9.1, 35.4, 51, 100), (35.5, 55.4, 101, 150),
      (55.5, 125.4, 151, 200), (125.5, 225.4, 201, 300), (225.5, 325.4, 301, 500)]
aqi = None
for clo, chi, ilo, ihi in BP:
    rumus = F.round((ihi - ilo) / (chi - clo) * (c - clo) + ilo)
    aqi = F.when(c <= chi, rumus) if aqi is None else aqi.when(c <= chi, rumus)
aqi = aqi.otherwise(500.0)

wide = wide.withColumn("aqi_pm25", aqi.cast("int"))
wide = wide.withColumn(
    "kategori",
    F.when(F.col("aqi_pm25") <= 50, "Baik")
     .when(F.col("aqi_pm25") <= 100, "Sedang")
     .when(F.col("aqi_pm25") <= 150, "Tidak Sehat u/ Sensitif")
     .when(F.col("aqi_pm25") <= 200, "Tidak Sehat")
     .when(F.col("aqi_pm25") <= 300, "Sangat Tidak Sehat")
     .otherwise("Berbahaya"))
# label biner: 0 = layak (AQI <= 100), 1 = tidak layak (AQI >= 101)
wide = wide.withColumn("label", F.when(F.col("aqi_pm25") <= 100, 0.0).otherwise(1.0))

hasil = wide.select("location_id", "name", "city", "provider", "owner", "lat", "lon",
                    "tanggal", "tahun", "bulan", "hari",
                    "pm25", "pm10", "no2", "o3", "so2", "co", "n_fitur",
                    "aqi_pm25", "kategori", "label").cache()

print("=== 2. HASIL AKHIR ===")
n_final = hasil.count()
print("Baris model (stasiun-hari):", n_final)
print("Jumlah stasiun:", hasil.select("location_id").distinct().count(),
      "| jumlah kota:", hasil.select("city").distinct().count())
hasil.printSchema()
hasil.show(5, truncate=False)
print("Sebaran label (0 layak, 1 tidak layak):")
hasil.groupBy("label").count().orderBy("label").show()
print("Sebaran kategori AQI:")
hasil.groupBy("kategori").count().orderBy(F.desc("count")).show(truncate=False)
print("Baris per tahun:")
hasil.groupBy("tahun").count().orderBy("tahun").show()

hasil.write.mode("overwrite").parquet(CLEAN)
print("Tersimpan ->", CLEAN)
spark.stop()
