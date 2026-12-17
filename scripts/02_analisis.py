"""
02_analisis.py
Tiga analisis Spark SQL (+ korelasi dengan DataFrame API) dari data bersih di HDFS.
Ringkasan per kota disimpan ke HDFS (hasil_kota) untuk kartu AQI per kota nanti.

Jalankan:
    docker exec spark /opt/spark/bin/spark-submit /scripts/02_analisis.py
"""
import os

from pyspark.sql import SparkSession

BASE = os.environ.get("UDARA_BASE", "hdfs://namenode:9000/user/king/airquality")
CLEAN = f"{BASE}/clean_in"
HASIL = f"{BASE}/hasil_kota"

spark = (SparkSession.builder.appName("02-Analisis")
         .config("spark.sql.shuffle.partitions", "8")
         .config("spark.ui.showConsoleProgress", "false")
         .getOrCreate())
spark.sparkContext.setLogLevel("WARN")

df = spark.read.parquet(CLEAN)
df.createOrReplaceTempView("udara")
print("Baris data bersih:", df.count())

# ------------------------------------------------------------------ Analisis 1
print("\n=== ANALISIS 1: Peringkat kota (rata-rata PM2.5 dan AQI), minimal 200 hari data ===")
spark.sql("""
    SELECT city                         AS kota,
           COUNT(DISTINCT location_id)  AS stasiun,
           COUNT(*)                     AS hari_data,
           ROUND(AVG(pm25), 1)          AS rata_pm25,
           ROUND(MAX(pm25), 1)          AS maks_pm25,
           ROUND(AVG(aqi_pm25), 0)      AS rata_aqi
    FROM udara
    GROUP BY city
    HAVING COUNT(*) >= 200
    ORDER BY rata_pm25 DESC
""").show(15, truncate=False)

# ------------------------------------------------------------------ Analisis 2
print("=== ANALISIS 2a: Pola musiman (rata-rata per bulan, semua tahun) ===")
spark.sql("""
    SELECT bulan,
           COUNT(*)                                   AS hari_data,
           ROUND(AVG(pm25), 1)                        AS rata_pm25,
           ROUND(100 * AVG(label), 1)                 AS persen_tidak_layak
    FROM udara
    GROUP BY bulan
    ORDER BY bulan
""").show(12, truncate=False)

print("=== ANALISIS 2b: Tren per tahun ===")
spark.sql("""
    SELECT tahun,
           COUNT(*)                                   AS hari_data,
           ROUND(AVG(pm25), 1)                        AS rata_pm25,
           ROUND(100 * AVG(label), 1)                 AS persen_tidak_layak
    FROM udara
    GROUP BY tahun
    ORDER BY tahun
""").show(truncate=False)

# ------------------------------------------------------------------ Analisis 3
print("=== ANALISIS 3a: Sebaran kategori AQI ===")
spark.sql("""
    SELECT kategori,
           COUNT(*)                                          AS hari,
           ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (), 1)  AS persen
    FROM udara
    GROUP BY kategori
    ORDER BY hari DESC
""").show(truncate=False)

print("=== ANALISIS 3b: 10 kota dengan persen hari 'tidak layak' tertinggi (minimal 200 hari) ===")
spark.sql("""
    SELECT city                                   AS kota,
           COUNT(*)                               AS hari_data,
           SUM(CAST(label AS INT))                AS hari_tidak_layak,
           ROUND(100 * AVG(label), 1)             AS persen_tidak_layak
    FROM udara
    GROUP BY city
    HAVING COUNT(*) >= 200
    ORDER BY persen_tidak_layak DESC
""").show(10, truncate=False)

# ------------------------------------------------------------------ Korelasi (DataFrame API)
print("=== KORELASI dengan PM2.5 (baris yang kedua nilainya terisi) ===")
for kolom in ["pm10", "no2", "o3", "so2", "co"]:
    sub = df.select("pm25", kolom).dropna()
    print(f"pm25 vs {kolom:<4}: r = {sub.stat.corr('pm25', kolom):.3f}   (n = {sub.count()})")

# ------------------------------------------------------------------ Ringkasan per kota (untuk kartu AQI)
ringkas = spark.sql("""
    SELECT city                                         AS kota,
           COUNT(DISTINCT location_id)                  AS stasiun,
           FIRST(owner)                                 AS pemilik_data,
           COUNT(*)                                     AS hari_data,
           ROUND(AVG(pm25), 1)                          AS rata_pm25,
           ROUND(AVG(pm10), 1)                          AS rata_pm10,
           ROUND(AVG(no2), 1)                           AS rata_no2,
           ROUND(AVG(o3), 1)                            AS rata_o3,
           ROUND(AVG(aqi_pm25), 0)                      AS rata_aqi,
           ROUND(100 * AVG(label), 1)                   AS persen_tidak_layak,
           MIN(tanggal)                                 AS tanggal_awal,
           MAX(tanggal)                                 AS tanggal_akhir
    FROM udara
    GROUP BY city
""")
ringkas.coalesce(1).write.mode("overwrite").option("header", True).csv(HASIL)
print("Ringkasan per kota tersimpan ->", HASIL)
spark.stop()
