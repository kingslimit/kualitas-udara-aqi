"""
04_skala.py
Eksperimen skala data: ukur waktu pengolahan (agregasi) dan waktu pelatihan Linear SVC pada
  (a) subset nyata: 1 kota, 5 kota, semua stasiun
  (b) replikasi data semua stasiun: 1x, 10x, 50x, 100x (ubah lewat KS="1,10,50,100")
Tiap skenario diulang REPS kali (default 3), dilaporkan rata-rata.
Catatan: baris hasil replikasi hanyalah salinan, jadi hasilnya menguji WAKTU PROSES, bukan kualitas model.

Jalankan:
    docker exec spark /opt/spark/bin/spark-submit /scripts/04_skala.py
Ulangan bisa diubah:  REPS=5 ...
"""
import math
import os
import time

from pyspark.ml import Pipeline
from pyspark.ml.classification import LinearSVC
from pyspark.ml.feature import Imputer, StandardScaler, VectorAssembler
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

BASE = os.environ.get("UDARA_BASE", "hdfs://namenode:9000/user/king/airquality")
CLEAN = f"{BASE}/clean_in"
REPS = int(os.environ.get("REPS", "3"))
# Faktor replikasi. Data aslinya hanya ~27 ribu baris, jadi faktor kecil (1/5/10x) tidak
# menunjukkan tren: waktu tetap Spark lebih besar dari kerja datanya. Mulai terlihat di >= 50x.
KS = [int(x) for x in os.environ.get("KS", "1,10,50,100").split(",")]

spark = (SparkSession.builder.appName("04-Skala")
         .config("spark.sql.shuffle.partitions", "8")
         .config("spark.ui.showConsoleProgress", "false")
         .getOrCreate())
spark.sparkContext.setLogLevel("WARN")
print("Spark", spark.version, "| master:", spark.sparkContext.master,
      "| paralelisme:", spark.sparkContext.defaultParallelism, "| ulangan:", REPS)

dasar = (spark.read.parquet(CLEAN)
         .withColumn("bulan_sin", F.sin(F.col("bulan") * (2 * math.pi / 12)))
         .withColumn("bulan_cos", F.cos(F.col("bulan") * (2 * math.pi / 12))))

GAS = ["no2", "o3", "so2", "co", "pm10"]   # fitur zat (gas + PM10)
FITUR = [f"{c}_imp" for c in GAS] + ["bulan_sin", "bulan_cos"]


def pipeline():
    return Pipeline(stages=[
        Imputer(inputCols=GAS, outputCols=[f"{c}_imp" for c in GAS], strategy="median"),
        VectorAssembler(inputCols=FITUR, outputCol="raw", handleInvalid="keep"),
        StandardScaler(inputCol="raw", outputCol="features", withMean=True, withStd=True),
        LinearSVC(featuresCol="features", labelCol="label", maxIter=100, regParam=0.1),
    ])


def ukur(nama, d):
    n = d.count()
    t_olah, t_latih = [], []
    for _ in range(REPS):
        t0 = time.time()
        d.groupBy("city").agg(F.count("*"), F.avg("pm25"), F.avg("aqi_pm25")).collect()
        t_olah.append(time.time() - t0)
        t0 = time.time()
        pipeline().fit(d)
        t_latih.append(time.time() - t0)
    rata = lambda x: sum(x) / len(x)
    hasil = (nama, n, rata(t_olah), rata(t_latih))
    print(f"  {nama:<22}{n:>10}{hasil[2]:>12.2f}{hasil[3]:>12.2f}")
    return hasil


# pemanasan (supaya JVM dan cache tidak mengotori ukuran pertama)
pipeline().fit(dasar.limit(2000))

kota_urut = [r["city"] for r in dasar.groupBy("city").count().orderBy(F.desc("count")).collect()]
print("Kota dengan data terbanyak:", kota_urut[:5])

print(f"\n{'skenario':<24}{'baris':>10}{'olah (dtk)':>12}{'latih (dtk)':>12}")
print("A. Subset nyata")
semua = [
    ukur(f"1 kota ({kota_urut[0]})", dasar.filter(F.col("city") == kota_urut[0])),
    ukur("5 kota teratas", dasar.filter(F.col("city").isin(kota_urut[:5]))),
    ukur("semua stasiun", dasar),
]
print("B. Replikasi data (semua stasiun)")
for k in KS:
    d = dasar.crossJoin(spark.range(k).withColumnRenamed("id", "salinan")).drop("salinan")
    semua.append(ukur(f"replikasi {k}x", d))
spark.stop()
