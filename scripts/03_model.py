"""
03_model.py
Linear SVC (Spark MLlib): tebak label layak (0) / tidak layak (1) dari NO2, O3, SO2, CO, PM10 dan musim
(bulan disandikan siklik dengan sin/cos). Hari dalam minggu dibuang: tidak membawa sinyal.
PM2.5 TIDAK dipakai sebagai fitur (label dibuat dari PM2.5 -> kebocoran label).

Pembagian berdasarkan waktu: latih = 2019-2022, uji = 2025.

Jalankan:
    docker exec spark /opt/spark/bin/spark-submit /scripts/03_model.py
"""
import math
import os
import time

from pyspark.ml import Pipeline
from pyspark.ml.classification import LinearSVC
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.feature import Imputer, StandardScaler, VectorAssembler
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

BASE = os.environ.get("UDARA_BASE", "hdfs://namenode:9000/user/king/airquality")
CLEAN = f"{BASE}/clean_in"

spark = (SparkSession.builder.appName("03-LinearSVC")
         .config("spark.sql.shuffle.partitions", "8")
         .config("spark.ui.showConsoleProgress", "false")
         .getOrCreate())
spark.sparkContext.setLogLevel("WARN")

df = spark.read.parquet(CLEAN)
# Bulan bersifat siklik (Des dan Jan sama-sama musim dingin): pakai sin/cos, bukan angka 1-12.
df = (df.withColumn("bulan_sin", F.sin(F.col("bulan") * (2 * math.pi / 12)))
        .withColumn("bulan_cos", F.cos(F.col("bulan") * (2 * math.pi / 12))))
latih = df.filter(F.col("tahun") <= 2022).cache()
uji = df.filter(F.col("tahun") == 2025).cache()
n_latih, n_uji = latih.count(), uji.count()
print(f"Data latih (2019-2022): {n_latih} | data uji (2025): {n_uji}")
print("Sebaran label latih:")
latih.groupBy("label").count().orderBy("label").show()
print("Sebaran label uji:")
uji.groupBy("label").count().orderBy("label").show()

GAS = ["no2", "o3", "so2", "co"]
ZAT = GAS + ["pm10"]          # semua fitur zat (gas + PM10)


def bangun(zat, fitur_waktu, reg):
    imp = Imputer(inputCols=zat, outputCols=[f"{c}_imp" for c in zat], strategy="median")
    kolom = [f"{c}_imp" for c in zat] + fitur_waktu
    vec = VectorAssembler(inputCols=kolom, outputCol="raw", handleInvalid="keep")
    sc = StandardScaler(inputCol="raw", outputCol="features", withMean=True, withStd=True)
    svc = LinearSVC(featuresCol="features", labelCol="label", maxIter=100, regParam=reg)
    return Pipeline(stages=[imp, vec, sc, svc]), kolom


def metrik(pred):
    out = {}
    for nama, kunci in [("accuracy", "accuracy"), ("weighted_f1", "f1")]:
        out[nama] = MulticlassClassificationEvaluator(
            labelCol="label", predictionCol="prediction", metricName=kunci).evaluate(pred)
    for nama, kunci in [("precision_1", "precisionByLabel"), ("recall_1", "recallByLabel"),
                        ("f1_1", "fMeasureByLabel")]:
        out[nama] = MulticlassClassificationEvaluator(
            labelCol="label", predictionCol="prediction", metricName=kunci,
            metricLabel=1.0).evaluate(pred)
    out["auc"] = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction",
        metricName="areaUnderROC").evaluate(pred)
    return out


# ---------------------------------------------------------------- baseline
mayoritas = latih.groupBy("label").count().orderBy(F.desc("count")).first()["label"]
acc_base = uji.filter(F.col("label") == mayoritas).count() / n_uji
print(f"BASELINE (selalu tebak kelas {int(mayoritas)}): accuracy uji = {acc_base:.4f}")

# ---------------------------------------------------------------- percobaan
SIKLIK = ["bulan_sin", "bulan_cos"]
percobaan = [
    ("gas saja (tanpa PM10)",       GAS, [],               0.1),
    ("PM10 saja",                   ["pm10"], [],          0.1),
    ("gas + PM10",                  ZAT, [],               0.1),
    ("gas + bulan mentah 1-12",     GAS, ["bulan"],        0.1),
    ("gas + musim (tanpa PM10)",    GAS, SIKLIK,           0.1),   # = model utama versi 5 parameter
    ("gas + PM10 + musim siklik",   ZAT, SIKLIK,           0.01),
    ("gas + PM10 + musim siklik",   ZAT, SIKLIK,           0.1),
    ("gas + PM10 + musim siklik",   ZAT, SIKLIK,           1.0),
]
UTAMA = ("gas + PM10 + musim siklik", 0.1)   # model utama ditetapkan di awal, bukan dipilih dari data uji
hasil = []
model_utama, kolom_utama = None, None
for nama, zat, waktu, reg in percobaan:
    pipe, kolom = bangun(zat, waktu, reg)
    t0 = time.time()
    m = pipe.fit(latih)
    detik = time.time() - t0
    pred = m.transform(uji)
    r = metrik(pred)
    r.update(skenario=nama, regParam=reg, detik_latih=round(detik, 1))
    hasil.append(r)
    if (nama, reg) == UTAMA:
        model_utama, kolom_utama, pred_utama = m, kolom, pred

print("\n=== HASIL (data uji 2025) ===")
print(f"{'skenario':<30}{'reg':>6}{'acc':>8}{'prec_1':>8}{'rec_1':>8}{'f1_1':>8}{'auc':>8}{'detik':>8}")
for r in hasil:
    print(f"{r['skenario']:<30}{r['regParam']:>6}{r['accuracy']:>8.3f}{r['precision_1']:>8.3f}"
          f"{r['recall_1']:>8.3f}{r['f1_1']:>8.3f}{r['auc']:>8.3f}{r['detik_latih']:>8.1f}")
print(f"Baseline accuracy (tebak mayoritas): {acc_base:.3f}")

# ---------------------------------------------------------------- model utama: confusion matrix + koefisien
print("\n=== MODEL UTAMA (gas + PM10 + musim siklik, regParam = 0.1) ===")
print("Confusion matrix (baris = label sebenarnya, kolom = prediksi):")
(pred_utama.groupBy("label").pivot("prediction", [0.0, 1.0]).count()
           .na.fill(0).orderBy("label").show())
svc = model_utama.stages[-1]
print("Koefisien (fitur sudah distandarkan, tanda + = mendorong ke 'tidak layak'):")
for nama, w in sorted(zip(kolom_utama, svc.coefficients.toArray()), key=lambda x: -abs(x[1])):
    print(f"  {nama:<8}{w:>9.4f}")
print(f"  intercept{svc.intercept:>9.4f}")
spark.stop()
