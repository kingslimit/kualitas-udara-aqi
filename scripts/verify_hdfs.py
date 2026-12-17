from pyspark.sql import SparkSession
from pyspark.sql import functions as F

RAW = "hdfs://namenode:9000/user/king/airquality/raw_in"
spark = SparkSession.builder.appName("Verifikasi-HDFS").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

print("=== SUMBER:", RAW)
meas = spark.read.option("header", True).option("inferSchema", True).csv(RAW + "/openaq_measurements.csv")
loc = spark.read.option("header", True).csv(RAW + "/openaq_locations.csv")

print("=== SKEMA ===")
meas.printSchema()
print("=== 5 BARIS PERTAMA ===")
meas.show(5, truncate=False)
print("Jumlah baris measurements:", meas.count())
print("Jumlah baris locations   :", loc.count())

meas.select(F.countDistinct("location_id").alias("jumlah_stasiun"),
            F.min("date_local").alias("tanggal_awal"),
            F.max("date_local").alias("tanggal_akhir")).show()
print("Baris per tahun:")
meas.groupBy(F.substring("date_local", 1, 4).alias("tahun")).count().orderBy("tahun").show()
print("Baris per polutan dan satuan:")
meas.groupBy("parameter", "units").count().orderBy("parameter", "units").show()
spark.stop()