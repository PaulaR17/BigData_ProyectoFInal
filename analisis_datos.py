from pyspark.sql import SparkSession 
from pyspark.sql.functions import col, avg, count, desc, sum

spark = SparkSession.builder \
    .appName("Data Analysis") \
    .getOrCreate()

csvAnime = spark.read.csv("anime.csv", header=True, inferSchema=True, encoding="UTF-8", quote="\"", escape="\"")
csvRating= spark.read.csv("rating_complete.csv", header=True, inferSchema=True, encoding="UTF-8", quote="\"", escape="\"")
csvValoraciones= spark.read.csv("valoraciones_EP.csv", header=False, inferSchema=True, encoding="UTF-8", quote="\"", escape="\"")
csvValoracionesNuevo = csvValoraciones.toDF("user_id", "anime_id", "rating")
    
#PRUEBAS PARA VER SI SPARK HA LEIDO BIEN LOS CSV
"""csvAnime.show(5)
csvRating.show(5)
csvValoracionesNuevo.show(5)
csvAnime.printSchema()
csvRating.printSchema()
csvValoracionesNuevo.printSchema()"""

columnasImportantesAnime = ["ID","Name","Type","Episodes","Score","Genres","Studios","Members"]

#primero saco info básica de los csv 
#anime
anime_numFilas = csvAnime.count()
anime_numColumnas = len(csvAnime.columns)
print(f"El CSV de anime tiene {anime_numFilas} filas y {anime_numColumnas} columnas.")
print("Cuantas tipos de cada hay:")
csvAnime.groupBy("Type").count().show()
print("Nulos:")
csvAnime.select([sum(col(c).isNull().cast("int")).alias(c) for c in columnasImportantesAnime]).show()

#ratings
rating_numFilas = csvRating.count()
rating_numColumnas = len(csvRating.columns)
print(f"El CSV de rating tiene {rating_numFilas} filas y {rating_numColumnas} columnas.")
print("Nulos:")
csvRating.select([sum(col(c).isNull().cast("int")).alias(c) for c in csvRating.columns]).show()

#valoraciones
valoraciones_numFilas = csvValoracionesNuevo.count()
valoraciones_numColumnas = len(csvValoracionesNuevo.columns)
print(f"El CSV de valoraciones tiene {valoraciones_numFilas} filas y {valoraciones_numColumnas} columnas.")
print("Nulos:")
csvValoracionesNuevo.select([sum(col(c).isNull().cast("int")).alias(c) for c in csvValoracionesNuevo.columns]).show()