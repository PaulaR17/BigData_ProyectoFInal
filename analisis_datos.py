from pyspark.sql import SparkSession 
from pyspark.sql.functions import avg, count, col, desc, asc, broadcast, sum, split, explode, trim, expr
from pyspark.ml.recommendation import ALS


spark = SparkSession.builder \
    .appName("Data Analysis") \
    .config("spark.driver.memory", "6g") \
    .config("spark.sql.shuffle.partitions", "32") \
    .config("spark.default.parallelism", "32") \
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


# --- ALS: unir ratings + EP ---
EP_USER_ID = 666666

ratings_total = csvRating.select("user_id", "anime_id", "rating")
ratings_ep = csvValoracionesNuevo.select("user_id", "anime_id", "rating")

ratings_final = ratings_total.unionByName(ratings_ep)

# cast por seguridad (ALS lo agradece)
ratings_final = ratings_final.select(
    col("user_id").cast("int").alias("user_id"),
    col("anime_id").cast("int").alias("anime_id"),
    col("rating").cast("float").alias("rating")
).where(col("rating").isNotNull()) \
 .where(col("rating") >= 0)

# --- ALS: entrenar modelo ---
als = ALS(
    userCol="user_id",
    itemCol="anime_id",
    ratingCol="rating",
    coldStartStrategy="drop",
    nonnegative=True,
    implicitPrefs=False,
    rank=10,
    maxIter=5,
    regParam=0.1
)
ratings_train = ratings_final.sample(withReplacement=False, fraction=0.10, seed=42)
model = als.fit(ratings_train)

# --- ALS: recomendaciones para EP ---
usuarios_objetivo = spark.createDataFrame([(EP_USER_ID,)], ["user_id"])
recs_ep = model.recommendForUserSubset(usuarios_objetivo, 100)
# --- ALS: aplanar recomendaciones y unir con info de anime ---
recs_ep_flat = recs_ep.select(
    col("user_id"),
    explode(col("recommendations")).alias("rec")
).select(
    col("user_id"),
    col("rec.anime_id").alias("anime_id"),
    col("rec.rating").alias("pred_rating")
)

anime_info = csvAnime.select(
    col("ID").cast("int").alias("anime_id"),
    col("Name"),
    col("English name").alias("English_name"),
    col("Type")
)

recs_con_info = recs_ep_flat.join(broadcast(anime_info), on="anime_id", how="left")


# --- TOP 5 TV ---
print("\nRECOMENDACIONES TOP 5 (TV) para EP (666666):")
recs_con_info.where(col("Type") == "TV") \
    .select("anime_id", "Name", "English_name", "pred_rating") \
    .orderBy(desc("pred_rating")) \
    .show(5, truncate=False)

# --- TOP 5 Movies ---
print("\nRECOMENDACIONES TOP 5 (Movie) para EP (666666):")
recs_con_info.where(col("Type") == "Movie") \
    .select("anime_id", "Name", "English_name", "pred_rating") \
    .orderBy(desc("pred_rating")) \
    .show(5, truncate=False)

#mejor y peor valorados (media + nº valoraciones + join con anime)
MIN_RATINGS = 500

ratings_clean = csvRating.select("user_id", "anime_id", "rating") \
    .where(col("rating").isNotNull()) \
    .where(col("rating") >= 0)

stats_por_anime = ratings_clean.groupBy("anime_id").agg(
    avg("rating").alias("avg_rating"),
    count("*").alias("num_ratings")
).where(col("num_ratings") >= MIN_RATINGS)

anime_cols = csvAnime.select(
    col("ID").alias("anime_id"),
    col("Name"),
    col("English name").alias("English_name"),
    col("Type"),
    col("Genres"),
    col("Studios")
)


ratings_con_info = stats_por_anime.join(broadcast(anime_cols), on="anime_id", how="left")

print(f"\nTOP 10 mejor valorados (min {MIN_RATINGS} valoraciones):")
ratings_con_info.select("anime_id", "Name", "English_name", "Type", "avg_rating", "num_ratings") \
    .orderBy(desc("avg_rating"), desc("num_ratings")) \
    .show(10, truncate=False)

print(f"\nTOP 10 peor valorados (min {MIN_RATINGS} valoraciones):")
ratings_con_info.select("anime_id", "Name", "English_name", "Type", "avg_rating", "num_ratings") \
    .orderBy(asc("avg_rating"), desc("num_ratings")) \
    .show(10, truncate=False)

# análisis por género
MIN_ANIMES_GENRE = 50

ratings_genre = ratings_con_info \
    .where(col("Genres").isNotNull()) \
    .withColumn("Genre", explode(split(col("Genres"), ",\\s*"))) \
    .withColumn("Genre", trim(col("Genre"))) \
    .groupBy("Genre") \
    .agg(
        (sum(col("avg_rating") * col("num_ratings")) / sum(col("num_ratings"))).alias("avg_rating"),
        count("*").alias("num_animes"),
        sum(col("num_ratings")).alias("total_ratings")
    ) \
    .where(col("num_animes") >= MIN_ANIMES_GENRE)

print("\nTop géneros mejor valorados:")
ratings_genre.orderBy(desc("avg_rating"), desc("total_ratings")).show(10, truncate=False)

print("\nTop géneros peor valorados:")
ratings_genre.orderBy(asc("avg_rating"), desc("total_ratings")).show(10, truncate=False)


# estudio con mejor media y peor media
MIN_ANIMES_STUDIO = 30

ratings_studio = ratings_con_info \
    .where(col("Studios").isNotNull()) \
    .withColumn("Studio", explode(split(col("Studios"), ",\\s*"))) \
    .withColumn("Studio", trim(col("Studio"))) \
    .groupBy("Studio") \
    .agg(
        (sum(col("avg_rating") * col("num_ratings")) / sum(col("num_ratings"))).alias("avg_rating"),
        count("*").alias("num_animes"),
        sum(col("num_ratings")).alias("total_ratings")
    ) \
    .where(col("num_animes") >= MIN_ANIMES_STUDIO)

print("\nEstudios mejor valorados:")
ratings_studio.orderBy(desc("avg_rating"), desc("total_ratings")).show(10, truncate=False)

print("\nEstudios peor valorados:")
ratings_studio.orderBy(asc("avg_rating"), desc("total_ratings")).show(10, truncate=False)


spark.stop()

