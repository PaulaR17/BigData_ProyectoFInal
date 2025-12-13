import time
import requests
from pyspark.sql import SparkSession 
from pyspark.sql.functions import avg, count, col, desc, asc, broadcast, sum, split, explode, trim, expr
from pyspark.ml.recommendation import ALS
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


spark = SparkSession.builder \
    .appName("Data Analysis") \
    .config("spark.driver.memory", "6g") \
    .config("spark.sql.shuffle.partitions", "32") \
    .config("spark.default.parallelism", "32") \
    .getOrCreate()

console = Console()

def jikan_full(anime_id):
    url = f"https://api.jikan.moe/v4/anime/{anime_id}/full"
    for _ in range(3):
        r = requests.get(url, timeout=30)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429:
            time.sleep(2)
            continue
        time.sleep(1)
    return None

def show_anime_details(anime_id, name=None, english_name=None, tipo=None, pred=None):
    data = jikan_full(anime_id)
    if not data or "data" not in data or not data["data"]:
        console.print(Panel(f"[red]No se pudo recuperar info de Jikan para ID {anime_id}[/red]"))
        return

    d = data["data"]

    title = d.get("title") or name or "Unknown"
    title_en = d.get("title_english") or english_name or "Unknown"
    synopsis = d.get("synopsis") or "Sin sinopsis."
    score = d.get("score")
    episodes = d.get("episodes")
    status = d.get("status")
    year = None
    if d.get("aired") and d["aired"].get("from"):
        year = str(d["aired"]["from"])[:4]

    img = None
    if d.get("images") and d["images"].get("jpg"):
        img = d["images"]["jpg"].get("large_image_url") or d["images"]["jpg"].get("image_url")

    trailer = None
    if d.get("trailer"):
        trailer = d["trailer"].get("url") or d["trailer"].get("embed_url")

    genres = []
    if d.get("genres"):
        genres = [g.get("name") for g in d["genres"] if g.get("name")]

    studios = []
    if d.get("studios"):
        studios = [s.get("name") for s in d["studios"] if s.get("name")]

    header = f"{anime_id} | {title}"
    if tipo:
        header += f"  ({tipo})"

    info = Table(show_header=False, box=None, pad_edge=False)
    info.add_column("k", style="bold")
    info.add_column("v")

    info.add_row("English:", str(title_en))
    if year:
        info.add_row("Year:", year)
    if episodes is not None:
        info.add_row("Episodes:", str(episodes))
    if status:
        info.add_row("Status:", str(status))
    if score is not None:
        info.add_row("Jikan score:", str(score))
    if pred is not None:
        info.add_row("Pred rating:", f"{pred:.4f}")

    if genres:
        info.add_row("Genres:", ", ".join(genres))
    if studios:
        info.add_row("Studios:", ", ".join(studios))

    if img:
        info.add_row("Image:", img)
    if trailer:
        info.add_row("Trailer:", trailer)

    console.print(Panel(info, title=header, expand=False))
    console.print(Panel(Text(synopsis), title="Synopsis", expand=False))

    time.sleep(1)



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
vistos_ep = ratings_ep.select("anime_id").distinct()

recs_con_info = recs_con_info.join(
    vistos_ep,
    on="anime_id",
    how="left_anti"
)

top_tv = recs_con_info.where(col("Type") == "TV") \
    .select("anime_id", "Name", "English_name", "pred_rating") \
    .orderBy(desc("pred_rating")) \
    .limit(5)

top_movie = recs_con_info.where(col("Type") == "Movie") \
    .select("anime_id", "Name", "English_name", "pred_rating") \
    .orderBy(desc("pred_rating")) \
    .limit(5)

print("\nRECOMENDACIONES TOP 5 (TV) para EP (666666):")
top_tv.show(truncate=False)

print("\nRECOMENDACIONES TOP 5 (Movie) para EP (666666):")
top_movie.show(truncate=False)


top_tv_list = top_tv.collect()
top_movie_list = top_movie.collect()

console.print(Panel("[bold]DETALLES DE LAS SERIES - TOP 5 TV[/bold]", expand=False))
for r in top_tv_list:
    show_anime_details(
        anime_id=int(r["anime_id"]),
        name=r["Name"],
        english_name=r["English_name"],
        tipo="TV",
        pred=float(r["pred_rating"])
    )

console.print(Panel("[bold]DETALLES DE LAS PELIS- TOP 5 MOVIE[/bold]", expand=False))
for r in top_movie_list:
    show_anime_details(
        anime_id=int(r["anime_id"]),
        name=r["Name"],
        english_name=r["English_name"],
        tipo="Movie",
        pred=float(r["pred_rating"])
    )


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

