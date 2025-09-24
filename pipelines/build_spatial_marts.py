import pandas as pd, numpy as np, os
from sqlalchemy import create_engine

engine = create_engine("sqlite:///data/citibike.db")

with engine.connect() as con:
    trips = pd.read_sql(
        """
        SELECT ride_id, started_at, start_station_id, start_station_name,
               end_station_id, end_station_name,
               start_lat, start_lng, end_lat, end_lng,
               hour, dow, month, is_weekend, is_holiday_us
        FROM trips
        """,
        con, parse_dates=["started_at"]
    )

if trips.empty:
    raise SystemExit("Sem dados. Rode pipelines/load_to_sqlite.py primeiro.")

# ---- centróide + nome "mais comum" por estação (a partir das partidas) ----
starts = trips.dropna(subset=["start_station_id","start_lat","start_lng"])
centroids = starts.groupby("start_station_id")[["start_lat","start_lng"]].mean().reset_index()
centroids.columns = ["station_id","lat","lng"]

# nome mais frequente (proxy de endereço/label da estação)
def most_common_name(s: pd.Series):
    s = s.dropna()
    return s.value_counts().idxmax() if len(s) else None

names = starts.groupby("start_station_id")["start_station_name"].agg(most_common_name).reset_index()
names.columns = ["station_id","name"]

# junta lat/lng + nome
stations_df = centroids.merge(names, on="station_id", how="left")

# ---- Fato: demanda por estação-hora ----
trips["ts_hour"] = trips["started_at"].dt.floor("H")
fact = trips.groupby(
    ["start_station_id","ts_hour","hour","dow","month","is_weekend","is_holiday_us"]
).size().reset_index(name="trip_count")
fact.rename(columns={"start_station_id":"station_id"}, inplace=True)

# ---- Popularidade média da estação (histórico) ----
pop = fact.groupby("station_id")["trip_count"].mean().rename("station_mean").reset_index()

# ---- Persistência ----
with engine.begin() as con:
    con.exec_driver_sql("""
    CREATE TABLE IF NOT EXISTS stations (
        station_id TEXT PRIMARY KEY,
        lat REAL,
        lng REAL,
        name TEXT
    );
    """)
    con.exec_driver_sql("""
    CREATE TABLE IF NOT EXISTS station_hour_demand (
        station_id TEXT,
        ts_hour TIMESTAMP,
        hour INTEGER,
        dow INTEGER,
        month INTEGER,
        is_weekend INTEGER,
        is_holiday_us INTEGER,
        trip_count INTEGER,
        PRIMARY KEY (station_id, ts_hour)
    );
    """)
    con.exec_driver_sql("""
    CREATE TABLE IF NOT EXISTS station_stats (
        station_id TEXT PRIMARY KEY,
        station_mean REAL
    );
    """)

stations_df.to_sql("stations", engine, if_exists="replace", index=False)
fact.to_sql("station_hour_demand", engine, if_exists="replace", index=False)
pop.to_sql("station_stats", engine, if_exists="replace", index=False)
print("Tabelas atualizadas: stations (com name), station_hour_demand, station_stats.")
