import os, argparse, pandas as pd, numpy as np
from sqlalchemy import create_engine
import holidays

parser = argparse.ArgumentParser()
parser.add_argument("--chunksize", type=int, default=200000)
args = parser.parse_args()

engine = create_engine("sqlite:///data/citibike.db")
us_holidays = holidays.UnitedStates()

os.makedirs("data/raw", exist_ok=True)
raw_files = [os.path.join("data/raw", f) for f in os.listdir("data/raw") if f.endswith(".csv")]
if not raw_files:
    raise SystemExit("Nenhum CSV em data/raw. Rode pipelines/ingest_kaggle.py.")

# Colunas esperadas / padronizadas
BASE_COLS = [
    "ride_id", "rideable_type", "started_at", "ended_at",
    "start_station_name", "start_station_id",
    "end_station_name", "end_station_id",
    "start_lat", "start_lng", "end_lat", "end_lng",
    "member_casual"
]

ENRICH_COLS = [
    "duration_sec", "year", "month", "day", "hour", "dow",
    "is_weekend", "is_holiday_us", "season"
]

ALL_COLS = BASE_COLS + ENRICH_COLS

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    # 1) Drop colunas de índice vindas do Kaggle/Excel
    df = df.loc[:, ~df.columns.str.contains(r"^Unnamed")].copy()

    # 2) Garantir colunas base existam (se não vierem, cria vazias)
    for c in BASE_COLS:
        if c not in df.columns:
            df[c] = np.nan

    # 3) Tipos para IDs (mantém '8179.03' como texto, não float)
    for c in ["ride_id", "start_station_id", "end_station_id", "member_casual", "rideable_type",
              "start_station_name", "end_station_name"]:
        df[c] = df[c].astype(str).replace({"nan": np.nan})

    # 4) Datas e duração
    df["started_at"] = pd.to_datetime(df["started_at"], errors="coerce")
    df["ended_at"]   = pd.to_datetime(df["ended_at"], errors="coerce")
    df["duration_sec"] = (df["ended_at"] - df["started_at"]).dt.total_seconds()

    # 5) Coordenadas numéricas
    for c in ["start_lat","start_lng","end_lat","end_lng"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # 6) Enriquecimento temporal/feriados/estação
    dt = df["started_at"]
    df["year"]  = dt.dt.year
    df["month"] = dt.dt.month
    df["day"]   = dt.dt.day
    df["hour"]  = dt.dt.hour
    df["dow"]   = dt.dt.dayofweek
    df["is_weekend"] = (df["dow"] >= 5).astype(int)

    # Feriados EUA (NYC)
    df["is_holiday_us"] = df["started_at"].dt.date.map(lambda d: int(d in us_holidays))

    def season(m):
        if pd.isna(m): return np.nan
        m = int(m)
        if m in (12,1,2): return "winter"
        if m in (3,4,5): return "spring"
        if m in (6,7,8): return "summer"
        return "fall"
    df["season"] = df["month"].apply(season)

    # 7) Seleciona apenas as colunas que existirão na tabela
    return df[ALL_COLS]

# Cria tabela trips com schema explícito (inclui station_name)
with engine.begin() as conn:
    conn.exec_driver_sql("""
    CREATE TABLE IF NOT EXISTS trips (
        ride_id TEXT PRIMARY KEY,
        rideable_type TEXT,
        started_at TIMESTAMP,
        ended_at TIMESTAMP,
        start_station_name TEXT,
        start_station_id TEXT,
        end_station_name TEXT,
        end_station_id TEXT,
        start_lat REAL,
        start_lng REAL,
        end_lat REAL,
        end_lng REAL,
        member_casual TEXT,
        duration_sec REAL,
        year INTEGER, month INTEGER, day INTEGER, hour INTEGER, dow INTEGER,
        is_weekend INTEGER, is_holiday_us INTEGER, season TEXT
    );
    """)

for path in raw_files:
    print(f"Carregando {path}")
    # Obs.: se algum arquivo for MUITO grande, ajuste o chunksize para caber em RAM
    for chunk in pd.read_csv(path, chunksize=args.chunksize):
        # Padroniza colunas, dropa Unnamed, cria enriquecimentos e seleciona colunas finais
        chunk = normalize_columns(chunk)
        # Remove linhas sem started_at ou ended_at válidos
        chunk = chunk.dropna(subset=["started_at", "ended_at", "ride_id"])
        # Upsert simplificado: como ride_id é PK, 'append' falhará se duplicar.
        # Se seu dataset tiver duplicados, trate-os aqui:
        chunk = chunk.drop_duplicates(subset=["ride_id"])
        # Inserção
        chunk.to_sql("trips", engine, if_exists="append", index=False)

print("OK: data/citibike.db preenchido e enriquecido.")
