#!/usr/bin/env python3
"""
scripts/preprocess.py

Script offline para pré-processamento do dataset do dashboard.

O que ele gera (padrão):
- series_daily.parquet        -> contagem diária (col: ts, count, dow, weekday_name, month, ...)
- series_hourly.parquet       -> contagem horária (col: ts, count, dow, hour, weekday_name, month, ...)
- trips_sample.parquet        -> amostra pré-processada (distance_km, hour_sin, hour_cos, ...)
- cluster_pca.parquet         -> (opcional) PCA 2D embeddings com label de cluster
- cluster_umap.parquet        -> (opcional) UMAP 2D embeddings com label de cluster
- cluster_summary.json        -> resumo (silhouette mean, n_samples, paths)
"""

import os
import argparse
import json
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sqlalchemy import create_engine
import joblib

# Try import umap, but it's optional
try:
    import umap as umap_lib
    _HAS_UMAP = True
except Exception:
    umap_lib = None
    _HAS_UMAP = False

from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples, silhouette_score


# -----------------------
# Helpers
# -----------------------
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def haversine_km_vec(lat1, lon1, lat2, lon2):
    """Vectorized haversine (returns km). Accepts pandas Series / numpy arrays."""
    lat1_rad = np.radians(lat1.values if hasattr(lat1, "values") else lat1)
    lon1_rad = np.radians(lon1.values if hasattr(lon1, "values") else lon1)
    lat2_rad = np.radians(lat2.values if hasattr(lat2, "values") else lat2)
    lon2_rad = np.radians(lon2.values if hasattr(lon2, "values") else lon2)
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    return 6371.0 * c


# -----------------------
# Step 1: aggregate time series (SQL-side aggregation for speed)
# -----------------------
def aggregate_time_series(engine, out_dir: Path):
    print("-> Gerando séries agregadas (diária e horária) via SQL...")
    # Diária
    q_daily = """
    SELECT date(started_at) AS ts, COUNT(*) AS count
    FROM trips
    GROUP BY date(started_at)
    ORDER BY ts
    """
    df_daily = pd.read_sql(q_daily, engine, parse_dates=["ts"])
    if not df_daily.empty:
        df_daily = df_daily.set_index("ts").sort_index()
        df_daily = df_daily.rename_axis("ts").reset_index()
        df_daily["dow"] = df_daily["ts"].dt.dayofweek
        df_daily["month"] = df_daily["ts"].dt.month
        ordem_dias = ["segunda","terça","quarta","quinta","sexta","sábado","domingo"]
        df_daily["weekday_name"] = df_daily["dow"].map(dict(enumerate(ordem_dias)))
        df_daily.to_parquet(out_dir / "series_daily.parquet", index=False, compression="snappy")
        print("   -> series_daily.parquet salvo")
    else:
        print("   -> WARNING: série diária vazia")

    # Horária
    q_hourly = """
    SELECT strftime('%Y-%m-%d %H:00:00', started_at) AS ts, COUNT(*) AS count
    FROM trips
    GROUP BY strftime('%Y-%m-%d %H', started_at)
    ORDER BY ts
    """
    df_hourly = pd.read_sql(q_hourly, engine, parse_dates=["ts"])
    if not df_hourly.empty:
        df_hourly = df_hourly.set_index("ts").sort_index()
        df_hourly = df_hourly.rename_axis("ts").reset_index()
        df_hourly["dow"] = df_hourly["ts"].dt.dayofweek
        df_hourly["hour"] = df_hourly["ts"].dt.hour
        df_hourly["month"] = df_hourly["ts"].dt.month
        ordem_dias = ["segunda","terça","quarta","quinta","sexta","sábado","domingo"]
        df_hourly["weekday_name"] = df_hourly["dow"].map(dict(enumerate(ordem_dias)))
        df_hourly.to_parquet(out_dir / "series_hourly.parquet", index=False, compression="snappy")
        print("   -> series_hourly.parquet salvo")
    else:
        print("   -> WARNING: série horária vazia")


# -----------------------
# Step 2: build a preprocessed sample for plotting / clustering
# -----------------------
def build_trips_sample(engine, out_dir: Path, sample_size: int):
    print(f"-> Gerando amostra de {sample_size} linhas para 'trips_sample.parquet' (SQL ORDER BY RANDOM())...")
    q = f"""
    SELECT duration_sec, hour, dow, is_weekend, member_casual, rideable_type,
           start_lat, start_lng, end_lat, end_lng, month
    FROM trips
    WHERE duration_sec BETWEEN 60 AND 14400
    ORDER BY RANDOM()
    LIMIT {int(sample_size)}
    """
    df = pd.read_sql(q, engine)
    if df.empty:
        print("   -> ERROR: consulta retornou vazia")
        return None

    # Distância
    df["distance_km"] = pd.Series(haversine_km_vec(df["start_lat"], df["start_lng"], df["end_lat"], df["end_lng"])).fillna(0)

    # Hour cyclic features
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    # is_weekend label
    df["is_weekend_label"] = df["is_weekend"].map({0: "não", 1: "sim"})
    # Save
    out_path = out_dir / "trips_sample.parquet"
    df.to_parquet(out_path, index=False, compression="snappy")
    print(f"   -> trips_sample.parquet salvo ({len(df)} linhas)")
    return out_path


# -----------------------
# Step 3: optional: compute cluster embeddings / silhouette / PCA / UMAP on sample
# -----------------------
def compute_cluster_artifacts(sample_parquet: Path, model_dir: Path, out_dir: Path, compute_umap: bool):
    print("-> Tentar carregar modelos de cluster (scaler + kmeans + meta)...")
    meta_path = model_dir / "feature_meta" / "cluster_meta.json"
    scaler_path = model_dir / "models" / "cluster_scaler.pkl"
    kmeans_path = model_dir / "models" / "cluster_kmeans.pkl"

    if not (meta_path.exists() and scaler_path.exists() and kmeans_path.exists()):
        print("   -> Model artifacts não encontrados. Pulando etapa de cluster embeddings.")
        return None

    meta = json.load(open(meta_path, "r"))
    scaler = joblib.load(scaler_path)
    kmeans = joblib.load(kmeans_path)

    print("-> Carregando amostra pré-processada...")
    df = pd.read_parquet(sample_parquet)

    # Build features same as treino
    cats = []
    for col in ["member_casual", "rideable_type"]:
        cats.append(pd.get_dummies(df[col].astype("category"), prefix=col, drop_first=False))
    dfX = pd.concat([df.drop(columns=["member_casual", "rideable_type"]), *cats], axis=1)

    # Align columns with meta
    feat_cols = meta["feature_cols"]
    for c in feat_cols:
        if c not in dfX.columns:
            dfX[c] = 0

    X = dfX[feat_cols].fillna(0).astype(float)

    print("-> Escalando e prevendo clusters...")
    Xs = scaler.transform(X)
    labels = kmeans.predict(Xs)
    label_map = meta.get("cluster_label_map", {})
    cluster_label = [label_map.get(str(int(l)), label_map.get(int(l), str(int(l)))) for l in labels]

    # silhouette por ponto (pode ser custoso, mas aqui em amostra)
    try:
        sil_vals = silhouette_samples(Xs, labels)
        sil_mean = float(silhouette_score(Xs, labels))
    except Exception as ex:
        print("   -> Aviso: erro ao calcular silhouette (pode ser memória). Pulando silhouette.", ex)
        sil_vals = None
        sil_mean = None

    # PCA (2D)
    print("-> PCA 2D...")
    pca = PCA(n_components=2, random_state=42)
    emb_pca = pca.fit_transform(Xs)
    df_pca = pd.DataFrame({
        "pca1": emb_pca[:, 0],
        "pca2": emb_pca[:, 1],
        "cluster_label": cluster_label,
        "duration_sec": df["duration_sec"].values,
        "distance_km": df["distance_km"].values,
        "hour": df["hour"].values,
        "dow": df["dow"].values,
        "is_weekend": df["is_weekend"].values
    })
    df_pca.to_parquet(out_dir / "cluster_pca.parquet", index=False, compression="snappy")
    print("   -> cluster_pca.parquet salvo")

    # UMAP (opcional)
    df_umap = None
    if compute_umap:
        if not _HAS_UMAP:
            print("   -> UMAP não instalado; pulando UMAP.")
        else:
            try:
                print("-> UMAP 2D (isso pode demorar dependendo do sample)...")
                reducer = umap_lib.UMAP(n_components=2, random_state=42, n_neighbors=30, min_dist=0.1)
                emb_umap = reducer.fit_transform(Xs)
                df_umap = pd.DataFrame({
                    "u1": emb_umap[:, 0],
                    "u2": emb_umap[:, 1],
                    "cluster_label": cluster_label,
                    "duration_sec": df["duration_sec"].values,
                    "distance_km": df["distance_km"].values,
                    "hour": df["hour"].values,
                    "dow": df["dow"].values,
                    "is_weekend": df["is_weekend"].values
                })
                df_umap.to_parquet(out_dir / "cluster_umap.parquet", index=False, compression="snappy")
                print("   -> cluster_umap.parquet salvo")
            except Exception as ex:
                print("   -> Erro ao rodar UMAP:", ex)

    # Salvar summary
    summary = {
        "n_samples": int(len(df)),
        "silhouette_mean": sil_mean,
        "files": {
            "pca": str(out_dir / "cluster_pca.parquet"),
            "umap": str(out_dir / "cluster_umap.parquet") if df_umap is not None else None
        }
    }
    if sil_vals is not None:
        # salvar silhouette por ponto (opcional)
        df_sil = pd.DataFrame({
            "silhouette": sil_vals.tolist(),
            "cluster_id": labels.tolist(),
            "cluster_label": cluster_label
        })
        df_sil.to_parquet(out_dir / "cluster_silhouette.parquet", index=False, compression="snappy")
        summary["files"]["silhouette"] = str(out_dir / "cluster_silhouette.parquet")

    json.dump(summary, open(out_dir / "cluster_summary.json", "w"), indent=2)
    print("   -> cluster_summary.json salvo")
    return summary


# -----------------------
# Main
# -----------------------
def main():
    parser = argparse.ArgumentParser(description="Preprocessamento offline para dashboard Streamlit (Citi Bike)")
    parser.add_argument("--db", default="data/citibike.db", help="Path para o sqlite DB")
    parser.add_argument("--out", default="data/preprocessed", help="Diretório de saída para arquivos pré-processados")
    parser.add_argument("--sample_size", type=int, default=20000, help="Tamanho da amostra de trips (`trips_sample.parquet`)")
    parser.add_argument("--compute-umap", action="store_true", help="Se passado, roda UMAP (pode ser pesado)")
    parser.add_argument("--model-dir", default=".", help="Diretório base para buscar `ml/models` e `ml/feature_meta`")
    args = parser.parse_args()

    out_dir = Path(args.out)
    ensure_dir(out_dir)

    engine = create_engine(f"sqlite:///{args.db}")

    # 1) Séries agregadas
    aggregate_time_series(engine, out_dir)

    # 2) Amostra pré-processada
    sample_path = build_trips_sample(engine, out_dir, args.sample_size)
    if sample_path is None:
        print("Erro: amostra não gerada. Abortando etapas seguintes.")
        return

    # 3) (Opcional) artifacts de cluster / embeddings
    compute_cluster_artifacts(sample_path, Path(args.model_dir), out_dir, compute_umap=args.compute_umap)

    print("-> Pré-processamento finalizado. Arquivos em:", out_dir.resolve())


if __name__ == "__main__":
    main()
