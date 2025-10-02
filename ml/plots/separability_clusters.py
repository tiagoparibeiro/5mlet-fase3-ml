# ml/plots/separability_clusters.py (fix: garante distance_km disponível no df usado nos gráficos)
import os, json, joblib, numpy as np, pandas as pd
from pathlib import Path
from sqlalchemy import create_engine

from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples, silhouette_score, calinski_harabasz_score, davies_bouldin_score

import plotly.express as px

DB_URL = "sqlite:///data/citibike.db"
engine = create_engine(DB_URL)

OUTDIR = Path("reports")
OUTDIR.mkdir(parents=True, exist_ok=True)

def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1,lon1,lat2,lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2.0)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return 6371.0 * c

def load_sample(max_rows=120_000):
    q = """
    SELECT duration_sec, hour, dow, is_weekend, member_casual, rideable_type,
           start_lat, start_lng, end_lat, end_lng, month
    FROM trips
    WHERE duration_sec BETWEEN 60 AND 14400
    """
    with engine.connect() as con:
        df = pd.read_sql(q, con)
    if len(df) > max_rows:
        df = df.sample(max_rows, random_state=42)
    return df

def build_features(df):
    """
    Retorna:
      X .......... matriz de features alinhada ao meta
      label_map .. mapeamento id->rótulo amigável
      feature_cols lista de colunas usadas no treino
      missing .... lista de colunas faltantes que foram adicionadas (0)
      df_feat .... df ENRIQUECIDO (contém distance_km, hour_sin/cos, etc.)
    """
    df_feat = df.copy()

    # ---- calcula distance_km SEMPRE
    needed = ["start_lat","start_lng","end_lat","end_lng"]
    if not all(c in df_feat.columns for c in needed):
        raise RuntimeError(f"Colunas de coordenadas ausentes em trips. Tenho: {sorted(df_feat.columns.tolist())}")
    df_feat["distance_km"] = haversine_km(df_feat["start_lat"],df_feat["start_lng"],
                                          df_feat["end_lat"],df_feat["end_lng"]).fillna(0)

    # codificação cíclica de hora
    df_feat["hour_sin"] = np.sin(2*np.pi*df_feat["hour"]/24)
    df_feat["hour_cos"] = np.cos(2*np.pi*df_feat["hour"]/24)

    # one-hot categóricas
    cats = []
    for col in ["member_casual","rideable_type"]:
        cats.append(pd.get_dummies(df_feat[col].astype("category"), prefix=col, drop_first=False))
    dff = pd.concat([df_feat.drop(columns=["member_casual","rideable_type"]), *cats], axis=1)

    # carrega meta (lista de features usadas no treino do cluster)
    meta = json.load(open("ml/feature_meta/cluster_meta.json"))
    feature_cols = meta["feature_cols"]

    # ---- garante TODAS as colunas do meta (preenche faltantes com 0)
    missing = [c for c in feature_cols if c not in dff.columns]
    if missing:
        print("[WARN] Colunas faltantes no DataFrame (serão adicionadas com 0):", missing)
        for c in missing:
            dff[c] = 0

    # seleciona apenas as do meta
    X = dff[feature_cols].fillna(0).astype(float)

    # rótulos amigáveis
    label_map = meta.get("cluster_label_map", {})

    return X, label_map, feature_cols, missing, df_feat

def main():
    print("→ Carregando dados/artefatos…")
    df_raw = load_sample()
    if df_raw.empty:
        raise SystemExit("Sem dados em trips. Rode os pipelines antes.")

    # == usa df_feat ENRIQUECIDO para gráficos (tem distance_km)
    X, label_map, feature_cols, missing, df_feat = build_features(df_raw)

    # carrega scaler e kmeans usados no treino
    scaler = joblib.load("ml/models/cluster_scaler.pkl")
    kmeans = joblib.load("ml/models/cluster_kmeans.pkl")

    # transforma e prediz clusters
    Xs = scaler.transform(X)
    labels = kmeans.predict(Xs)

    # métricas globais
    sil = silhouette_score(Xs, labels)
    ch  = calinski_harabasz_score(Xs, labels)
    db  = davies_bouldin_score(Xs, labels)
    print(f"Silhouette={sil:.3f} | Calinski-Harabasz={ch:.1f} | Davies-Bouldin={db:.3f}")

    # mapeia rótulos amigáveis
    label_series = pd.Series(labels).map(lambda c: label_map.get(str(int(c)), label_map.get(int(c), str(c))))

    # df_sil
    s_vals = silhouette_samples(Xs, labels)
    df_sil = pd.DataFrame({"silhouette": s_vals, "cluster_id": labels, "cluster_label": label_series})
    fig_sil = px.violin(
        df_sil, x="cluster_label", y="silhouette", points="all", box=True,
        title=f"Silhouette por cluster (média global = {sil:.3f})",
        labels={"cluster_label":"Cluster","silhouette":"Silhouette"}
    )
    fig_sil.write_html(str(OUTDIR / "clusters_silhouette.html"))
    try:
        import kaleido  # noqa
        fig_sil.write_image(str(OUTDIR / "clusters_silhouette.png"))
    except Exception:
        pass
    print("✓ Silhouette salvo em reports/clusters_silhouette.(html|png)")

    # PCA 2D — usa df_feat (enriquecido) para hover/variáveis auxiliares
    pca = PCA(n_components=2, random_state=42)
    emb = pca.fit_transform(Xs)
    df_pca = pd.DataFrame({
        "pca1": emb[:,0],
        "pca2": emb[:,1],
        "cluster_label": label_series,
        "duration_sec": df_feat["duration_sec"].values,
        "distance_km": df_feat["distance_km"].values,
        "hour": df_feat["hour"].values,
        "dow": df_feat["dow"].values,
        "is_weekend": df_feat["is_weekend"].values
    })
    fig_pca = px.scatter(
        df_pca.sample(min(60_000, len(df_pca)), random_state=42),
        x="pca1", y="pca2", color="cluster_label",
        opacity=0.65, title="Separabilidade (PCA 2D)",
        hover_data=["duration_sec","distance_km","hour","dow","is_weekend"]
    )
    fig_pca.write_html(str(OUTDIR / "clusters_pca2d.html"))
    try:
        import kaleido  # noqa
        fig_pca.write_image(str(OUTDIR / "clusters_pca2d.png"))
    except Exception:
        pass
    print("✓ PCA 2D salvo em reports/clusters_pca2d.(html|png)")

    # UMAP 2D (opcional)
    try:
        import umap
        reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=30, min_dist=0.1)
        emb_u = reducer.fit_transform(Xs)
        df_umap = pd.DataFrame({
            "u1": emb_u[:,0],
            "u2": emb_u[:,1],
            "cluster_label": label_series,
            "duration_sec": df_feat["duration_sec"].values,
            "distance_km": df_feat["distance_km"].values,
            "hour": df_feat["hour"].values,
            "dow": df_feat["dow"].values,
            "is_weekend": df_feat["is_weekend"].values
        })
        fig_umap = px.scatter(
            df_umap.sample(min(60_000, len(df_umap)), random_state=42),
            x="u1", y="u2", color="cluster_label",
            opacity=0.65, title="Separabilidade (UMAP 2D)",
            hover_data=["duration_sec","distance_km","hour","dow","is_weekend"]
        )
        fig_umap.write_html(str(OUTDIR / "clusters_umap2d.html"))
        try:
            import kaleido  # noqa
            fig_umap.write_image(str(OUTDIR / "clusters_umap2d.png"))
        except Exception:
            pass
        print("✓ UMAP 2D salvo em reports/clusters_umap2d.(html|png)")
    except Exception:
        print("UMAP não instalado. Pulei UMAP 2D (pip install umap-learn).")

if __name__ == "__main__":
    main()
