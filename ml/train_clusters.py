import os, json, joblib, numpy as np, pandas as pd
from sqlalchemy import create_engine
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import silhouette_score

DB_URL = "sqlite:///data/citibike.db"
engine = create_engine(DB_URL)

# ------------- carregar amostra de viagens -------------
# limites de duração p/ tirar outliers extremos
query = """
SELECT
    duration_sec,
    hour,
    dow,
    is_weekend,
    member_casual,
    rideable_type,
    start_lat, start_lng,
    end_lat,   end_lng,
    month
FROM trips
WHERE duration_sec BETWEEN 60 AND 14400
"""
with engine.connect() as con:
    df = pd.read_sql(query, con)

if len(df) > 200_000:
    df = df.sample(200_000, random_state=42)
print(f"Treinando clusters com {len(df)} viagens")    

if df.empty:
    raise SystemExit("Sem dados em trips. Rode o load_to_sqlite.py.")

# ------------- features auxiliares -------------
# Distância Haversine (km)
def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1,lon1,lat2,lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2.0)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return 6371.0 * c

df["distance_km"] = haversine_km(df["start_lat"],df["start_lng"],df["end_lat"],df["end_lng"])
df["distance_km"] = df["distance_km"].fillna(0)

# Codificação cíclica de hora (para capturar periodicidade diária)
df["hour_sin"] = np.sin(2*np.pi*df["hour"]/24)
df["hour_cos"] = np.cos(2*np.pi*df["hour"]/24)

# One-hot de categorias mais informativas
cats = []
for col in ["member_casual","rideable_type"]:
    cats.append(pd.get_dummies(df[col].astype("category"), prefix=col, drop_first=False))
df = pd.concat([df.drop(columns=["member_casual","rideable_type"]), *cats], axis=1)

# Seleção final de colunas de clusterização
feature_cols = [
    "duration_sec", "distance_km",
    "hour_sin", "hour_cos",
    "dow", "is_weekend",
] + [c for c in df.columns if c.startswith("member_casual_")] \
  + [c for c in df.columns if c.startswith("rideable_type_")]

X = df[feature_cols].fillna(0).astype(float)

# Padronização
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ------------- KMeans (padrão) -------------
# k=3 para (commute, recreativo, turístico). Ajuste se quiser.
k = 3
kmeans = KMeans(n_clusters=k, random_state=42, n_init="auto")
labels = kmeans.fit_predict(X_scaled)

# qualidade (opcional, apenas logging)
try:
    sil = silhouette_score(X_scaled, labels)
    print(f"Silhouette KMeans (k={k}): {sil:.3f}")
except Exception:
    pass

# ------------- Heurística de nomes de clusters -------------
# Mapeia cada cluster para um rótulo amigável olhando médias de duração, fim de semana e hora
tmp = df.copy()
tmp["cluster"] = labels
prof = tmp.groupby("cluster").agg(
    avg_duration=("duration_sec","mean"),
    avg_distance=("distance_km","mean"),
    weekend_rate=("is_weekend","mean"),
    avg_hour=("hour","mean")
).reset_index()

# regra simples:
# - alto weekend_rate e duração maior -> "turístico"
# - dias úteis e pico de hora (7-9, 17-19) -> "commuting"
# - caso intermediário -> "recreativo"
def label_row(r):
    if r["weekend_rate"] >= 0.5 and r["avg_duration"] >= tmp["duration_sec"].median():
        return "turístico"
    if (r["weekend_rate"] < 0.5) and (7 <= r["avg_hour"] <= 9 or 17 <= r["avg_hour"] <= 19):
        return "commuting"
    return "recreativo"

prof["label"] = prof.apply(label_row, axis=1)
cluster_label_map = {int(c): lab for c, lab in zip(prof["cluster"], prof["label"])}

# ------------- Salvar artefatos -------------
os.makedirs("ml/models", exist_ok=True)
os.makedirs("ml/feature_meta", exist_ok=True)
joblib.dump(kmeans, "ml/models/cluster_kmeans.pkl")
joblib.dump(scaler, "ml/models/cluster_scaler.pkl")
meta = {
    "feature_cols": feature_cols,
    "algorithm": "kmeans",
    "n_clusters": k,
    "cluster_label_map": cluster_label_map,
}
json.dump(meta, open("ml/feature_meta/cluster_meta.json","w"), indent=2)
print("Clusters salvos: ml/models/cluster_kmeans.pkl, ml/models/cluster_scaler.pkl")
