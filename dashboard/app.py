import streamlit as st, pandas as pd
from sqlalchemy import create_engine
import pydeck as pdk
import requests, json
import plotly.express as px
import numpy as np
import os, joblib
import umap

st.set_page_config(page_title="Citi Bike 2023 – ML", layout="wide")
st.title("🚲 Citi Bike 2023 – Dashboard")

engine = create_engine("sqlite:///data/citibike.db")


@st.cache_data(show_spinner=False)
def load_series(freq):
    with engine.connect() as con:
        df = pd.read_sql("SELECT started_at as ts FROM trips", con, parse_dates=["ts"])
    if df.empty:
        return pd.DataFrame()
    s = df.set_index("ts").sort_index().resample(freq).size().to_frame("count")
    s["dow"] = s.index.dayofweek
    if freq == "H":
        s["hour"] = s.index.hour
    ordem_dias = ["segunda", "terça", "quarta", "quinta", "sexta", "sábado", "domingo"]
    s["weekday_name"] = s["dow"].map(dict(enumerate(ordem_dias)))
    return s


# ==== Seletor de visão ====
freq_label = st.radio("Visão", ["Visão diária", "Visão por hora"], horizontal=True, key="vision_radio")
freq_map = {"Visão diária": "D", "Visão por hora": "H"}
freq = freq_map[freq_label]
series = load_series(freq)

# ==== Seção superior de gráficos ====
if series.empty:
    st.warning("Sem dados. Rode ingest e load_to_sqlite.")
else:
    col1, col2 = st.columns(2)

    # Série temporal (Plotly)
    with col1:
        st.subheader("Série temporal (interativa)")
        df_plot = series.reset_index().rename(columns={"ts": "tempo"})
        hover = {"count": True, "weekday_name": True}
        if "hour" in df_plot.columns:
            hover["hour"] = True
        fig_ts = px.line(
            df_plot, x="tempo", y="count", hover_data=hover,
            labels={"tempo": "Tempo", "count": "Viagens", "weekday_name": "Dia da semana", "hour": "Hora"},
        )
        fig_ts.update_layout(margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified")
        st.plotly_chart(fig_ts, use_container_width=True)

    # Média por dia da semana (interativa) — seletor de meses com "Todos"
    with col2:
        st.subheader("Média por dia da semana (interativa)")

        # Listas de rótulos
        ordem_dias = ["segunda", "terça", "quarta", "quinta", "sexta", "sábado", "domingo"]
        meses = ["janeiro", "fevereiro", "março", "abril", "maio", "junho",
                 "julho", "agosto", "setembro", "outubro", "novembro", "dezembro"]

        # Garante coluna month na série
        if "month" not in series.columns:
            series = series.copy()
            series["month"] = series.index.month

        # Nome do mês
        series_plot = series.copy()
        series_plot["month_name"] = series_plot["month"].map(dict(zip(range(1, 13), meses)))

        # 🔹 seletor com "Todos" + meses
        mes_escolhido = st.selectbox(
            "Selecionar mês",
            options=["Todos"] + meses,
            index=0,
            key="mes_media_select"
        )

        # Se for "Todos", não filtra nada → mostra todos empilhados
        if mes_escolhido != "Todos":
            series_plot = series_plot[series_plot["month_name"] == mes_escolhido]

        # Agrega: média de viagens por (dia da semana, mês)
        agg = (
            series_plot
            .reset_index()
            .groupby(["weekday_name", "month_name"], as_index=False)["count"]
            .mean()
        )

        # Ordenações categóricas
        agg["weekday_name"] = pd.Categorical(agg["weekday_name"], categories=ordem_dias, ordered=True)
        agg["month_name"] = pd.Categorical(agg["month_name"], categories=meses, ordered=True)
        agg = agg.sort_values(["weekday_name", "month_name"])

        # Gráfico: sempre empilhado
        fig_dow = px.bar(
            agg,
            x="weekday_name",
            y="count",
            color="month_name",
            barmode="stack",
            labels={
                "weekday_name": "Dia da semana",
                "count": "Média de viagens",
                "month_name": "Mês",
            },
            hover_data={"count": ":.0f"}
        )
        title = "Média por dia da semana (todos os meses)" if mes_escolhido == "Todos" else f"Média por dia da semana ({mes_escolhido})"
        fig_dow.update_layout(
            title=title,
            margin=dict(l=10, r=10, t=40, b=10),
            legend_title_text="Mês"
        )
        st.plotly_chart(fig_dow, use_container_width=True)

st.markdown("---")

# ==== Seção: Duração com seletor de modelo ====
st.subheader("Previsão de duração (RF vs XGB)")

colM1, colM2, colM3 = st.columns(3)
with colM1:
    start_hour = st.number_input("Hora de início", 0, 23, 8, key="dur_hour")
with colM2:
    weekend_label = st.selectbox("Fim de semana?", ["não", "sim"], index=0, key="dur_weekend_select")
    is_weekend = 1 if weekend_label == "sim" else 0
with colM3:
    rideable_type = st.selectbox("Tipo de bike", ["classic_bike", "electric_bike", "docked_bike"], index=0,
                                 key="dur_bike_select")

model_dur_label = st.radio("Modelo (duração)", ["RF", "XGB"], horizontal=True, key="dur_model_radio")
model_dur = "xgb" if model_dur_label == "XGB" else "rf"

if st.button("Prever duração", key="btn_predict_duration"):
    try:
        payload = {"start_hour": int(start_hour), "is_weekend": int(is_weekend), "rideable_type": rideable_type}
        url = f"http://127.0.0.1:8000/predict/duration?model={model_dur}"
        res = requests.post(url, json=payload, timeout=60).json()
        if "error" in res:
            st.error(res["error"])
        else:
            # Converte segundos → minutos
            pred_min = res['predicted_duration_seconds'] / 60
            st.success(
                f"Modelo: {res.get('model', model_dur_label)} | "
                f"Duração prevista: {pred_min:.1f} min"
            )

    except Exception as e:
        st.error(f"Erro na predição: {e}")

st.markdown("---")

# ==== Mapa e ranking espacial com seletor de modelo ====
st.subheader("Demanda prevista por estação (RF vs CatBoost)")

dias_semana = ["segunda", "terça", "quarta", "quinta", "sexta", "sábado", "domingo"]
meses = ["janeiro", "fevereiro", "março", "abril", "maio", "junho",
         "julho", "agosto", "setembro", "outubro", "novembro", "dezembro"]
binarios = ["não", "sim"]  # ainda usamos para 'Feriado'

colA, colB, colC, colE = st.columns([1, 1, 1, 1])
with colA:
    hour = st.number_input("Hora", 0, 23, 8, key="sp_hour")
with colB:
    dia_label = st.selectbox("Dia da semana", dias_semana, index=2, key="sp_dow_select")
    dow = dias_semana.index(dia_label)
# >>> Fim de semana automático a partir do dia escolhido
is_weekend2 = 1 if dow >= 5 else 0
weekend_label_auto = "sim" if is_weekend2 else "não"
with colC:
    mes_label = st.selectbox("Mês", meses, index=5, key="sp_month_select")
    month = meses.index(mes_label) + 1
with colE:
    holiday_label = st.selectbox("Feriado (EUA)?", binarios, index=0, key="sp_holiday_select")
    is_holiday = 1 if holiday_label == "sim" else 0

# seletor de modelo (mantido)
model_spatial_label = st.radio("Modelo (espacial)", ["RF", "CatBoost"], horizontal=True, key="sp_model_radio")
model_spatial = "catboost" if model_spatial_label == "CatBoost" else "rf"

# ===== Ranking (tabela) =====
try:
    url_rank = (
        "http://127.0.0.1:8000/predict/station_demand"
        f"?hour={hour}&dow={dow}&month={month}&is_weekend={is_weekend2}&is_holiday_us={is_holiday}"
        f"&top_n=30&model={model_spatial}"
    )
    rank = requests.get(url_rank, timeout=30).json()
    if isinstance(rank, dict) and "error" in rank:
        st.info(rank["error"])
    else:
        df_rank = pd.DataFrame(rank)
        if not df_rank.empty:
            df_rank["pred_count"] = df_rank["pred_count"].astype(float).round(1)
            df_rank["station_mean"] = df_rank["station_mean"].astype(float).round(1)
            st.dataframe(
                df_rank.rename(columns={
                    "station_id": "StationId", "name": "Estação", "pred_count": "Pred", "station_mean": "Mean"
                }),
                use_container_width=True, height=360
            )
except Exception as e:
    st.error(f"Erro no ranking: {e}")

# ===== Mapa =====
try:
    api = (
        "http://127.0.0.1:8000/predict/spatial_map"
        f"?hour={hour}&dow={dow}&month={month}&is_weekend={is_weekend2}&is_holiday_us={is_holiday}"
        f"&model={model_spatial}"
    )
    gj = requests.get(api, timeout=30).json()
    feats = gj.get("features", [])
    if not feats:
        st.info(gj.get("error", "Sem features (treine e rode o pipeline espacial)."))
    else:
        dfp = pd.DataFrame([{
            "station_id": f["properties"]["station_id"],
            "name": f["properties"].get("name", ""),
            "pred_count": f["properties"]["pred_count"],
            "station_mean": f["properties"]["station_mean"],
            "lat": f["geometry"]["coordinates"][1],
            "lng": f["geometry"]["coordinates"][0],
        } for f in feats])

        view_state = pdk.ViewState(latitude=40.758, longitude=-73.9855, zoom=11, pitch=45)
        layer = pdk.Layer(
            "ScatterplotLayer",
            data=dfp,
            get_position='[lng, lat]',
            get_radius="pred_count * 3",
            radius_min_pixels=2,
            radius_max_pixels=60,
            pickable=True,
            get_fill_color='[pred_count * 5, 30, 160]',
        )
        r = pdk.Deck(
            layers=[layer],
            initial_view_state=view_state,
            tooltip={"text": "Station {station_id}\nNome {name}\nPred {pred_count}\nMean {station_mean}"},
        )
        st.pydeck_chart(r)
except Exception as e:
    st.error(f"Erro ao carregar mapa: {e}")

st.markdown("---")

# ==== Perfis de uso (clusters) ====
st.subheader("Perfis de uso (clusters)")

mes_chosen = st.selectbox("Filtrar mês (clusters)", ["Todos"] + meses, index=0, key="clusters_month_select")

try:
    resp = requests.get("http://127.0.0.1:8000/cluster/summary?sample_size=120000", timeout=30).json()
    if "error" in resp:
        st.info(resp["error"])
    else:
        profiles = pd.DataFrame(resp["profiles"])
        colP1, colP2 = st.columns(2)
        with colP1:
            st.markdown("**Distribuição de clusters**")
            fig_pie = px.pie(profiles, values="share", names="cluster_label", title="Participação por cluster",
                             hole=0.4)
            st.plotly_chart(fig_pie, use_container_width=True)
        with colP2:
            st.markdown("**Resumo de métricas por cluster**")
            prof_show = profiles[
                ["cluster_label", "n", "share", "avg_duration", "avg_distance", "weekend_rate", "avg_hour"]].copy()
            prof_show["share"] = (prof_show["share"] * 100).round(1).astype(str) + "%"
            prof_show["avg_duration"] = prof_show["avg_duration"].round(0).astype(int)
            prof_show["avg_distance"] = prof_show["avg_distance"].round(2)
            prof_show["weekend_rate"] = (prof_show["weekend_rate"] * 100).round(1).astype(str) + "%"
            prof_show["avg_hour"] = prof_show["avg_hour"].round(1)
            st.dataframe(prof_show.rename(columns={
                "cluster_label": "Cluster",
                "n": "# amostras",
                "share": "% do total",
                "avg_duration": "Duração média (s)",
                "avg_distance": "Distância média (km)",
                "weekend_rate": "% fim de semana",
                "avg_hour": "Hora média"
            }), use_container_width=True)

    # Dispersão duração × distância colorida por cluster (amostra)
    # Para simplificar, vamos buscar do DB e aplicar o modelo salvo localmente
    from sqlalchemy import create_engine as _create_engine

    engine2 = _create_engine("sqlite:///data/citibike.db")
    q = """
    SELECT duration_sec, hour, dow, is_weekend, member_casual, rideable_type,
           start_lat, start_lng, end_lat, end_lng, month
    FROM trips
    WHERE duration_sec BETWEEN 60 AND 14400
    """
    dfd = pd.read_sql(q, engine2)
    if mes_chosen != "Todos":
        dfd = dfd[dfd["month"] == (meses.index(mes_chosen) + 1)]
    if len(dfd) > 20000:
        dfd = dfd.sample(20000, random_state=42)


    def haversine_km(lat1, lon1, lat2, lon2):
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
        c = 2 * np.arcsin(np.sqrt(a))
        return 6371.0 * c


    dfd["distance_km"] = haversine_km(dfd["start_lat"], dfd["start_lng"], dfd["end_lat"], dfd["end_lng"])

    dfd["hour_sin"] = np.sin(2 * np.pi * dfd["hour"] / 24)
    dfd["hour_cos"] = np.cos(2 * np.pi * dfd["hour"] / 24)

    cats = []
    for col in ["member_casual", "rideable_type"]:
        cats.append(pd.get_dummies(dfd[col].astype("category"), prefix=col, drop_first=False))
    dfX = pd.concat([dfd.drop(columns=["member_casual", "rideable_type"]), *cats], axis=1)

    meta = json.load(open("ml/feature_meta/cluster_meta.json"))
    scaler = joblib.load("ml/models/cluster_scaler.pkl")
    kmeans = joblib.load("ml/models/cluster_kmeans.pkl")

    for c in meta["feature_cols"]:
        if c not in dfX.columns:
            dfX[c] = 0
    X = dfX[meta["feature_cols"]].fillna(0).astype(float)
    Xs = scaler.transform(X)
    dfd["cluster_id"] = kmeans.predict(Xs)
    label_map = meta.get("cluster_label_map", {})
    dfd["cluster_label"] = dfd["cluster_id"].map(lambda c: label_map.get(str(int(c)), label_map.get(int(c), str(c))))

    st.markdown("**Dispersão: duração × distância (cores = cluster)**")
    fig_sc = px.scatter(
        dfd, x="distance_km", y="duration_sec", color="cluster_label",
        opacity=0.6,
        labels={"distance_km": "Distância (km)", "duration_sec": "Duração (s)", "cluster_label": "Cluster"},
        hover_data=["hour", "dow", "is_weekend"]
    )
    st.plotly_chart(fig_sc, use_container_width=True)

except Exception as e:
    st.error(f"Erro na seção de clusters: {e}")

# ==== Separabilidade de Clusters (silhouette, PCA/UMAP) ====
st.markdown("---")
st.subheader("Separabilidade de Clusters")

from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.decomposition import PCA
import joblib, json


@st.cache_resource(show_spinner=False)
def _load_cluster_artifacts():
    meta = json.load(open("ml/feature_meta/cluster_meta.json"))
    scaler = joblib.load("ml/models/cluster_scaler.pkl")
    kmeans = joblib.load("ml/models/cluster_kmeans.pkl")
    return meta, scaler, kmeans


@st.cache_data(show_spinner=True)
def _sample_trips_for_sep(limit_rows=20_000):
    q = f"""
    SELECT duration_sec, hour, dow, is_weekend, member_casual, rideable_type,
           start_lat, start_lng, end_lat, end_lng, month
    FROM trips
    WHERE duration_sec BETWEEN 60 AND 14400
    ORDER BY RANDOM()
    LIMIT {int(limit_rows)}
    """
    with engine.connect() as con:
        return pd.read_sql(q, con)


def _haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    return 6371.0 * c


@st.cache_data(show_spinner=True)
def _compute_sep_artifacts(sample_rows=80000, use_umap=False):
    meta, scaler, kmeans = _load_cluster_artifacts()
    df = _sample_trips_for_sep(limit_rows=sample_rows)
    if df.empty:
        return None, None, None, None, None

    # Features iguais ao treino
    df = df.copy()
    df["distance_km"] = _haversine_km(df["start_lat"], df["start_lng"], df["end_lat"], df["end_lng"]).fillna(0)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    cats = []
    for col in ["member_casual", "rideable_type"]:
        cats.append(pd.get_dummies(df[col].astype("category"), prefix=col, drop_first=False))
    dff = pd.concat([df.drop(columns=["member_casual", "rideable_type"]), *cats], axis=1)

    # Alinha colunas ao treino de clusters
    feat_cols = meta["feature_cols"]
    for c in feat_cols:
        if c not in dff.columns:
            dff[c] = 0
    X = dff[feat_cols].fillna(0).astype(float)

    # Escala + clusters
    Xs = scaler.transform(X)
    labels = kmeans.predict(Xs)
    label_map = meta.get("cluster_label_map", {})
    cluster_label = pd.Series(labels).map(lambda c: label_map.get(str(int(c)), label_map.get(int(c), str(c)))).values

    # df_sil: silhouette por ponto
    sil_vals = silhouette_samples(Xs, labels)
    df_sil = pd.DataFrame({
        "silhouette": sil_vals,
        "cluster_id": labels,
        "cluster_label": cluster_label
    })

    # PCA 2D
    pca = PCA(n_components=2, random_state=42)
    emb = pca.fit_transform(Xs)
    df_pca = pd.DataFrame({
        "pca1": emb[:, 0],
        "pca2": emb[:, 1],
        "cluster_label": cluster_label,
        "duration_sec": df["duration_sec"].values,
        "distance_km": df["distance_km"].values,
        "hour": df["hour"].values,
        "dow": df["dow"].values,
        "is_weekend": df["is_weekend"].values
    })

    # UMAP 2D (opcional)
    df_umap = None
    if use_umap:
        try:

            reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=30, min_dist=0.1)
            emb_u = reducer.fit_transform(Xs)
            df_umap = pd.DataFrame({
                "u1": emb_u[:, 0],
                "u2": emb_u[:, 1],
                "cluster_label": cluster_label,
                "duration_sec": df["duration_sec"].values,
                "distance_km": df["distance_km"].values,
                "hour": df["hour"].values,
                "dow": df["dow"].values,
                "is_weekend": df["is_weekend"].values
            })
        except Exception:
            df_umap = None

    # Métricas globais (apenas para exibir)
    sil_mean = float(silhouette_score(Xs, labels))
    return df_sil, df_pca, df_umap, float(sil_mean), int(len(df))


with st.expander("🔎 Distribuição de features"):
    feat = st.selectbox("Selecione a feature numérica", ["duration_sec", "distance_km", "hour"], index=0)
    color_by = st.selectbox("Colorir por", ["member_casual", "rideable_type", "is_weekend_label"], index=0)

    # puxar do SQLite rapidamente (pode reaproveitar funções do script)
    import numpy as np, pandas as pd
    from sqlalchemy import create_engine as _eng

    engine2 = _eng("sqlite:///data/citibike.db")
    q = "SELECT duration_sec, hour, dow, month, is_weekend, member_casual, rideable_type, start_lat, start_lng, end_lat, end_lng FROM trips LIMIT 20000"
    dfx = pd.read_sql(q, engine2)


    # calc distância e labels (mesmo que no script)
    def _hav(a, b, c, d):
        a, b, c, d = map(np.radians, [a, b, c, d]);
        da = c - a;
        db = d - b
        A = np.sin(da / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin(db / 2) ** 2
        return 6371 * 2 * np.arcsin(np.sqrt(A))


    dfx["distance_km"] = _hav(dfx["start_lat"], dfx["start_lng"], dfx["end_lat"], dfx["end_lng"]).fillna(0)
    dfx["is_weekend_label"] = dfx["is_weekend"].map({0: "não", 1: "sim"})

    import plotly.express as px

    fig = px.histogram(dfx, x=feat, color=color_by, nbins=60, marginal="rug", opacity=0.8)
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)
