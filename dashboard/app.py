import streamlit as st, pandas as pd
from sqlalchemy import create_engine
import pydeck as pdk
import requests
import plotly.express as px
import json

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
    # mapeia dow -> nome do dia
    ordem_dias = ["segunda","terça","quarta","quinta","sexta","sábado","domingo"]
    s["weekday_name"] = s["dow"].map(dict(enumerate(ordem_dias)))
    return s

# opções amigáveis
freq_label = st.radio("Visão", ["Visão por dia", "Visão por hora"], horizontal=True)

# mapeia label → código usado no resample
freq_map = {
    "Visão por dia": "D",
    "Visão por hora": "H",
}
freq = freq_map[freq_label]

series = load_series(freq)


if series.empty:
    st.warning("Sem dados. Rode ingest e load_to_sqlite.")
else:
    col1, col2 = st.columns(2)

    # -------- Gráfico 1: Série temporal (interativo) --------
    with col1:
        st.subheader("Série temporal (interativa)")
        # Prepara uma coluna de rótulo de tempo para hover limpo
        df_plot = series.reset_index().rename(columns={"ts": "tempo"})
        # hover_data mostra contagem e, se houver, hora e nome do dia
        hover = {"count": True}
        if "hour" in df_plot.columns:
            hover["hour"] = True
        hover["weekday_name"] = True

        fig_ts = px.line(
            df_plot,
            x="tempo",
            y="count",
            hover_data=hover,
            labels={
                "tempo": "Tempo",
                "count": "Viagens",
                "weekday_name": "Dia da semana",
                "hour": "Hora",
            },
        )
        fig_ts.update_layout(margin=dict(l=10,r=10,t=10,b=10), hovermode="x unified")
        st.plotly_chart(fig_ts, use_container_width=True)

        # -------- Gráfico 2: Média por dia da semana (interativo + filtro de mês) --------
    with col2:
        st.subheader("Média por dia da semana (interativa)")

        # lista de meses (1–12) → nomes PT-BR
        meses = ["janeiro","fevereiro","março","abril","maio","junho",
                 "julho","agosto","setembro","outubro","novembro","dezembro"]

        # cria coluna "month" se não existir
        if "month" not in series.columns:
            series = series.copy()
            series["month"] = series.index.month

        mes_label = st.selectbox("Filtrar por mês", ["Todos"] + meses, index=0)
        if mes_label != "Todos":
            month = meses.index(mes_label) + 1
            filtered = series[series["month"] == month]
        else:
            filtered = series

        ordem_dias = ["segunda","terça","quarta","quinta","sexta","sábado","domingo"]
        agg = (
            filtered.reset_index()
                    .groupby("weekday_name", as_index=False)["count"].mean()
        )

        # garante ordenação correta dos dias
        agg["weekday_name"] = pd.Categorical(agg["weekday_name"], categories=ordem_dias, ordered=True)
        agg = agg.sort_values("weekday_name")

        fig_dow = px.bar(
            agg,
            x="weekday_name",
            y="count",
            labels={"weekday_name": "Dia da semana", "count": "Média de viagens"},
            hover_data={"count":":.0f"}
        )
        title = f"Média por dia da semana ({mes_label})" if mes_label != "Todos" else "Média por dia da semana (todos os meses)"
        fig_dow.update_layout(title=title, margin=dict(l=10,r=10,t=40,b=10))
        st.plotly_chart(fig_dow, use_container_width=True)


st.markdown("---")
st.subheader("Mapa – Demanda prevista por estação (pydeck)")

# Controles rotulados (como você já pediu)
dias_semana = ["segunda", "terça", "quarta", "quinta", "sexta", "sábado", "domingo"]
meses = ["janeiro", "fevereiro", "março", "abril", "maio", "junho",
         "julho", "agosto", "setembro", "outubro", "novembro", "dezembro"]
binarios = ["não", "sim"]

colA, colB, colC, colD, colE = st.columns(5)
with colA:
    hour = st.number_input("Hora", 0, 23, 8)
with colB:
    dia_label = st.selectbox("Dia da semana", dias_semana, index=2)
    dow = dias_semana.index(dia_label)
with colC:
    mes_label = st.selectbox("Mês", meses, index=5)
    month = meses.index(mes_label) + 1
with colD:
    weekend_label = st.selectbox("Fim de semana?", binarios, index=0)
    is_weekend = 1 if weekend_label == "sim" else 0
with colE:
    holiday_label = st.selectbox("Feriado (EUA)?", binarios, index=0)
    is_holiday = 1 if holiday_label == "sim" else 0

api = (
    "http://127.0.0.1:8000/predict/spatial_map"
    f"?hour={hour}&dow={dow}&month={month}&is_weekend={is_weekend}&is_holiday_us={is_holiday}"
)

try:
    gj = requests.get(api, timeout=10).json()
    feats = gj.get("features", [])
    if not feats:
        st.info("Sem features (treine e rode o pipeline espacial).")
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
        # <<< Tooltip com StationId + Nome + Pred + Mean
        r = pdk.Deck(
            layers=[layer],
            initial_view_state=view_state,
            tooltip={"text": "Estação: {station_id}\nNome: {name}\nPrevisão: {pred_count}\nMédia Histórica: {station_mean}"},
        )
        st.pydeck_chart(r)

        with st.expander("O que significam Pred e Mean?"):
            st.markdown(
                """
                **nPrevisão - Pred** = **previsão** do **nº de viagens** para esta estação nas condições escolhidas
                (hora, dia da semana, mês, fim de semana, feriado).  
                **Média Histórica - Mean** = **média histórica** de viagens por hora da estação (baseline) calculada
                sobre o seu histórico agregado.
                """
            )
except Exception as e:
    st.error(f"Erro ao carregar mapa: {e}")

# --- Perfis de uso (clusters) ---


st.markdown("---")
st.subheader("Perfis de uso (clusters)")

# Filtro por mês (opcional)
meses = ["janeiro","fevereiro","março","abril","maio","junho",
         "julho","agosto","setembro","outubro","novembro","dezembro"]
mes_chosen = st.selectbox("Filtrar mês (clusters)", ["Todos"] + meses, index=0)

# Busca resumo via API (rápido) e, opcionalmente, desenha amostra detalhada
try:
    import requests
    resp = requests.get("http://127.0.0.1:8000/cluster/summary?sample_size=120000", timeout=20).json()
    if "error" in resp:
        st.info(resp["error"])
    else:
        profiles = pd.DataFrame(resp["profiles"])
        colA, colB = st.columns(2)
        with colA:
            st.markdown("**Distribuição de clusters**")
            fig_pie = px.pie(
                profiles,
                values="share",
                names="cluster_label",
                title="Participação por cluster",
                hole=0.4
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with colB:
            st.markdown("**Resumo de métricas por cluster**")
            prof_show = profiles[["cluster_label","n","share","avg_duration","avg_distance","weekend_rate","avg_hour"]].copy()
            prof_show["share"] = (prof_show["share"]*100).round(1).astype(str)+"%"
            prof_show["avg_duration"] = prof_show["avg_duration"].round(0).astype(int)
            prof_show["avg_distance"] = prof_show["avg_distance"].round(2)
            prof_show["weekend_rate"] = (prof_show["weekend_rate"]*100).round(1).astype(str)+"%"
            prof_show["avg_hour"] = prof_show["avg_hour"].round(1)
            st.dataframe(prof_show.rename(columns={
                "cluster_label":"Cluster",
                "n":"# amostras",
                "share":"% do total",
                "avg_duration":"Duração média (s)",
                "avg_distance":"Distância média (km)",
                "weekend_rate":"% fim de semana",
                "avg_hour":"Hora média"
            }), use_container_width=True)

        # (Opcional) carregar uma amostra detalhada para scatter
        # Para manter simples e offline da API, vamos ler direto do DB e aplicar o modelo salvo
        import os, joblib, numpy as np
        from sqlalchemy import create_engine
        engine = create_engine("sqlite:///data/citibike.db")
        q = """
        SELECT duration_sec, hour, dow, is_weekend, member_casual, rideable_type,
               start_lat, start_lng, end_lat, end_lng, month
        FROM trips
        WHERE duration_sec BETWEEN 60 AND 14400
        """
        df = pd.read_sql(q, engine)
        if mes_chosen != "Todos":
            df = df[df["month"] == (meses.index(mes_chosen)+1)]
        if len(df) > 20000:
            df = df.sample(20000, random_state=42)

        def haversine_km(lat1, lon1, lat2, lon2):
            import numpy as np
            lat1, lon1, lat2, lon2 = map(np.radians, [lat1,lon1,lat2,lon2])
            dlat = lat2 - lat1
            dlon = lon2 - lon1
            a = np.sin(dlat/2.0)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2.0)**2
            c = 2 * np.arcsin(np.sqrt(a))
            return 6371.0 * c
        df["distance_km"] = haversine_km(df["start_lat"],df["start_lng"],df["end_lat"],df["end_lng"])

        df["hour_sin"] = np.sin(2*np.pi*df["hour"]/24)
        df["hour_cos"] = np.cos(2*np.pi*df["hour"]/24)

        cats = []
        for col in ["member_casual","rideable_type"]:
            cats.append(pd.get_dummies(df[col].astype("category"), prefix=col, drop_first=False))
        dfX = pd.concat([df.drop(columns=["member_casual","rideable_type"]), *cats], axis=1)

        meta = json.load(open("ml/feature_meta/cluster_meta.json"))
        scaler = joblib.load("ml/models/cluster_scaler.pkl")
        kmeans = joblib.load("ml/models/cluster_kmeans.pkl")

        for c in meta["feature_cols"]:
            if c not in dfX.columns:
                dfX[c] = 0
        X = dfX[meta["feature_cols"]].fillna(0).astype(float)
        Xs = scaler.transform(X)
        df["cluster_id"] = kmeans.predict(Xs)
        label_map = meta.get("cluster_label_map", {})
        df["cluster_label"] = df["cluster_id"].map(lambda c: label_map.get(str(int(c)), label_map.get(int(c), str(c))))

        st.markdown("**Dispersão: duração × distância (colorido por cluster)**")
        fig_sc = px.scatter(
            df,
            x="distance_km",
            y="duration_sec",
            color="cluster_label",
            opacity=0.6,
            labels={"distance_km":"Distância (km)","duration_sec":"Duração (s)","cluster_label":"Cluster"},
            hover_data=["hour","dow","is_weekend"]
        )
        st.plotly_chart(fig_sc, use_container_width=True)

except Exception as e:
    st.error(f"Erro na seção de clusters: {e}")
