# ml/plots/feature_distributions.py
import os, numpy as np, pandas as pd
from pathlib import Path
from sqlalchemy import create_engine

import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go

DB_URL = "sqlite:///data/citibike.db"
engine = create_engine(DB_URL)
OUTDIR = Path("reports/feature_distributions")
OUTDIR.mkdir(parents=True, exist_ok=True)

def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1,lon1,lat2,lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2.0)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return 6371.0 * c

def load_df(max_rows=300_000):
    q = """
    SELECT
      duration_sec, hour, dow, month, is_weekend, is_holiday_us,
      member_casual, rideable_type,
      start_lat, start_lng, end_lat, end_lng
    FROM trips
    WHERE duration_sec BETWEEN 60 AND 14400
    """
    with engine.connect() as con:
        df = pd.read_sql(q, con)
    if len(df) > max_rows:
        df = df.sample(max_rows, random_state=42)
    return df

def build_features(df):
    df = df.copy()
    # distância
    df["distance_km"] = haversine_km(df["start_lat"],df["start_lng"],df["end_lat"],df["end_lng"]).fillna(0)
    # hora cíclica
    df["hour_sin"] = np.sin(2*np.pi*df["hour"]/24)
    df["hour_cos"] = np.cos(2*np.pi*df["hour"]/24)
    # nomes
    dow_names = ["segunda","terça","quarta","quinta","sexta","sábado","domingo"]
    month_names = ["janeiro","fevereiro","março","abril","maio","junho",
                   "julho","agosto","setembro","outubro","novembro","dezembro"]
    df["dow_name"] = df["dow"].map(dict(enumerate(dow_names)))
    df["month_name"] = df["month"].map(dict(zip(range(1,13), month_names)))
    df["is_weekend_label"] = df["is_weekend"].map({0:"não",1:"sim"})
    df["is_holiday_label"] = df["is_holiday_us"].map({0:"não",1:"sim"})
    return df

def save_fig(fig, name):
    html = OUTDIR / f"{name}.html"
    png  = OUTDIR / f"{name}.png"
    fig.write_html(str(html))
    try:
        fig.write_image(str(png))
    except Exception as e:
        print(f"(warning) falha ao salvar PNG {png.name}: {e}")
    print("✓ salvo:", html.name, "e", png.name)

def hist_kde(df, col, color=None, bins=60, title=None):
    fig = px.histogram(
        df, x=col, color=color, nbins=bins, marginal="rug",
        histnorm=None, opacity=0.8,
        labels={col: col, color: color if color else ""}
    )
    fig.update_layout(title=title or f"Distribuição de {col}", bargap=0.02, hovermode="x")
    return fig

def violin_box(df, y, x=None, color=None, title=None):
    fig = px.violin(
        df, y=y, x=x, color=color, box=True, points="outliers",
        labels={y:y, x: x if x else "", color: color if color else ""}
    )
    fig.update_layout(title=title or f"Violin/Box de {y} por {x or '—'}")
    return fig

def bar_categorical(df, col, title=None):
    s = df[col].value_counts(dropna=False).reset_index()
    s.columns = [col, "count"]
    fig = px.bar(s, x=col, y="count", text="count", title=title or f"Frequência de {col}")
    fig.update_traces(textposition="outside")
    fig.update_layout(xaxis={'categoryorder':'total descending'})
    return fig

def corr_heatmap(df, cols, title="Correlação (Pearson)"):
    corr = df[cols].corr(method="pearson")
    fig = px.imshow(
        corr, text_auto=True, aspect="auto",
        color_continuous_scale="RdBu_r", origin="lower",
        title=title, zmin=-1, zmax=1
    )
    fig.update_layout(margin=dict(l=10,r=10,t=40,b=10))
    return fig

def main():
    print("→ carregando dados…")
    df = load_df()
    if df.empty:
        raise SystemExit("Sem dados em trips. Rode os pipelines antes.")
    df = build_features(df)

    # listas de colunas
    num_cols = [
        "duration_sec","distance_km","hour","dow","month","hour_sin","hour_cos"
    ]
    cat_cols = [
        "member_casual","rideable_type","dow_name","month_name","is_weekend_label","is_holiday_label"
    ]

    # 1) Histogramas / KDE (numéricas), colorindo por grupos úteis
    for col in ["duration_sec","distance_km","hour"]:
        fig = hist_kde(df, col, color="member_casual",
                       title=f"Distribuição de {col} por tipo de usuário (member_casual)")
        save_fig(fig, f"hist_{col}_by_member")

        fig2 = hist_kde(df, col, color="rideable_type",
                        title=f"Distribuição de {col} por tipo de bike (rideable_type)")
        save_fig(fig2, f"hist_{col}_by_bike")

    # 2) Violin/Box por categorias
    for col in ["duration_sec","distance_km"]:
        fig = violin_box(df, y=col, x="dow_name", color="member_casual",
                         title=f"{col} por dia da semana (split por tipo de usuário)")
        save_fig(fig, f"violin_{col}_by_dow_member")

        fig2 = violin_box(df, y=col, x="month_name", color="rideable_type",
                          title=f"{col} por mês (split por tipo de bike)")
        save_fig(fig2, f"violin_{col}_by_month_bike")

        fig3 = violin_box(df, y=col, x="is_weekend_label", color="member_casual",
                          title=f"{col} por fim de semana (split por tipo de usuário)")
        save_fig(fig3, f"violin_{col}_by_weekend_member")

    # 3) Barras para categóricas
    for col in cat_cols:
        fig = bar_categorical(df, col, title=f"Frequência de {col}")
        save_fig(fig, f"bar_{col}")

    # 4) Heatmap de correlação entre numéricas
    fig = corr_heatmap(df, num_cols, title="Correlação (Pearson) – features numéricas")
    save_fig(fig, "correlation_numeric")

    # 5) (Opcional) Relação 2D útil para regressão: Preditores principais vs alvo
    #    aqui, sem rodar modelo — apenas pairwise simples:
    for col in ["hour","dow","distance_km","month"]:
        fig = px.box(df, x=col, y="duration_sec", points=False,
                     title=f"Duração vs {col}", labels={"duration_sec":"Duração (s)"})
        fig.update_layout(xaxis={'categoryorder':'category ascending'})
        save_fig(fig, f"duration_vs_{col}")

    print("✓ finalizado; arquivos em", OUTDIR.resolve())

if __name__ == "__main__":
    main()
