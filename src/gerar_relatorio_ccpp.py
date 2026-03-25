"""
Gera relatório HTML profissional (dark mode): EDA narrativa + modelagem + conclusões.
Saída: reports/relatorio_ccpp.html (raiz do repositório).
"""

from __future__ import annotations

import base64
import html as html_lib
import io
import os
import warnings
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors
from matplotlib.gridspec import GridSpec
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

N_JOBS = int(os.environ.get("SKLEARN_N_JOBS", "1"))

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "CCPP_data.csv"
OUT_HTML = ROOT / "reports" / "relatorio_ccpp.html"

FEATURE_NAMES_PT = {
    "AT": "Temperatura ambiente (°C)",
    "V": "Vácuo de exaustão (cm Hg)",
    "AP": "Pressão ambiente (mb)",
    "RH": "Umidade relativa (%)",
    "PE": "Produção líquida (MW)",
}

# Paleta dark harmoniosa (UI + gráficos)
C_BG = "#0b0f14"
C_SURFACE = "#121824"
C_CARD = "#161d2a"
C_BORDER = "#2a3548"
C_TEXT = "#e8edf4"
C_MUTED = "#8b9cb3"
C_ACCENT = "#2dd4bf"
C_ACCENT2 = "#a78bfa"
C_WARN = "#fbbf24"
C_PINK = "#f472b6"


def _fig_to_data_uri(fig: plt.Figure, dpi: int = 110) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _mpl_dark_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": C_BG,
            "axes.facecolor": C_CARD,
            "axes.edgecolor": C_BORDER,
            "axes.labelcolor": C_TEXT,
            "text.color": C_TEXT,
            "xtick.color": C_MUTED,
            "ytick.color": C_MUTED,
            "grid.color": C_BORDER,
            "grid.alpha": 0.45,
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Segoe UI",
                "Inter",
                "Helvetica Neue",
                "Arial",
                "sans-serif",
            ],
            "axes.titleweight": "600",
        }
    )


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    expected = {"AT", "V", "AP", "RH", "PE"}
    if set(df.columns) != expected:
        raise ValueError(f"Colunas esperadas {expected}, obtidas {set(df.columns)}")
    return df


def plot_correlation_heatmap(df: pd.DataFrame) -> str:
    cols = ["AT", "V", "AP", "RH", "PE"]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "custom", [C_ACCENT2, C_SURFACE, C_ACCENT]
    )
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right")
    ax.set_yticklabels(cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(
                j,
                i,
                f"{corr.values[i, j]:.2f}",
                ha="center",
                va="center",
                color=C_TEXT if abs(corr.values[i, j]) < 0.6 else C_BG,
                fontsize=9,
            )
    ax.set_title("Matriz de correlação (Pearson)", color=C_TEXT, pad=12)
    fig.colorbar(im, ax=ax, shrink=0.72, label="ρ")
    fig.tight_layout()
    return _fig_to_data_uri(fig)


def plot_distributions(df: pd.DataFrame) -> str:
    cols = ["AT", "V", "AP", "RH", "PE"]
    fig = plt.figure(figsize=(10, 6))
    gs = GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)
    colors = [C_ACCENT, C_ACCENT2, C_PINK, C_WARN, "#38bdf8"]
    for idx, c in enumerate(cols):
        ax = fig.add_subplot(gs[idx // 3, idx % 3])
        ax.hist(df[c], bins=40, color=colors[idx], alpha=0.85, edgecolor=C_BORDER, linewidth=0.5)
        ax.set_title(FEATURE_NAMES_PT[c], fontsize=10, color=C_TEXT)
        ax.set_ylabel("Frequência")
        ax.grid(True, axis="y", linestyle="--", linewidth=0.5)
    fig.suptitle(
        "Distribuição das variáveis (9600+ leituras horárias)",
        fontsize=13,
        color=C_TEXT,
        fontweight="600",
    )
    return _fig_to_data_uri(fig)


def plot_scatter_pe_vs_at(df: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(6.8, 5))
    sc = ax.scatter(
        df["AT"],
        df["PE"],
        c=df["V"],
        cmap="viridis",
        alpha=0.35,
        s=8,
        edgecolors="none",
    )
    cb = fig.colorbar(sc, ax=ax, shrink=0.8)
    cb.set_label("Vácuo V", color=C_MUTED)
    ax.set_xlabel("Temperatura AT (°C)")
    ax.set_ylabel("Produção PE (MW)")
    ax.set_title("PE × temperatura (cor = vácuo)")
    plt.tight_layout()
    return _fig_to_data_uri(fig)


def plot_model_comparison(names: list[str], rmses: list[float], best: str) -> str:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(len(names))
    bars = ax.bar(
        x,
        rmses,
        color=[C_ACCENT if n == best else C_BORDER for n in names],
        edgecolor=C_ACCENT2,
        linewidth=0.8,
        alpha=0.92,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=0)
    ax.set_ylabel("RMSE médio na CV (MW)")
    ax.set_title("Comparação na validação cruzada (menor é melhor)")
    for b, v in zip(bars, rmses):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05, f"{v:.2f}", ha="center", fontsize=9, color=C_TEXT)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5)
    plt.tight_layout()
    return _fig_to_data_uri(fig)


def plot_pred_vs_true(y_test: np.ndarray, y_pred: np.ndarray) -> str:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, y_pred, alpha=0.35, s=12, color=C_ACCENT, edgecolors="none")
    lo, hi = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], "--", color=C_WARN, linewidth=1.5, label="y = x")
    ax.set_xlabel("PE real (MW)")
    ax.set_ylabel("PE previsto (MW)")
    ax.set_title("Teste: previsto vs real")
    ax.legend(framealpha=0.2)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", linewidth=0.5)
    plt.tight_layout()
    return _fig_to_data_uri(fig)


def plot_residuals(y_test: np.ndarray, y_pred: np.ndarray) -> str:
    res = y_pred - y_test
    fig, ax = plt.subplots(figsize=(6.8, 4))
    ax.hist(res, bins=45, color=C_ACCENT2, alpha=0.85, edgecolor=C_BORDER, linewidth=0.5)
    ax.axvline(0, color=C_WARN, linestyle="--", linewidth=1.2)
    ax.set_xlabel("Erro (previsto − real), MW")
    ax.set_ylabel("Frequência")
    ax.set_title("Distribuição dos resíduos no conjunto de teste")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5)
    plt.tight_layout()
    return _fig_to_data_uri(fig)


def plot_feature_importance(names: list[str], values: list[float]) -> str:
    order = np.argsort(values)[::-1]
    names = [names[i] for i in order]
    values = [values[i] for i in order]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    cols_bar = [C_ACCENT, C_ACCENT2, C_PINK, C_WARN][: len(names)]
    ax.barh(names[::-1], values[::-1], color=cols_bar[::-1], edgecolor=C_BORDER)
    ax.set_xlabel("Importância")
    ax.set_title("Importância dos recursos no modelo final")
    ax.grid(True, axis="x", linestyle="--", linewidth=0.5)
    plt.tight_layout()
    return _fig_to_data_uri(fig)


def df_to_html_table(df: pd.DataFrame, float_fmt: str = "{:.4f}") -> str:
    headers = "".join(f"<th>{html_lib.escape(str(c))}</th>" for c in df.columns)
    rows = []
    for _, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append(float_fmt.format(float(v)))
            elif isinstance(v, (int, np.integer)):
                cells.append(str(int(v)))
            else:
                cells.append(html_lib.escape(str(v)))
        rows.append("<tr>" + "".join(f"<td class='wrap'>{c}</td>" for c in cells) + "</tr>")
    return f"<table class='data'><thead><tr>{headers}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def run_modeling(df: pd.DataFrame):
    X = df[["AT", "V", "AP", "RH"]]
    y = df["PE"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    numeric = ["AT", "V", "AP", "RH"]
    pre = ColumnTransformer([("scale", StandardScaler(), numeric)], remainder="drop")
    candidates: list[tuple[str, Pipeline, dict]] = [
        (
            "Ridge",
            Pipeline([("prep", pre), ("model", Ridge())]),
            {"model__alpha": np.logspace(-3, 3, 13)},
        ),
        (
            "Random Forest",
            Pipeline(
                [
                    ("prep", pre),
                    (
                        "model",
                        RandomForestRegressor(
                            random_state=42, n_jobs=N_JOBS, max_samples=0.8
                        ),
                    ),
                ]
            ),
            {
                "model__n_estimators": [150],
                "model__max_depth": [None, 15],
                "model__min_samples_leaf": [1, 4],
            },
        ),
        (
            "Gradient Boosting",
            Pipeline(
                [
                    ("prep", pre),
                    ("model", GradientBoostingRegressor(random_state=42)),
                ]
            ),
            {
                "model__n_estimators": [150],
                "model__learning_rate": [0.05, 0.1],
                "model__max_depth": [2, 3],
            },
        ),
    ]
    cv_rows = []
    searches = []
    for name, pipe, grid in candidates:
        search = GridSearchCV(
            pipe,
            grid,
            scoring="neg_root_mean_squared_error",
            cv=5,
            n_jobs=N_JOBS,
            refit=True,
        )
        search.fit(X_train, y_train)
        mean_rmse = float(-search.best_score_)
        def _fmt(p):
            if isinstance(p, (np.integer, np.floating)):
                return float(p)
            return p

        bp = {k: _fmt(v) for k, v in search.best_params_.items()}
        cv_rows.append({"Modelo": name, "RMSE CV (MW)": mean_rmse, "Melhores hiperparâmetros": str(bp)})
        searches.append((name, mean_rmse, search))

    best_name, _, best_search = min(searches, key=lambda t: t[1])
    final_model = best_search.best_estimator_
    y_pred = final_model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae = float(mean_absolute_error(y_test, y_pred))
    r2 = float(r2_score(y_test, y_pred))

    step_model = final_model.named_steps["model"]
    imp_names = numeric.copy()
    imp_values: list[float]
    if hasattr(step_model, "feature_importances_"):
        imp_values = [float(x) for x in step_model.feature_importances_]
    else:
        coef = np.abs(step_model.coef_.ravel())
        imp_values = (coef / coef.sum()).tolist()

    demo = X_test.iloc[:12].copy()
    demo["PE_real"] = y_test[:12]
    demo["PE_previsto"] = np.round(y_pred[:12], 2)
    demo["erro_MW"] = np.round(demo["PE_previsto"] - demo["PE_real"], 2)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": y_pred,
        "cv_rows": cv_rows,
        "best_name": best_name,
        "rmse_test": rmse,
        "mae_test": mae,
        "r2_test": r2,
        "final_model": final_model,
        "imp_names": imp_names,
        "imp_values": imp_values,
        "demo_df": demo,
    }


def build_html(df: pd.DataFrame, model_out: dict, images: dict[str, str]) -> str:
    desc = df.describe().T[["count", "mean", "std", "min", "max"]]
    desc_html = df_to_html_table(desc.reset_index().rename(columns={"index": "Variável"}))

    corr_pe = df[["AT", "V", "AP", "RH"]].corrwith(df["PE"]).sort_values(key=abs, ascending=False)
    corr_rows = pd.DataFrame({"Variável": corr_pe.index, "Correlação com PE": corr_pe.values})
    corr_html = df_to_html_table(corr_rows, float_fmt="{:.3f}")

    cv_simple = pd.DataFrame(model_out["cv_rows"])
    cv_html = df_to_html_table(cv_simple, float_fmt="{:.4f}")

    demo_html = df_to_html_table(model_out["demo_df"], float_fmt="{:.2f}")

    imp_df = pd.DataFrame(
        {"Variável": model_out["imp_names"], "Descrição": [FEATURE_NAMES_PT[v] for v in model_out["imp_names"]], "Importância": model_out["imp_values"]}
    ).sort_values("Importância", ascending=False)
    imp_html = df_to_html_table(imp_df[["Variável", "Importância"]], float_fmt="{:.4f}")

    css = """
    :root{--bg:#0b0f14;--surface:#121824;--card:#161d2a;--border:#2a3548;--text:#e8edf4;--muted:#8b9cb3;--accent:#2dd4bf;--accent2:#a78bfa;--warn:#fbbf24;}
    *{box-sizing:border-box;margin:0;padding:0}
    body{font-family:'DM Sans','Segoe UI',system-ui,-apple-system,sans-serif;background:var(--bg);color:var(--text);line-height:1.65;font-size:15px;}
    .wrap{max-width:920px;margin:0 auto;padding:0 1.25rem 4rem}
    header.hero{background:linear-gradient(135deg,#0f172a 0%,#1e1b4b 45%,#0f172a 100%);border-bottom:1px solid var(--border);padding:2.6rem 0 2.2rem;margin-bottom:2rem}
    header.hero .wrap{max-width:920px}
    h1{font-size:clamp(1.55rem,3vw,2rem);font-weight:700;letter-spacing:-.02em;background:linear-gradient(90deg,var(--accent),var(--accent2));-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text}
    .subtitle{color:var(--muted);margin-top:.5rem;font-size:1rem;max-width:38em}
    .tag{display:inline-block;margin-top:1rem;padding:.35rem .75rem;border-radius:999px;background:rgba(45,212,191,.12);color:var(--accent);font-size:.8rem;border:1px solid rgba(45,212,191,.35)}
    nav.toc{position:sticky;top:0;z-index:20;background:rgba(11,15,20,.88);backdrop-filter:blur(10px);border-bottom:1px solid var(--border);padding:.65rem 0}
    nav.toc a{color:var(--muted);text-decoration:none;margin-right:1.25rem;font-size:.88rem}
    nav.toc a:hover{color:var(--accent)}
    section{margin-bottom:2.75rem}
    h2{font-size:1.2rem;color:var(--text);margin-bottom:.85rem;padding-bottom:.45rem;border-bottom:1px solid var(--border);display:flex;align-items:center;gap:.5rem}
    h2 span.num{display:inline-flex;align-items:center;justify-content:center;width:1.65rem;height:1.65rem;border-radius:8px;background:linear-gradient(135deg,var(--accent),#0d9488);color:#042f2e;font-size:.75rem;font-weight:700}
    p{margin:.75rem 0;color:var(--text)}
    .lead{font-size:1.05rem;color:var(--muted)}
    .card{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:1.15rem 1.25rem;margin:1rem 0}
    .grid2{display:grid;grid-template-columns:1fr 1fr;gap:1rem}@media(max-width:720px){.grid2{grid-template-columns:1fr}}
    figure{margin:1.1rem 0;border-radius:14px;overflow:hidden;border:1px solid var(--border);background:var(--surface)}
    figure img{width:100%;height:auto;display:block}
    figcaption{font-size:.82rem;color:var(--muted);padding:.65rem 1rem;background:var(--card)}
    table.data{width:100%;border-collapse:collapse;font-size:.88rem;margin:1rem 0}
    table.data th,table.data td{padding:.55rem .65rem;border:1px solid var(--border);text-align:left}
    table.data td.wrap{max-width:22rem;word-break:break-word;font-size:.82rem}
    table.data th{background:var(--surface);color:var(--accent);font-weight:600}
    table.data tr:nth-child(even) td{background:rgba(22,29,42,.5)}
    .metrics{display:flex;flex-wrap:wrap;gap:1rem;margin:1rem 0}
    .metric{flex:1;min-width:130px;background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:1rem}
    .metric strong{display:block;font-size:1.45rem;color:var(--accent);font-variant-numeric:tabular-nums}
    .metric span{color:var(--muted);font-size:.8rem}
    .highlight{border-left:3px solid var(--accent2);padding-left:1rem;margin:1rem 0;color:var(--muted)}
    footer{margin-top:3rem;padding-top:1.5rem;border-top:1px solid var(--border);font-size:.82rem;color:var(--muted)}
    ul{margin:.5rem 0 0 1.25rem;color:var(--muted)}
    """

    story = f"""
    <p class="lead">Este relatório conta o caminho completo — dos dados brutos à decisão de qual modelo usar — 
    para prever a <strong>produção horária de energia</strong> (<code>PE</code>, em MW) de uma 
    <strong>usina de ciclo combinado</strong>, a partir de quatro leituras ambientais típicas de operação.</p>
    <p>Não é necessário ser cientista de dados para acompanhar: cada gráfico e cada número aqui responde a uma pergunta simples 
    do tipo “o que os dados mostram?” ou “o modelo acerta na ordem de grandeza esperada?”.</p>
    """

    eda_story = f"""
    <p>Começamos por entender os <strong>{len(df):,}</strong> registros (uma linha ≈ uma média horária). 
    A tabela abaixo resume <em>média</em>, <em> dispersão</em> (<code>std</code>) e <em>faixas</em> — o mesmo tipo de resumo que aparece em qualquer análise exploratória (EDA) séria.</p>
    <div class="card">{desc_html}</div>
    <p>Em seguida, olhamos <strong>como cada variável se relaciona com a produção</strong> <code>PE</code>. 
    Em problemas de usina, costuma aparecer correlação forte com temperatura e com variáveis ligadas ao condensador — 
    o que veremos nos números e nos gráficos.</p>
    <div class="card">{corr_html}</div>
    """

    methods = """
    <p><strong>Tipo de problema:</strong> regressão supervisionada — queremos um número contínuo (MW), não uma categoria.</p>
    <p><strong>Métrica principal:</strong> <abbr title="Root Mean Squared Error">RMSE</abbr> em MW (penaliza erros grandes; mesma unidade do alvo). 
    Complementamos com MAE e R² para leitura intuitiva.</p>
    <p><strong>Partição:</strong> 80% treino / 20% teste, com sorteio fixo (<code>random_state=42</code>) para reprodutibilidade. 
    O conjunto de <em>teste</em> só entra no final — é o “exame surpresa” para o modelo já escolhido.</p>
    <p><strong>Validação para comparar modelos:</strong> validação cruzada 5-fold <em>somente no treino</em>, com busca em grade de hiperparâmetros. 
    O modelo vencedor é o de menor RMSE médio na CV.</p>
    """

    conclusions = f"""
    <p>O modelo escolhido pela validação foi <strong>{html_lib.escape(model_out['best_name'])}</strong>. 
    No teste, obtivemos <strong>RMSE = {model_out['rmse_test']:.2f} MW</strong>, 
    <strong>MAE = {model_out['mae_test']:.2f} MW</strong> e <strong>R² = {model_out['r2_test']:.4f}</strong> — 
    ou seja, erros típicos da ordem de poucos megawatts e uma fração muito alta da variabilidade de <code>PE</code> explicada pelos quatro sensores.</p>
    <p class="highlight">Em linguagem de operação: o modelo aprende principalmente o “estado térmico/ambiente” resumido por AT, V, AP e RH 
    e traduz isso em potência esperada, com desempenho compatível com o que a literatura do próprio dataset reporta.</p>
    <p>As importâncias abaixo reforçam a narrativa física: variáveis ligadas a temperatura e vácuo costumam dominar; pressão e umidade refinam o ajuste.</p>
    <div class="card">{imp_html}</div>
    <p>A tabela de amostras mostra previsões lado a lado com valores reais — útil para auditoria rápida caso a caso.</p>
    <div class="card">{demo_html}</div>
    <figure><img src="{images['importance']}" alt="Importância"/><figcaption>Contribuição relativa de cada sensor no modelo escolhido.</figcaption></figure>
    """

    doc = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Relatório — Previsão de PE (Ciclo Combinado)</title>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin/>
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400&amp;display=swap" rel="stylesheet"/>
<style>{css}</style>
</head>
<body>
<header class="hero"><div class="wrap">
<h1>Previsão de potência em usina de ciclo combinado</h1>
<p class="subtitle">Relatório executivo com EDA, modelagem e conclusões — dados horários (CCPP).</p>
<span class="tag">Regressão · scikit-learn · relatório gerado automaticamente</span>
</div></header>
<nav class="toc"><div class="wrap">
<a href="#intro">Introdução</a>
<a href="#eda">EDA</a>
<a href="#metodo">Metodologia</a>
<a href="#resultados">Resultados</a>
<a href="#final">Modelo final</a>
<a href="#conclusoes">Conclusões</a>
</div></nav>
<div class="wrap">
<section id="intro">
<h2><span class="num">0</span> Introdução</h2>
{story}
</section>
<section id="eda">
<h2><span class="num">1</span> Análise exploratória (EDA)</h2>
{eda_story}
<div class="grid2">
<figure><img src="{images['dist']}" alt="Histogramas"/><figcaption>Forma das distribuições: detecta assimetrias e outliers visuais.</figcaption></figure>
<figure><img src="{images['heatmap']}" alt="Correlação"/><figcaption>Correlações entre sensores e PE — guia para expectativas do modelo.</figcaption></figure>
</div>
<figure><img src="{images['scatter']}" alt="PE vs AT"/><figcaption>Relação entre temperatura e produção; cores indicam vácuo (condensação).</figcaption></figure>
</section>
<section id="metodo">
<h2><span class="num">2</span> Metodologia</h2>
<div class="card">{methods}</div>
</section>
<section id="resultados">
<h2><span class="num">3</span> Comparação de modelos (validação)</h2>
<p>Três famílias de modelos foram treinadas com a mesma preparação (padronização das entradas): Ridge, Random Forest e Gradient Boosting. 
Cada uma teve hiperparâmetros afinados por grade na CV.</p>
<div class="card">{cv_html}</div>
<figure><img src="{images['bars']}" alt="Comparação RMSE"/><figcaption>RMSE médio na validação cruzada — menor barra indica melhor capacidade de generalização estimada.</figcaption></figure>
</section>
<section id="final">
<h2><span class="num">4</span> Modelo final e teste honesto</h2>
<p>O modelo com melhor desempenho na CV foi reajustado em todo o treino e avaliado no holdout de 20% reservado no início.</p>
<div class="metrics">
<div class="metric"><strong>{model_out['rmse_test']:.2f}</strong><span>RMSE teste (MW)</span></div>
<div class="metric"><strong>{model_out['mae_test']:.2f}</strong><span>MAE teste (MW)</span></div>
<div class="metric"><strong>{model_out['r2_test']:.4f}</strong><span>R² teste</span></div>
</div>
<div class="grid2">
<figure><img src="{images['pred']}" alt="Previsto vs real"/><figcaption>Pontos ao longo da diagonal indicam previsões próximas da realidade.</figcaption></figure>
<figure><img src="{images['resid']}" alt="Resíduos"/><figcaption>Resíduos centrados perto de zero sugerem pouco viés sistemático.</figcaption></figure>
</div>
</section>
<section id="conclusoes">
<h2><span class="num">5</span> Conclusões</h2>
{conclusions}
</section>
<footer>
<p><strong>Fonte dos dados:</strong> Pınar Tüfekci et al.; Heysem Kaya et al. (Combined Cycle Power Plant dataset).</p>
<p>Gerado por <code>src/gerar_relatorio_ccpp.py</code> — abra este arquivo em qualquer navegador.</p>
</footer>
</div>
</body>
</html>"""
    return doc


def main() -> None:
    _mpl_dark_style()
    df = load_data(DATA_PATH)
    model_out = run_modeling(df)

    names = [r["Modelo"] for r in model_out["cv_rows"]]
    rmses = [r["RMSE CV (MW)"] for r in model_out["cv_rows"]]
    images = {
        "heatmap": plot_correlation_heatmap(df),
        "dist": plot_distributions(df),
        "scatter": plot_scatter_pe_vs_at(df),
        "bars": plot_model_comparison(names, rmses, model_out["best_name"]),
        "pred": plot_pred_vs_true(model_out["y_test"], model_out["y_pred"]),
        "resid": plot_residuals(model_out["y_test"], model_out["y_pred"]),
        "importance": plot_feature_importance(model_out["imp_names"], model_out["imp_values"]),
    }

    html = build_html(df, model_out, images)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Relatório salvo em: {OUT_HTML}")


if __name__ == "__main__":
    main()
