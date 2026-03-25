"""
Modelagem: previsão de PE (produção líquida de energia, MW) — usina de ciclo combinado.
Dados: data/CCPP_data.csv (AT≈temperatura, V=vácuo, AP=pressão, RH=umidade, PE=alvo).
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

# Em ambientes restritos use 1; localmente: export SKLEARN_N_JOBS=-1
N_JOBS = int(os.environ.get("SKLEARN_N_JOBS", "1"))

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "CCPP_data.csv"

FEATURE_NAMES_PT = {
    "AT": "Temperatura ambiente (°C)",
    "V": "Vácuo de exaustão (cm Hg)",
    "AP": "Pressão ambiente (mb)",
    "RH": "Umidade relativa (%)",
}


def load_data(path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(path)
    expected = {"AT", "V", "AP", "RH", "PE"}
    if set(df.columns) != expected:
        raise ValueError(f"Colunas esperadas {expected}, obtidas {set(df.columns)}")
    X = df[["AT", "V", "AP", "RH"]]
    y = df["PE"].to_numpy()
    return X, y


def main() -> None:
    print("=" * 72)
    print("1. Tipo de problema e métrica")
    print("=" * 72)
    print(
        "Problema: REGRESSÃO (alvo contínuo PE em MW).\n"
        "Métrica principal de avaliação: RMSE (raiz do erro quadrático médio) em MW — "
        "penaliza erros grandes e tem a mesma unidade do alvo.\n"
        "Métricas complementares: MAE (erro médio absoluto) e R² (coef. de determinação)."
    )

    X, y = load_data(DATA_PATH)
    print(f"\nAmostras: {len(y)} | Recursos: {list(X.columns)}")

    print("\n" + "=" * 72)
    print("2. Recursos e algoritmos considerados")
    print("=" * 72)
    print("Recursos (4 variáveis ambientais médias por hora):")
    for c, desc in FEATURE_NAMES_PT.items():
        print(f"  • {c}: {desc}")
    print(
        "\nAlgoritmos candidatos:\n"
        "  • Ridge — regressão linear regularizada L2 (baseline forte com escala).\n"
        "  • Random Forest — ensemble de árvores, captura não-linearidades.\n"
        "  • Gradient Boosting — boosting em árvores, costuma ter ótimo desempenho em regressão tabular."
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print("\n" + "=" * 72)
    print("3. Partição dos dados e validação")
    print("=" * 72)
    print(
        f"Holdout de teste: 20% ({len(y_test)} amostras), apenas para o modelo final.\n"
        f"Treino: {len(y_train)} amostras.\n"
        "Validação para escolher o modelo: validação cruzada 5-fold APENAS no treino "
        "(GridSearchCV com métrica RMSE negada; quanto maior o score, melhor)."
    )

    numeric = ["AT", "V", "AP", "RH"]
    pre = ColumnTransformer(
        [("scale", StandardScaler(), numeric)],
        remainder="drop",
    )

    candidates: list[tuple[str, Pipeline, dict]] = [
        (
            "Ridge",
            Pipeline([("prep", pre), ("model", Ridge())]),
            {"model__alpha": np.logspace(-3, 3, 13)},
        ),
        (
            "RandomForest",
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
            "GradientBoosting",
            Pipeline(
                [
                    ("prep", pre),
                    (
                        "model",
                        GradientBoostingRegressor(random_state=42),
                    ),
                ]
            ),
            {
                "model__n_estimators": [150],
                "model__learning_rate": [0.05, 0.1],
                "model__max_depth": [2, 3],
            },
        ),
    ]

    print("\n" + "=" * 72)
    print("4. Comparação de modelos (CV 5-fold no treino)")
    print("=" * 72)

    cv_results: list[tuple[str, float, object]] = []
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
        mean_rmse = -search.best_score_
        cv_results.append((name, mean_rmse, search))
        def _fmt(p):
            if isinstance(p, (np.integer, np.floating)):
                return float(p)
            return p

        bp = {k: _fmt(v) for k, v in search.best_params_.items()}
        print(f"{name:18} CV RMSE médio (5-fold): {mean_rmse:.4f} MW | melhores params: {bp}")

    best_name, _, best_search = min(cv_results, key=lambda t: t[1])
    final_model = best_search.best_estimator_

    print(f"\nModelo escolhido (menor RMSE na CV): {best_name}")

    print("\n" + "=" * 72)
    print("5. Desempenho no conjunto de TESTE (holdout)")
    print("=" * 72)
    y_pred = final_model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae = float(mean_absolute_error(y_test, y_pred))
    r2 = float(r2_score(y_test, y_pred))
    print(f"RMSE: {rmse:.4f} MW\nMAE:  {mae:.4f} MW\nR²:   {r2:.4f}")

    # Demonstração rápida: poucas previsões vs real
    print("\n" + "=" * 72)
    print("6. Demonstração rápida (10 primeiras linhas do teste)")
    print("=" * 72)
    demo = X_test.iloc[:10].copy()
    demo["PE_real"] = y_test[:10]
    demo["PE_previsto"] = np.round(y_pred[:10], 2)
    demo["erro"] = np.round(demo["PE_previsto"] - demo["PE_real"], 2)
    with pd.option_context("display.max_columns", None, "display.width", 120):
        print(demo.to_string())

    # Análise do modelo final
    print("\n" + "=" * 72)
    print("7. Análise do modelo final")
    print("=" * 72)
    step_model = final_model.named_steps["model"]
    if hasattr(step_model, "feature_importances_"):
        imp = step_model.feature_importances_
        order = np.argsort(imp)[::-1]
        print("Importância de recursos (quanto cada variável contribui no modelo de árvore):")
        for i in order:
            print(f"  {numeric[i]:4} ({FEATURE_NAMES_PT[numeric[i]][:40]}…): {imp[i]:.4f}")
    else:
        coef = step_model.coef_.ravel()
        order = np.argsort(np.abs(coef))[::-1]
        print("Coeficientes Ridge (após StandardScaler no pipeline — interpretação em escala padronizada):")
        for i in order:
            print(f"  {numeric[i]:4}: {coef[i]:+.4f}")

    print(
        "\nInterpretação resumida:\n"
        "- A temperatura ambiente (AT) costuma ser um dos fatores mais relevantes: "
        "maior temperatura tende a reduzir eficiência térmica e a saída de potência.\n"
        "- O vácuo (V) reflete a performance do condensador;\n"
        "- Pressão (AP) e umidade (RH) completam o estado ambiental que condiciona o ciclo.\n"
        "- RMSE no teste indica o erro típico 'grande' em MW; MAE é o erro mediano típico em valor absoluto."
    )


if __name__ == "__main__":
    main()
