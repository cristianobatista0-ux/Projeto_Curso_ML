# Previsão de potência — usina de ciclo combinado (CCPP)

Projeto em **Python** para o curso de Machine Learning: construir modelos que estimam a **produção líquida de energia elétrica por hora** (variável **PE**, em megawatts) a partir de leituras ambientais médias horárias de uma usina de **ciclo combinado** (turbinas a gás, vapor, recuperação de calor).

## O problema

Cada linha do conjunto de dados representa uma **média horária** de sensores. O objetivo é **regressão supervisionada**: aprender uma função que mapeia quatro atributos para a potência **PE**.

| Coluna | Significado |
|--------|-------------|
| **AT** | Temperatura ambiente (°C) |
| **V** | Vácuo de exaustão (cm Hg) |
| **AP** | Pressão ambiente (mb) |
| **RH** | Umidade relativa (%) |
| **PE** | Produção líquida (MW) — **alvo a prever** |

O arquivo utilizado é o dataset público **Combined Cycle Power Plant** (≈ 9,5 mil registros), citado em trabalhos de Tüfekci, Kaya et al. (referências no relatório HTML e abaixo).

## Estrutura do repositório

```
Projeto_Curso_ML/
├── README.md                 # Este arquivo
├── requirements.txt          # Dependências Python
├── .gitignore
├── data/
│   └── CCPP_data.csv         # Dados brutos (não alterar sem backup)
├── src/
│   ├── modelagem_ccpp.py     # Pipeline: split, CV, modelos, métricas (saída no terminal)
│   └── gerar_relatorio_ccpp.py  # EDA + modelagem + exporta relatório HTML
└── reports/
    └── relatorio_ccpp.html   # Gerado ao rodar gerar_relatorio_ccpp.py (pode não existir até a 1ª execução)
```

## Dependências

- **Python** 3.10 ou superior (testado em 3.11+)
- Pacotes listados em `requirements.txt`:
  - `numpy`, `pandas`, `scikit-learn`, `matplotlib`

## Instalação e uso

Na **raiz** do projeto (pasta que contém `README.md`):

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Modelagem no terminal

Treina, compara modelos (validação cruzada) e imprime métricas no console:

```bash
python3 src/modelagem_ccpp.py
```

Opcional — paralelizar busca de hiperparâmetros no seu computador:

```bash
export SKLEARN_N_JOBS=-1    # Windows (PowerShell): $env:SKLEARN_N_JOBS="-1"
python3 src/modelagem_ccpp.py
```

### Relatório HTML (EDA + narrativa + gráficos)

Gera um único arquivo em **`reports/relatorio_ccpp.html`** (adequado para abrir no navegador ou anexar em entrega):

```bash
python3 src/gerar_relatorio_ccpp.py
```

A primeira execução pode levar cerca de **1 minuto** (treino + grade de hiperparâmetros + figuras).

## Metodologia (resumo)

- **Problema:** regressão (alvo contínuo).  
- **Métrica principal:** RMSE em MW; **MAE** e **R²** como apoio.  
- **Dados:** holdout **80% treino / 20% teste**; comparação de modelos com **validação cruzada 5-fold** só no treino.  
- **Modelos comparados (ex.):** Ridge, Random Forest, Gradient Boosting — o melhor na CV é refeito no treino completo e avaliado no teste.

Detalhes, tabelas e gráficos estão no relatório em `reports/`.

## Fontes bibliográficas (dataset)

- Pınar Tüfekci, *Prediction of full load electrical power output of a base load operated combined cycle power plant using machine learning methods*, International Journal of Electrical Power & Energy Systems, Volume 60, September 2014, Pages 126-140.
- Heysem Kaya, Pınar Tüfekci, Sadık Fikret Gürgen, *Local and Global Learning Methods for Predicting Power of a Combined Gas & Steam Turbine*, ICETCEE 2012.

## Licença dos dados

Respeite a licença e citação dos artigos ao reutilizar o dataset em trabalhos acadêmicos ou públicos.
