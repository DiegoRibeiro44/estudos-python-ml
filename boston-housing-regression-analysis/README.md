# Boston Housing Regression Analysis

Análise exploratória e regressão sobre a base **Boston Housing**, com foco em correlações e comparação entre modelos baseados em distância (k-NN) e regressões linear, polinomial e regularizadas.

## Problema resolvido

Entender a relação entre atributos socioeconômicos e o valor-alvo dos imóveis, além de comparar estratégias de modelagem.

## Abordagem

- leitura do dataset em Excel;
- diagramas de dispersão e correlação de Pearson entre cada atributo e o alvo;
- divisão treino (306) / teste (200);
- avaliação de k-NN com e sem escala;
- regressão linear com e sem normalização;
- regressão polinomial de graus 1 a 4;
- regressão polinomial de grau 3 com regularização Ridge (L2) e Lasso (L1);
- regressão polinomial de grau 2 treinada com `SGDRegressor` (regularização L2).

## Stack

- Python 3.10+
- pandas, numpy, matplotlib, scipy, scikit-learn (1.7 ou superior), openpyxl

## Estrutura

```text
boston-housing-regression-analysis/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── raw/
│       └── boston_housing.xlsx    # base incluída (versionada)
├── outputs/
└── src/
    └── boston_housing_regression_analysis.py
```

## Dados

A base (`data/raw/boston_housing.xlsx`) acompanha o projeto e é versionada — não é preciso baixar nada. O caminho é resolvido de forma relativa via `Path(__file__)`.

## Como executar

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS
pip install -r requirements.txt
python src/boston_housing_regression_analysis.py
```

## Resultado esperado

O script exibe os diagramas de dispersão (via `plt.show()`; feche as janelas para a execução continuar) e imprime as correlações por atributo e as tabelas de RMSE de cada modelo. Melhores resultados no conjunto de teste:

| Modelo | RMSE (teste) |
|--------|-------------:|
| k-NN sem escala (`k=3`) | 5,9883 |
| k-NN com escala (`k=1`) | 4,6941 |
| Regressão linear (com ou sem escala) | 5,0739 |
| Polinomial de grau 2, sem regularização | 4,1688 |
| Polinomial de grau 3 + Ridge (`alpha=50`) | 3,6518 |
| Polinomial de grau 3 + Lasso (`alpha=0,098`) | 3,7010 |
| Polinomial de grau 2 com SGD | 4,2431 |

## Limitações

- `k` e `alpha` são comparados diretamente no conjunto de teste, sem validação cruzada; os melhores valores acima tendem a ser otimistas.
- Na regressão polinomial sem regularização, a partir do grau 3 há mais termos (560) do que amostras de treino (306): o erro de treino é zero e o RMSE de teste chega a cerca de 110, um caso extremo de *overfitting*.

## Licença

Código sob a [licença MIT](LICENSE). Dados, enunciados e outros materiais de terceiros seguem os termos de origem.
