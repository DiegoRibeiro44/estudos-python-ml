# Análise Boston Housing

Análise exploratória e modelagem preditiva com a base **Boston Housing**, em notebook.

## Problema resolvido

Explorar relações entre atributos de imóveis e estimar valores com uma abordagem básica de regressão linear.

## Abordagem

- carga da base de exemplo Boston Housing;
- exploração inicial com `pandas`, `seaborn` e `matplotlib`;
- geração de relatório automático (`ydata-profiling`);
- separação treino/teste;
- treinamento de regressão linear e avaliação do erro de previsão.

## Stack

- Python **3.10 ou 3.11**
- Jupyter Notebook
- pandas
- seaborn
- numpy
- scikit-learn (**1.1.3**)
- ydata-profiling

## Compatibilidade e dados

A base vem embutida via `sklearn.datasets.load_boston` — **não há arquivo externo para baixar**.
Atenção: `load_boston` foi **removido no scikit-learn ≥ 1.2**. Por isso o `requirements.txt`
fixa `scikit-learn==1.1.3`, junto com versões de `numpy`, `pandas` e `matplotlib` compatíveis com ele.

Por causa dessas versões, use **Python 3.10 ou 3.11** (o notebook foi executado por completo nas duas).
No Python 3.12 ou mais novo a instalação falha, porque não há pacotes prontos dessas versões.

O `pandas-profiling` foi renomeado para `ydata-profiling`, que é o pacote usado aqui. O notebook grava o
relatório em `notebooks/aula1.html` (cerca de 12 MB).

## Como executar

```bash
# 1. ambiente virtual
python3.11 -m venv .venv        # no Windows: py -3.11 -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS

# 2. dependências (as versões fixadas são importantes)
pip install -r requirements.txt

# 3. abra o notebook
jupyter notebook notebooks/analise-boston-housing.ipynb
```

Execute as células em ordem.

## Resultado esperado

Tabelas exploratórias, relatório automatizado da base e comparação entre valores reais e previstos pelo modelo.
