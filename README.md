# Estudos em Python e Machine Learning

Exercícios de análise de dados e machine learning em Python, reunidos em um só lugar. Cada pasta é independente e tem seu próprio README e `requirements.txt`.

| Pasta | Conteúdo | Python |
|---|---|---|
| [iris-exploratory-analysis](iris-exploratory-analysis/) | Análise exploratória do Iris, com gráficos 2D e 3D | 3.10+ |
| [boston-housing-regression-analysis](boston-housing-regression-analysis/) | k-NN e regressões linear, polinomial e regularizadas | 3.10+ |
| [analise-boston-housing](analise-boston-housing/) | Exploração e regressão linear em notebook | 3.10 ou 3.11 |
| [tutorial-spark-introdutorio](tutorial-spark-introdutorio/) | RDDs, contagem de palavras e estimativa de π com PySpark | 3.11+ |

## Como executar

Crie um ambiente virtual por pasta, porque as versões exigidas são diferentes:

```bash
cd iris-exploratory-analysis
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/iris_exploratory_analysis.py
```

## Licença

As pastas com um arquivo `LICENSE` têm o código sob a licença MIT. As demais trazem material didático de curso e não têm licença de reutilização.
