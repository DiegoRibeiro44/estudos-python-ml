# ==============================================================================
# EXPERIMENTO 05 - EXPLORANDO E VISUALIZANDO O CONJUNTO "BOSTON" (REGRESSÃO)
# ==============================================================================

from sklearn.preprocessing import MinMaxScaler, StandardScaler, QuantileTransformer
from sklearn.linear_model import SGDRegressor
from sklearn.linear_model import Lasso
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import math

from sklearn.metrics import mean_squared_error, r2_score

from scipy.stats import pearsonr
from pathlib import Path

# ------------------------------------------------------------------------------
# Importar conjunto de dados de planilha Excel para dataframe Pandas
# ------------------------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_DIR / "data" / "raw" / "boston_housing.xlsx"

dados = pd.read_excel(DATA_FILE)

# ------------------------------------------------------------------------------
# Descartar a primeira coluna
# ------------------------------------------------------------------------------

dados = dados.iloc[:, 1:]

# ------------------------------------------------------------------------------
# Verificar as colunas disponíveis
# ------------------------------------------------------------------------------

colunas = dados.columns

print("Colunas disponíveis:")
print(colunas)

# ------------------------------------------------------------------------------
# Plotar diagramas de dispersão entre cada atributo e o alvo
# ------------------------------------------------------------------------------

# PARA NÃO VER OS GRÁFICOS, COMENTE COM "#" AS TRÊS LINHAS ABAIXO:

for col in colunas:
    dados.plot.scatter(x=col, y='target')
plt.show()

# ------------------------------------------------------------------------------
# Listar os coeficientes de Pearson entre cada atributo e o alvo
# ------------------------------------------------------------------------------

for col in colunas:
    print('%10s = %6.3f , p-value = %.9f' % (
        col,
        pearsonr(dados[col], dados['target'])[0],
        pearsonr(dados[col], dados['target'])[1]
    )
    )

# ------------------------------------------------------------------------------
# Explorar correlações mútuas entre os atributos
# ------------------------------------------------------------------------------

atributo1 = "RM"
atributo2 = "PTRATIO"

print('%10s = %6.3f' % (
    atributo1+'_'+atributo2,
    pearsonr(dados[atributo1], dados[atributo2])[0]))

# PARA VER O GRÁFICO, RETIRE O COMENTÁRIO "#" DA LINHA ABAIXO:

# dados.plot.scatter(x=atributo1,y=atributo2)

# ------------------------------------------------------------------------------
#  Selecionar os atributos utilizados no treinamento do modelo
# ------------------------------------------------------------------------------
dados = dados[[
    'CRIM',
    'ZN',
    'INDUS',
    'CHAS',
    'NOX',
    'RM',
    'AGE',
    'DIS',
    'RAD',
    'TAX',
    'PTRATIO',
    'B',
    'LSTAT',
    'target'
]]

# ------------------------------------------------------------------------------
#  Criar os arrays numericos correspondentes aos atributos e ao alvo
# ------------------------------------------------------------------------------

X = dados.iloc[:, :-1].values
y = dados.iloc[:, -1].values
# y = dados.iloc[:, -1].values.ravel()

# ------------------------------------------------------------------------------
#  Dividir o conjunto de dados em conjunto de treinamento e conjunto de teste
# ------------------------------------------------------------------------------


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=200,
    random_state=0
)

# ------------------------------------------------------------------------------
#  Treinar um regressor kNN com o conjunto de treinamento
# ------------------------------------------------------------------------------

K = 1


modelo = KNeighborsRegressor(n_neighbors=K, weights='uniform')
modelo = modelo.fit(X_train, y_train)
y_resposta = modelo.predict(X_test)

# ------------------------------------------------------------------------------
#  Verificar a variação do erro com o parâmetro K (sem escala)
# ------------------------------------------------------------------------------

print(' ')
print(' K-NN SEM ESCALA:')
print(' ')
print('   K      Err Tre     Err Tst')
print(' ----     -------     -------')

for k in range(20, 0, -1):

    knn = KNeighborsRegressor(
        n_neighbors=k,
        weights='uniform'
    )

    knn = knn.fit(X_train, y_train)

    y_resposta_treino = knn.predict(X_train)
    y_resposta_teste = knn.predict(X_test)

    erro_treino = math.sqrt(mean_squared_error(y_train, y_resposta_treino))
    erro_teste = math.sqrt(mean_squared_error(y_test, y_resposta_teste))

    print(str('   %2d' % k) + '  ' +
          str('%10.4f' % erro_treino),
          str('%10.4f' % erro_teste)
          )

# ------------------------------------------------------------------------------
#  Verificar a variação do erro com o parâmetro K (com escala)
# ------------------------------------------------------------------------------

#
# MAE = Mean Absolute Error
#
# mae = 0
# for i in range(n):
#     mae += abs(y_resposta[i] - y_gabarito[i])
# mae/= n
#
#
# MSE = Mean Squared Error
#
# mse = 0
# for i in range(n):
#     mse += (y_resposta[i] - y_gabarito[i])**2
# mse/= n
#

# MinMaxScaler = (x[i,j] - min(x[:,j])) / (max(x[:,j]) - min(x[:,j]))

# StandardScaler = (x[i,j] - mean(x[:,j])) / std(x[:,j])


scaler = StandardScaler()
#scaler = MinMaxScaler()
scaler.fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(' ')
print(' K-NN COM ESCALA:')
print(' ')
print('   K      Erro')
print(' ----     -------')

for k in range(21, 0, -1):

    knn = KNeighborsRegressor(
        n_neighbors=k,
        weights='uniform'
    )

    knn = knn.fit(X_train_scaled, y_train)

    y_resposta = knn.predict(X_test_scaled)

    erro = math.sqrt(mean_squared_error(y_test, y_resposta))

    print(str('   %2d' % k) + '  ' +
          str('%10.4f' % erro)
          )

# ----------------------------------------------------------------------
#  Treinar um regressor linear com o conjunto de treinamento
# ------------------------------------------------------------------------------

print(' ')
print(' REGRESSOR LINEAR SEM ESCALA:')
print(' ')


modelo = LinearRegression()
modelo = modelo.fit(X_train, y_train)

y_resposta = modelo.predict(X_test)

erro = math.sqrt(mean_squared_error(y_test, y_resposta))

print(
    str('%10.4f' % erro)
)

coeficientes_sem_escala = modelo.coef_

print(' COEFICIENTES:')
print(coeficientes_sem_escala)

print(' ')
print(' REGRESSOR LINEAR COM ESCALA:')
print(' ')


modelo = LinearRegression()
modelo = modelo.fit(X_train_scaled, y_train)

y_resposta = modelo.predict(X_test_scaled)

erro = math.sqrt(mean_squared_error(y_test, y_resposta))

print(
    str('%10.4f' % erro)
)

coeficientes_com_escala = modelo.coef_
print(' COEFICIENTES:')
print(coeficientes_com_escala)


# ------------------------------------------------------------------------------
# Treinar e testar um regressor POLINOMIAL para graus de 1 a 4
# ------------------------------------------------------------------------------

print(' ')
print(' REGRESSOR POLINOMIAL DE GRAU G:')
print(' ')


print(' grau  n_atributos            RMSE IN         RMSE OUT')
print(' ----  -----------  -----------------  ---------------')

for g in range(1, 5):

    pf = PolynomialFeatures(degree=g)

    pf = pf.fit(X_train)
    X_train_poly = pf.transform(X_train)
    X_test_poly = pf.transform(X_test)

    # tolerância menor que a padrão (1.E-6), que no scikit-learn >= 1.9 descarta
    # parte dos termos polinomiais e altera o resultado conforme a versão
    regressor_linear = LinearRegression(tol=1.E-15)

    regressor_linear = regressor_linear.fit(X_train_poly, y_train)

    y_resposta_treino = regressor_linear.predict(X_train_poly)
    y_resposta_teste = regressor_linear.predict(X_test_poly)

    mse_in = mean_squared_error(y_train, y_resposta_treino)
    rmse_in = math.sqrt(mse_in)
    mse_out = mean_squared_error(y_test, y_resposta_teste)
    rmse_out = math.sqrt(mse_out)

    print(' %4d  %10d  %17.4f  %17.4f' % (g, X_train_poly.shape[1], rmse_in, rmse_out))

# ------------------------------------------------------------------------------
# Treinar e testar um regressor RIDGE para graus de 1 a 5
# ------------------------------------------------------------------------------

print(' ')
print(' REGRESSOR POLINOMIAL DE GRAU K COM REGULARIZACAO RIDGE (L2):')
print(' ')


print('      ALPHA   NA  DENTRO da amostra  FORA da amostra')
print(' ----------  ---  -----------------  ---------------')

# for a in range(32,128,4):
# for a in [500, 600, 700, 800, 900, 1000, 1200, 1400, 1600, 1800, 2000]:

# for a in [0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000]:
# for a in [10, 20, 50, 100, 200, 500, 1000]:
# for a in [20, 30, 40, 50, 60, 70, 80, 90, 100]:
for a in [40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60]:  # 50 --> 3.6518

    # for a in [0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000]:
    # for a in [100, 200, 500, 1000, 2000, 5000, 10000]:
    # for a in [500, 600, 700, 800, 900, 1000, 1200, 1400, 1600, 1800, 2000]:

    pf = PolynomialFeatures(degree=3)

    pf = pf.fit(X_train)
    X_train_poly = pf.transform(X_train_scaled)
    X_test_poly = pf.transform(X_test_scaled)

    modelo = Ridge(alpha=a)

    modelo = modelo.fit(X_train_poly, y_train)

    y_resposta_treino = modelo.predict(X_train_poly)
    y_resposta_teste = modelo.predict(X_test_poly)

    mse_in = mean_squared_error(y_train, y_resposta_treino)
    rmse_in = math.sqrt(mse_in)
    mse_out = mean_squared_error(y_test, y_resposta_teste)
    rmse_out = math.sqrt(mse_out)

    print(' %10.3f  %3d  %17.4f  %17.4f' % (a, X_train_poly.shape[1], rmse_in, rmse_out))


# ------------------------------------------------------------------------------
# Treinar e testar um regressor LASSO para graus de 1 a 5
# ------------------------------------------------------------------------------

print(' ')
print(' REGRESSOR POLINOMIAL DE GRAU K COM REGULARIZACAO LASSO (L1):')
print(' ')


print('      ALPHA   NA  DENTRO da amostra  FORA da amostra')
print(' ----------  ---  -----------------  ---------------')

# for a in range(32,128,4):
# for a in [40,42,44,46,48,50,52,54,56,58,60]:

# for a in [0.090, 0.095, 0.100, 0.105, 0.110, 0.115, 0.120]:

# for a in [0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000]:
# for a in [0.010, 0.020, 0.050, 0.100, 0.200, 0.500, 1.000]:
# for a in [0.050, 0.060, 0.070, 0.080, 0.090, 0.100,
#             0.120, 0.140, 0.160, 0.180, 0.200]:

# for a in [0.090, 0.095, 0.100, 0.105, 0.110, 0.115, 0.120]:
for a in [0.095, 0.096, 0.097, 0.098, 0.099, 0.100,
          0.101, 0.102, 0.103, 0.104, 0.105]:
    # [0.001, 0.002, 0.005,
    #           0.01, 0.02, 0.05,
    #           0.1, 0.2, 0.5,
    #           1, 2, 5,
    #           10, 20, 50,
    #           100, 200, 500,
    #           1000, 2000, 5000]:

    pf = PolynomialFeatures(degree=3)

    pf = pf.fit(X_train)
    X_train_poly = pf.transform(X_train_scaled)
    X_test_poly = pf.transform(X_test_scaled)

    modelo = Lasso(alpha=a, max_iter=100000)
    # modelo = Lasso(alpha=a)

    modelo = modelo.fit(X_train_poly, y_train)

    y_resposta_treino = modelo.predict(X_train_poly)
    y_resposta_teste = modelo.predict(X_test_poly)

    mse_in = mean_squared_error(y_train, y_resposta_treino)
    rmse_in = math.sqrt(mse_in)
    mse_out = mean_squared_error(y_test, y_resposta_teste)
    rmse_out = math.sqrt(mse_out)

    print(' %10.3f  %3d  %17.4f  %17.4f' % (a, X_train_poly.shape[1], rmse_in, rmse_out))


# ------------------------------------------------------------------------------
# Treinar e testar um regressor SGD
# ------------------------------------------------------------------------------

print(' ')
print(' REGRESSOR SGD COM REGULARIZACAO L2:')
print(' ')


print('      ALPHA   NA  DENTRO da amostra  FORA da amostra')
print(' ----------  ---  -----------------  ---------------')


for a in [0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.045, 0.050]:

    pf = PolynomialFeatures(degree=2)

    pf = pf.fit(X_train)
    X_train_poly = pf.transform(X_train_scaled)
    X_test_poly = pf.transform(X_test_scaled)

    # X_train_poly_scaled = X_train_poly
    # X_test_poly_scaled = X_test_poly

    scaler = StandardScaler()
    scaler.fit(X_train_poly)
    X_train_poly_scaled = scaler.transform(X_train_poly)
    X_test_poly_scaled = scaler.transform(X_test_poly)

    modelo = SGDRegressor(loss='epsilon_insensitive',
                          alpha=a/10000, penalty='l2', max_iter=1000000,
                          random_state=0)

    modelo = modelo.fit(X_train_poly_scaled, y_train)

    y_resposta_treino = modelo.predict(X_train_poly_scaled)
    y_resposta_teste = modelo.predict(X_test_poly_scaled)

    mse_in = mean_squared_error(y_train, y_resposta_treino)
    rmse_in = math.sqrt(mse_in)
    mse_out = mean_squared_error(y_test, y_resposta_teste)
    rmse_out = math.sqrt(mse_out)

    print(' %10.7f  %3d  %17.4f  %17.4f' % (a/10000, X_train_poly.shape[1], rmse_in, rmse_out))
