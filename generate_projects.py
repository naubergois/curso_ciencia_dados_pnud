
import os
import json

base_dir = "/Users/naubergois/curso_ciencia_dados_pnud/curso_trf5_data_science/notebooks_pnud"

projects = {
    # --- PART 1: INTRODUÇÃO & AI ---
    "part_1": {
        "project_1_analise_sentimento.ipynb": """import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# --- PROJETO 1: ANÁLISE DE SENTIMENTO (NLP BÁSICO) ---
print("Objetivo: Classificar avaliações como Positivas ou Negativas.")

# Dados simples (substitua por dataset maior se desejar)
data = {'texto': ['Amei este filme', 'Horrível, detestei', 'Muito bom, recomendo', 'Péssimo roteiro', 'Excelente atuação'],
        'sentimento': ['Positivo', 'Negativo', 'Positivo', 'Negativo', 'Positivo']}
df = pd.DataFrame(data)

# Pipeline
model = make_pipeline(CountVectorizer(), MultinomialNB())

# Treino
model.fit(df['texto'], df['sentimento'])

# Teste
teste = ["O filme foi maravilhoso", "Não gostei nada"]
pred = model.predict(teste)
print(f"Testes: {teste}")
print(f"Predições: {pred}")""",

        "project_2_classificacao_imagens_digitos.ipynb": """from sklearn.datasets import load_digits
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# --- PROJETO 2: CLASSIFICAÇÃO DE IMAGENS (DIGITS) ---
print("Objetivo: Reconhecer dígitos escritos a mão (0-9).")

# Carga
digits = load_digits()
X, y = digits.data, digits.target

# Visualização
plt.imshow(digits.images[0], cmap='gray')
plt.title(f"Label: {y[0]}")
plt.show()

# Modelo
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
clf = LogisticRegression(max_iter=10000)
clf.fit(X_train, y_train)

# Resultado
print(f"Acurácia: {accuracy_score(y_test, clf.predict(X_test)):.2%}")""",

        "project_3_regressao_casas.ipynb": """from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# --- PROJETO 3: PREVISÃO DE PREÇOS (REGRESSÃO) ---
print("Objetivo: Prever valor de casas na Califórnia.")

data = fetch_california_housing(as_frame=True)
df = data.frame
print(df.head())

model = LinearRegression()
X_train, X_test, y_train, y_test = train_test_split(df.drop('MedHouseVal', axis=1), df['MedHouseVal'], random_state=42)

model.fit(X_train, y_train)
print(f"R² Score: {model.score(X_test, y_test):.4f}")""",

        "project_4_intro_generative_ai.ipynb": """# --- PROJETO 4: IA GENERATIVA (CONCEITUAL) ---
print("Objetivo: Simular um gerador de texto simples (Markov Chain).")
import random

texto = "A inteligência artificial é o futuro da tecnologia e a tecnologia muda o mundo."
palavras = texto.split()
dict_prox = {}

for i in range(len(palavras)-1):
    curr = palavras[i]
    next_word = palavras[i+1]
    if curr not in dict_prox: dict_prox[curr] = []
    dict_prox[curr].append(next_word)

start = "A"
gen = [start]
for _ in range(5):
    if start in dict_prox:
        next_w = random.choice(dict_prox[start])
        gen.append(next_w)
        start = next_w
    else:
        break

print("Texto Gerado:", " ".join(gen))""",

        "project_5_svm_vs_arvore.ipynb": """from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score

# --- PROJETO 5: COMPARAÇÃO DE MODELOS ---
X, y = load_iris(return_X_y=True)

svm = SVC()
tree = DecisionTreeClassifier()

print("Cross-Validation (Acurácia):")
print(f"SVM: {cross_val_score(svm, X, y, cv=5).mean():.4f}")
print(f"Tree: {cross_val_score(tree, X, y, cv=5).mean():.4f}")"""
    },

    # --- PART 2: DATA PREP & CLEANING ---
    "part_2": {
        "project_1_limpeza_titanic.ipynb": """import seaborn as sns
# --- PROJETO 1: LIMPEZA END-TO-END TITANIC ---
df = sns.load_dataset('titanic')
print("Nulos antes:")
print(df.isnull().sum())

# Limpeza
df['age'].fillna(df['age'].median(), inplace=True)
df.drop('deck', axis=1, inplace=True)
df.dropna(subset=['embarked'], inplace=True)

print("Nulos depois:")
print(df.isnull().sum())""",

        "project_2_padronizacao_wine.ipynb": """from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.datasets import load_wine
import pandas as pd
import matplotlib.pyplot as plt

# --- PROJETO 2: STANDARD vs MINMAX ---
data = load_wine()
df = pd.DataFrame(data.data, columns=data.feature_names)

std = StandardScaler().fit_transform(df)
minmax = MinMaxScaler().fit_transform(df)

plt.hist(df['alcohol'], alpha=0.5, label='Original')
plt.hist(std[:,0], alpha=0.5, label='Standard')
plt.hist(minmax[:,0], alpha=0.5, label='MinMax')
plt.legend()
plt.title("Efeito da Escala")
plt.show()""",

        "project_3_deduplicacao.ipynb": """import pandas as pd
# --- PROJETO 3: DEDUPLICAÇÃO ---
df = pd.DataFrame({'id': [1,1,2,3], 'nome': ['Ana', 'Ana', 'Beto', 'Carla']})
print("Com duplicatas:")
print(df)

df_clean = df.drop_duplicates()
print("Sem duplicatas:")
print(df_clean)""",

        "project_4_regex_cleaning.ipynb": """import pandas as pd
# --- PROJETO 4: TEXTO SUJO (REGEX) ---
df = pd.DataFrame({'valor': ['R$ 1.000,00', 'R$ 250,50', '500']})
# Limpar R$, ponto e trocar vírgula por ponto
df['clean'] = df['valor'].str.replace(r'[R$\s.]', '', regex=True).str.replace(',', '.').astype(float)
print(df)""",

        "project_5_merging_data.ipynb": """import pandas as pd
# --- PROJETO 5: MERGE E JOIN ---
cli = pd.DataFrame({'id': [1, 2], 'nome': ['Ana', 'Beto']})
ped = pd.DataFrame({'id_cli': [1, 1, 2], 'produto': ['A', 'B', 'A']})

merged = pd.merge(cli, ped, left_on='id', right_on='id_cli')
print(merged)"""
    },
    
    # --- PART 3: CORRELATION ---
    "part_3": {
        "project_1_heatmap_iris.ipynb": """import seaborn as sns
import matplotlib.pyplot as plt
# --- PROJETO 1: HEATMAP DE CORRELAÇÃO ---
df = sns.load_dataset('iris')
corr = df.corr()
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Correlação Iris")
plt.show()""",

        "project_2_analise_espúria.ipynb": """# --- PROJETO 2: CORRELAÇÃO ESPÚRIA ---
import numpy as np
import matplotlib.pyplot as plt
# Simular duas séries aleatórias "crescentes" (Random Walk)
np.random.seed(42)
x = np.cumsum(np.random.normal(0, 1, 100))
y = np.cumsum(np.random.normal(0, 1, 100))

print(f"Correlação: {np.corrcoef(x, y)[0,1]:.4f}")
plt.plot(x, label='Série A')
plt.plot(y, label='Série B')
plt.legend()
plt.show()""",

        "project_3_multicolinearidade.ipynb": """from statsmodels.stats.outliers_influence import variance_inflation_factor
import pandas as pd
import numpy as np
# --- PROJETO 3: VIF (VARIANCE INFLATION FACTOR) ---
# Detectar se variáveis explicam a mesma coisa
df = pd.DataFrame({'a': range(10), 'b': range(0, 20, 2)}) # b = 2*a (colinear)
df['c'] = np.random.normal(0, 1, 10)

X = df[['a', 'b', 'c']]
try:
    vif = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
    print(vif)
except Exception as e:
    print("Erro esperado (matriz singular):", e)""",

        "project_4_causalidade_granger.ipynb": """from statsmodels.tsa.stattools import grangercausalitytests
import pandas as pd
import numpy as np
# --- PROJETO 4: GRANGER ---
print("Simulação: X causa Y com lag de 1")
x = np.random.normal(0, 1, 100)
y = np.roll(x, 1) + np.random.normal(0, 0.1, 100) # y(t) = x(t-1)
df = pd.DataFrame({'x': x[1:], 'y': y[1:]})
grangercausalitytests(df[['y', 'x']], maxlag=2)""",

        "project_5_pairplot.ipynb": """import seaborn as sns
import matplotlib.pyplot as plt
# --- PROJETO 5: PAIRPLOT ---
df = sns.load_dataset('penguins')
sns.pairplot(df, hue='species')
plt.show()"""
    },
    
    # --- PART 4: STATS INFERENCE ---
    "part_4": {
        "project_1_ab_test.ipynb": """import scipy.stats as stats
import numpy as np
# --- PROJETO 1: TESTE A/B ---
print("Grupo A: Design Antigo (Conv=10%)")
print("Grupo B: Design Novo (Conv=12%)")
# Simulação
n = 1000
a = np.random.binomial(1, 0.10, n)
b = np.random.binomial(1, 0.12, n)
t, p = stats.ttest_ind(a, b)
print(f"P-valor: {p:.4f} (Significativo se < 0.05)")""",

        "project_2_intervalo_confianca.ipynb": """import scipy.stats as stats
import numpy as np
# --- PROJETO 2: INTERVALO DE CONFIANÇA ---
data = np.random.normal(170, 10, 30) # Alturas
ci = stats.t.interval(alpha=0.95, df=len(data)-1, loc=np.mean(data), scale=stats.sem(data))
print(f"Média: {np.mean(data):.2f}")
print(f"IC 95%: {ci}")""",

        "project_3_normalidade_shapiro.ipynb": """from scipy.stats import shapiro, normaltest
import numpy as np
# --- PROJETO 3: TESTES DE NORMALIDADE ---
data = np.random.exponential(1, 100)
stat, p = shapiro(data)
print(f"Shapiro P-valor: {p:.4f} (Se < 0.05, não é normal)")""",

        "project_4_tamanho_amostra.ipynb": """from statsmodels.stats.power import TTestIndPower
# --- PROJETO 4: POWER ANALYSIS ---
print("Quantas pessoas preciso para detectar um aumento de 5% de conversão?")
analysis = TTestIndPower()
sample_size = analysis.solve_power(effect_size=0.2, power=0.8, alpha=0.05)
print(f"Tamanho da amostra necessário por grupo: {sample_size:.1f}")""",

        "project_5_amostragem.ipynb": """import pandas as pd
# --- PROJETO 5: ESTRATIFICAÇÃO ---
df = pd.DataFrame({'grupo': ['A']*80 + ['B']*20, 'valor': range(100)})
print("Original:")
print(df['grupo'].value_counts(normalize=True))

amostra = df.groupby('grupo', group_keys=False).apply(lambda x: x.sample(frac=0.1))
print("Amostra Estratificada:")
print(amostra['grupo'].value_counts(normalize=True))"""
    },

    # --- PART 5: ANOVA & TESTS ---
    "part_5": {
        "project_1_anova_dietas.ipynb": """import scipy.stats as stats
# --- PROJETO 1: ANOVA (DIETAS) ---
# Dieta A, B, C
a = [5, 3, 4, 4]
b = [10, 12, 11, 10]
c = [6, 7, 6, 8]
f, p = stats.f_oneway(a, b, c)
print(f"ANOVA P-valor: {p:.4e}")""",

        "project_2_chi_quadrado.ipynb": """from scipy.stats import chi2_contingency
# --- PROJETO 2: QU-QUADRADO (AB TEST COM CATEGORIAS) ---
# Compraram vs Não Compraram
table = [[10, 90], [20, 80]] # Gp A vs Gp B
chi2, p, _, _ = chi2_contingency(table)
print(f"P-valor: {p:.4f}")""",

        "project_3_tukey_posthoc.ipynb": """from statsmodels.stats.multicomp import pairwise_tukeyhsd
import numpy as np
# --- PROJETO 3: TUKEY ---
vals = np.concatenate([[1,2,1], [10,12,11], [5,6,5]])
groups = ['A']*3 + ['B']*3 + ['C']*3
print(pairwise_tukeyhsd(vals, groups))""",

        "project_4_kruskal_wallis.ipynb": """from scipy.stats import kruskal
# --- PROJETO 4: NÃO PARAMÉTRICO ---
print("Usado quando ANOVA falha na normalidade.")
a = [1, 2, 100] # Outlier
b = [2, 3, 4]
stat, p = kruskal(a, b)
print(f"P-valor: {p:.4f}")""",

        "project_5_man_whitney.ipynb": """from scipy.stats import mannwhitneyu
# --- PROJETO 5: MANN-WHITNEY (Teste T não paramétrico) ---
a = [10, 20, 30]
b = [15, 25, 1000] # Outlier extremo
stat, p = mannwhitneyu(a, b)
print(f"P-valor: {p:.4f}")"""
    },
    
    # --- PART 6: VARIAVEIS & ETL ---
    "part_6": {
        "project_1_etl_pipeline.ipynb": """import pandas as pd
# --- PROJETO 1: SIMPLES ETL ---
def extract():
    return pd.DataFrame({'valor': ['10,5', '20,0']})
def transform(df):
    df['valor'] = df['valor'].str.replace(',', '.').astype(float)
    return df
def load(df):
    print("Salvando no DB...")
    print(df)

df = extract()
df = transform(df)
load(df)""",

        "project_2_identificar_tipos.ipynb": """import pandas as pd
import seaborn as sns
# --- PROJETO 2: AUTO-TYPE DETECT ---
df = sns.load_dataset('titanic')
print("Numéricas:")
print(df.select_dtypes(include='number').columns)
print("Categóricas:")
print(df.select_dtypes(include='object').columns)""",

        "project_3_datas_features.ipynb": """import pandas as pd
# --- PROJETO 3: DATETIME ---
df = pd.DataFrame({'data': ['2024-01-01', '2024-06-15']})
df['data'] = pd.to_datetime(df['data'])
df['mes'] = df['data'].dt.month
df['dia_semana'] = df['data'].dt.day_name()
print(df)""",

        "project_4_json_parsing.ipynb": """import pandas as pd
import json
# --- PROJETO 4: JSON COMPLEXO ---
raw = '[{"id": 1, "meta": {"score": 10}}, {"id": 2, "meta": {"score": 20}}]'
data = json.loads(raw)
df = pd.json_normalize(data)
print(df)""",

        "project_5_quality_report.ipynb": """import pandas as pd
import seaborn as sns
# --- PROJETO 5: RELATÓRIO DE QUALIDADE ---
df = sns.load_dataset('titanic')
report = pd.DataFrame({
    'nulos': df.isnull().sum(),
    'unicos': df.nunique(),
    'tipo': df.dtypes
})
print(report)"""
    },
    
    # --- PART 7: FEATURE ENGINEERING ---
    "part_7": {
        "project_1_onehot_vs_label.ipynb": """import pandas as pd
# --- PROJETO 1: ENCODING ---
df = pd.DataFrame({'fruta': ['maçã', 'banana', 'maçã']})
print("One Hot:")
print(pd.get_dummies(df))
print("Factorize (Label):")
print(pd.factorize(df['fruta'])[0])""",

        "project_2_binning_age.ipynb": """import seaborn as sns
import pandas as pd
# --- PROJETO 2: BINNING ---
df = sns.load_dataset('titanic')
df['age_bin'] = pd.cut(df['age'], bins=[0, 12, 18, 60, 100], labels=['Criança', 'Adol.', 'Adulto', 'Idoso'])
print(df['age_bin'].value_counts())""",

        "project_3_rfe_selection.ipynb": """from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris
# --- PROJETO 3: RFE ---
X, y = load_iris(return_X_y=True)
selector = RFE(LogisticRegression(max_iter=1000), n_features_to_select=2)
selector.fit(X, y)
print("Ranking:", selector.ranking_)""",

        "project_4_polinomiais.ipynb": """from sklearn.preprocessing import PolynomialFeatures
import numpy as np
# --- PROJETO 4: POLINOMIAL ---
X = np.array([[2], [3], [4]])
poly = PolynomialFeatures(degree=2)
print("Original:\\n", X)
print("Expandido (1, x, x^2):\\n", poly.fit_transform(X))""",

        "project_5_mutual_info.ipynb": """from sklearn.feature_selection import mutual_info_classif
from sklearn.datasets import load_wine
# --- PROJETO 5: MUTUAL INFO ---
X, y = load_wine(return_X_y=True)
scores = mutual_info_classif(X, y)
print("Importância das Features (MI):", scores)"""
    },
    
    # --- PART 8: SERIES TEMPORAIS & IMPUTATION ---
    "part_8": {
        "project_1_knn_imputer.ipynb": """from sklearn.impute import KNNImputer
import numpy as np
# --- PROJETO 1: KNN IMPUTER ---
X = [[1, 2, np.nan], [3, 4, 3], [7, 6, 5], [8, 8, 7]]
imputer = KNNImputer(n_neighbors=2)
print(imputer.fit_transform(X))""",

        "project_2_rolling_window.ipynb": """import pandas as pd
# --- PROJETO 2: MÉDIA MÓVEL ---
df = pd.DataFrame({'vendas': range(10)})
df['ma_3'] = df['vendas'].rolling(window=3).mean()
print(df)""",

        "project_3_prophet_simple.ipynb": """# --- PROJETO 3: FORECASTING (PROPHET LIKE) ---
print("Simulação conceitual de Prophet (requer install fbprophet).")
print("Model = Trend + Seasonality + Holidays")""",

        "project_4_resample_time.ipynb": """import pandas as pd
import numpy as np
# --- PROJETO 4: RESAMPLING ---
idx = pd.date_range('2024-01-01', periods=10, freq='h')
df = pd.DataFrame({'val': np.random.rand(10)}, index=idx)
print("Diário em vez de Horário:")
print(df.resample('D').mean())""",

        "project_5_lag_features.ipynb": """import pandas as pd
# --- PROJETO 5: LAGS ---
df = pd.DataFrame({'t': range(5)})
df['t-1'] = df['t'].shift(1)
print(df)"""
    },
    
    # --- PART 9: OUTLIERS ---
    "part_9": {
        "project_1_iqr_cleaner.ipynb": """import seaborn as sns
# --- PROJETO 1: IQR REMOVAL ---
df = sns.load_dataset('axis_grids') # ou outro
# Simulação generalista
import numpy as np
data = np.concatenate([np.random.normal(0, 1, 100), [10, -10]])
q1, q3 = np.percentile(data, [25, 75])
iqr = q3 - q1
lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr
clean = data[(data >= lower) & (data <= upper)]
print(f"Original: {len(data)}, Limpo: {len(clean)}")""",

        "project_2_boxplot_analysis.ipynb": """import seaborn as sns
import matplotlib.pyplot as plt
# --- PROJETO 2: BOXPLOTS ---
df = sns.load_dataset('tips')
sns.boxplot(x='day', y='total_bill', data=df)
plt.show()""",

        "project_3_dbscan_outlier.ipynb": """from sklearn.cluster import DBSCAN
import numpy as np
# --- PROJETO 3: DBSCAN (-1 é Outlier) ---
X = np.random.rand(100, 2)
X[0] = [10, 10] # Outlier
db = DBSCAN(eps=0.3, min_samples=5)
preds = db.fit_predict(X)
print("Outliers encontrados:", np.sum(preds == -1))""",

        "project_4_winsorization.ipynb": """from scipy.stats.mstats import winsorize
import numpy as np
# --- PROJETO 4: WINSORIZATION (CAP) ---
a = np.array([1, 2, 3, 100])
b = winsorize(a, limits=[0, 0.25]) # Cap top 25%
print("Original:", a)
print("Winsorized:", b)""",

        "project_5_impacto_regressao.ipynb": """import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np
# --- PROJETO 5: IMPACTO DE OUTLIER ---
X = np.array([[1],[2],[3],[10]]) # 10 é outlier
y = np.array([1, 2, 3, 1]) # deveria ser 10, mas é 1 (erro)
model = LinearRegression().fit(X, y)
plt.scatter(X, y)
plt.plot(X, model.predict(X), color='red')
plt.title("Regressão puxada pelo outlier")
plt.show()"""
    },
    
    # --- PART 10: PYOD ---
    "part_10": {
        "project_1_iforest_fraud.ipynb": """from sklearn.ensemble import IsolationForest
import numpy as np
# --- PROJETO 1: ISOLATION FOREST ---
X = np.random.normal(0, 1, (100, 2))
X[0] = [5, 5]
clf = IsolationForest(contamination=0.01).fit(X)
print("Outliers:", clf.predict(X))""",

        "project_2_knn_outlier.ipynb": """from pyod.models.knn import KNN
import numpy as np
# --- PROJETO 2: PYOD KNN ---
X = np.random.rand(100, 2)
clf = KNN().fit(X)
print("Scores:", clf.decision_scores_[:5])""",

        "project_3_lof_analysis.ipynb": """from sklearn.neighbors import LocalOutlierFactor
import numpy as np
# --- PROJETO 3: LOCAL OUTLIER FACTOR ---
X = np.random.rand(50, 2)
lof = LocalOutlierFactor(n_neighbors=5)
print("Label ( -1 = Outlier):", lof.fit_predict(X))""",

        "project_4_autoencoder.ipynb": """# --- PROJETO 4: AUTOENCODER (MOCK) ---
print("Autoencoder: Rede Neural que aprende a copiar a entrada.")
print("Erro de reconstrução alto = Outlier.")""",

        "project_5_ensemble_pyod.ipynb": """# --- PROJETO 5: ENSEMBLE ---
print("Combinar KNN + IForest + LOF. (Sugerido usar biblioteca combo do PyOD)")"""
    }
}

for part, notebook_list in projects.items():
    directory = os.path.join(base_dir, part)
    if os.path.exists(directory):
        for name, code in notebook_list.items():
            path = os.path.join(directory, name)
            
            # Format as valid notebook JSON
            nb_content = {
                "cells": [
                    {
                        "cell_type": "code",
                        "execution_count": None,
                        "metadata": {},
                        "outputs": [],
                        "source": code.splitlines(keepends=True)
                    }
                ],
                "metadata": {
                    "kernelspec": {
                        "display_name": "Python 3",
                        "language": "python",
                        "name": "python3"
                    },
                    "language_info": {
                        "codemirror_mode": {"name": "ipython", "version": 3},
                        "file_extension": ".py",
                        "mimetype": "text/x-python",
                        "name": "python",
                        "nbconvert_exporter": "python",
                        "pygments_lexer": "ipython3",
                        "version": "3.8.5"
                    }
                },
                "nbformat": 4,
                "nbformat_minor": 4
            }
            
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(nb_content, f, indent=4)
                
            print(f"Created {path}")
