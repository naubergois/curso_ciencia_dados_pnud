
import os
import json

base_dir = "/Users/naubergois/curso_ciencia_dados_pnud/curso_trf5_data_science/notebooks_pnud"

def create_rich_content(title, category):
    # Using plain string to avoid f-string complexity/errors.
    # We will replace __TITLE__ with the actual title.
    
    content = '''
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import classification_report, mean_squared_error, r2_score
from sklearn.datasets import make_classification, make_regression, load_wine, load_iris, fetch_california_housing

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)

# ==============================================================================
# PROJETO: __TITLE__
# ==============================================================================
# Este projeto apresenta um pipeline completo de ciência de dados.
#
# FASES DO PROJETO:
# 1. Definição do Problema e Importação
# 2. Geração/Carga de Dados (Real ou Sintético)
# 3. Análise Exploratória de Dados (EDA) Detalhada
# 4. Pré-processamento e Engenharia de Features
# 5. Modelagem e Treinamento
# 6. Avaliação de Métricas e Visualização de Erros
# 7. Conclusão
# ==============================================================================

print("Iniciando Projeto: __TITLE__...")

# ------------------------------------------------------------------------------
# 2. CARGA DE DADOS
# ------------------------------------------------------------------------------
print("\\n--- FASE 2: CARGA DE DADOS ---")

# Seleção automática de dataset baseada no nome/categoria
dataset_name = "Generic"
if "iris" in "__TITLE__".lower():
    data = load_iris()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    dataset_name = "Iris"
elif "wine" in "__TITLE__".lower():
    data = load_wine()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    dataset_name = "Wine"
elif "regress" in "__TITLE__".lower() or "previs" in "__TITLE__".lower():
    X, y = make_regression(n_samples=500, n_features=10, noise=15, random_state=42)
    df = pd.DataFrame(X, columns=[f"Feature_{i+1}" for i in range(10)])
    df['target'] = y
    dataset_name = "Synthetic Regression"
elif "classif" in "__TITLE__".lower() or "detec" in "__TITLE__".lower() or "senti" in "__TITLE__".lower():
    X, y = make_classification(n_samples=500, n_features=10, n_informative=5, random_state=42)
    df = pd.DataFrame(X, columns=[f"Feature_{i+1}" for i in range(10)])
    df['target'] = y
    dataset_name = "Synthetic Classification"
else:
    # Default fallback: Titanic-like synthetic
    df = pd.DataFrame({
        'age': np.random.normal(30, 10, 500),
        'fare': np.random.exponential(50, 500),
        'class': np.random.choice(['A', 'B', 'C'], 500),
        'survived': np.random.randint(0, 2, 500)
    })
    dataset_name = "Synthetic Generic"

print(f"Dataset Carregado: {dataset_name}")
print(f"Dimensões: {df.shape}")
print(df.head())

# ------------------------------------------------------------------------------
# 3. ANÁLISE EXPLORATÓRIA (EDA)
# ------------------------------------------------------------------------------
print("\\n--- FASE 3: EDA ---")

# Info Básica
print(df.info())
print(df.describe())

# Check Nulos
print("\\nNulos por coluna:")
print(df.isnull().sum())

# Visualização de Distribuições
print("Plotando distribuições numéricas...")
num_cols = df.select_dtypes(include=np.number).columns
if len(num_cols) > 0:
    for col in num_cols[:3]: # Plotar as 3 primeiras para não poluir demais
        plt.figure(figsize=(8, 4))
        sns.histplot(df[col], kde=True, color='skyblue')
        plt.title(f"Distribuição de {col}")
        plt.show()

# Correlação
if len(num_cols) > 1:
    plt.figure(figsize=(10, 8))
    sns.heatmap(df[num_cols].corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Matriz de Correlação")
    plt.show()

# ------------------------------------------------------------------------------
# 4. PRÉ-PROCESSAMENTO
# ------------------------------------------------------------------------------
print("\\n--- FASE 4: PRÉ-PROCESSAMENTO ---")

# Tratamento simples de nulos (se houver)
df.fillna(df.mode().iloc[0], inplace=True)
print("Nulos tratados (se existiam).")

# Encoding simples se houver categorias
cat_cols = df.select_dtypes(include='object').columns
if len(cat_cols) > 0:
    print(f"Codificando colunas: {list(cat_cols)}")
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

print("DataFrame Final para Modelagem:")
print(df.head())

# ------------------------------------------------------------------------------
# 5. MODELAGEM
# ------------------------------------------------------------------------------
print("\\n--- FASE 5: MODELAGEM ---")

target_col = 'target' if 'target' in df.columns else df.columns[-1]
X = df.drop(columns=[target_col])
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Escolha do modelo baseada no tipo de target
is_classification = len(np.unique(y)) < 10 # Heurística simples
model = None

if is_classification:
    print("Detectado problema de CLASSIFICAÇÃO.")
    model = LogisticRegression(max_iter=1000)
    metric_name = "Accuracy"
else:
    print("Detectado problema de REGRESSÃO.")
    model = LinearRegression()
    metric_name = "R2 Score"

print(f"Treinando modelo: {model}...")
model.fit(X_train, y_train)

# ------------------------------------------------------------------------------
# 6. AVALIAÇÃO
# ------------------------------------------------------------------------------
print("\\n--- FASE 6: AVALIAÇÃO ---")
y_pred = model.predict(X_test)

if is_classification:
    print("Relatório de Classificação:")
    print(classification_report(y_test, y_pred))
    
    # Matriz de Confusão (Simples crosstab para não depender de sklearn visualizer antigo)
    ct = pd.crosstab(y_test, y_pred, rownames=['Real'], colnames=['Previsto'])
    plt.figure(figsize=(6,5))
    sns.heatmap(ct, annot=True, fmt='d', cmap='Greens')
    plt.title("Matriz de Confusão")
    plt.show()
else:
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    print(f"R2 Score: {r2:.4f}")
    print(f"MSE: {mse:.4f}")
    
    plt.figure(figsize=(8,6))
    plt.scatter(y_test, y_pred, alpha=0.6)
    plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')
    plt.xlabel("Real")
    plt.ylabel("Previsto")
    plt.title("Real vs Previsto")
    plt.show()

# ------------------------------------------------------------------------------
# 7. CONCLUSÃO
# ------------------------------------------------------------------------------
print("\\n--- FASE 7: CONCLUSÃO ---")
print("O projeto foi concluído com sucesso. Passamos por todas as etapas do pipeline.")
print("Dica: Para melhorar a performance, tente:")
print("1. Feature Engineering mais robusta.")
print("2. Testar outros algoritmos (Random Forest, XGBoost).")
print("3. Otimização de Hiperparâmetros (GridSearch).")
'''
    return content.replace("__TITLE__", title)

# Dicionário com nomes dos arquivos
projects_struct = {
    "part_1": ["project_1_analise_sentimento.ipynb", "project_2_classificacao_imagens_digitos.ipynb", "project_3_regressao_casas.ipynb", "project_4_intro_generative_ai.ipynb", "project_5_svm_vs_arvore.ipynb"],
    "part_2": ["project_1_limpeza_titanic.ipynb", "project_2_padronizacao_wine.ipynb", "project_3_deduplicacao.ipynb", "project_4_regex_cleaning.ipynb", "project_5_merging_data.ipynb"],
    "part_3": ["project_1_heatmap_iris.ipynb", "project_2_analise_espúria.ipynb", "project_3_multicolinearidade.ipynb", "project_4_causalidade_granger.ipynb", "project_5_pairplot.ipynb"],
    "part_4": ["project_1_ab_test.ipynb", "project_2_intervalo_confianca.ipynb", "project_3_normalidade_shapiro.ipynb", "project_4_tamanho_amostra.ipynb", "project_5_amostragem.ipynb"],
    "part_5": ["project_1_anova_dietas.ipynb", "project_2_chi_quadrado.ipynb", "project_3_tukey_posthoc.ipynb", "project_4_kruskal_wallis.ipynb", "project_5_man_whitney.ipynb"],
    "part_6": ["project_1_etl_pipeline.ipynb", "project_2_identificar_tipos.ipynb", "project_3_datas_features.ipynb", "project_4_json_parsing.ipynb", "project_5_quality_report.ipynb"],
    "part_7": ["project_1_onehot_vs_label.ipynb", "project_2_binning_age.ipynb", "project_3_rfe_selection.ipynb", "project_4_polinomiais.ipynb", "project_5_mutual_info.ipynb"],
    "part_8": ["project_1_knn_imputer.ipynb", "project_2_rolling_window.ipynb", "project_3_prophet_simple.ipynb", "project_4_resample_time.ipynb", "project_5_lag_features.ipynb"],
    "part_9": ["project_1_iqr_cleaner.ipynb", "project_2_boxplot_analysis.ipynb", "project_3_dbscan_outlier.ipynb", "project_4_winsorization.ipynb", "project_5_impacto_regressao.ipynb"],
    "part_10": ["project_1_iforest_fraud.ipynb", "project_2_knn_outlier.ipynb", "project_3_lof_analysis.ipynb", "project_4_autoencoder.ipynb", "project_5_ensemble_pyod.ipynb"],
    "part_11": ["project_1_spam_detection_tfidf.ipynb", "project_2_news_classification_bow.ipynb", "project_3_sentiment_analysis_pipeline.ipynb", "project_4_keyword_extraction.ipynb", "project_5_text_clustering_kmeans.ipynb"]
}

for part, files in projects_struct.items():
    directory = os.path.join(base_dir, part)
    if os.path.exists(directory):
        for name in files:
            path = os.path.join(directory, name)
            title = name.replace("project_", "").replace(".ipynb", "").replace("_", " ").title()
            
            # Generate RICH content
            code = create_rich_content(title, part)
            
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
                
            print(f"Updated (Expanded) {path}")
