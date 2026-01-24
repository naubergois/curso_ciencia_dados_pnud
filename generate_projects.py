
import os
import json

base_dir = "/Users/naubergois/curso_ciencia_dados_pnud/curso_trf5_data_science/notebooks_pnud"

def get_data_code(title, category):
    """Returns Python code to generate/load a dataset appropriate for the specific project topic."""
    
    title_lower = title.lower()
    
    # --- PART 1: INTRO ---
    if "sentimento" in title_lower:
        return """
# Dados de Exemplo: Reviews de Filmes (Simulado)
print("Criando dataset de reviews de filmes...")
data = {
    'review': [
        "O filme é incrível, adorei cada segundo!", 
        "Péssimo roteiro, muito chato.", 
        "Atuações brilhantes e direção fantástica.",
        "Não recomendo, perda de tempo.",
        "Uma obra prima do cinema moderno.",
        "Horrível, pior filme do ano.",
        "Muito bom, mas o final foi previsível.",
        "Detestei, quero meu dinheiro de volta.",
        "Maravilhoso, emocionante.",
        "Fraco, roteiro sem pé nem cabeça."
    ] * 50, # Aumentando o volume
    'sentiment': [1, 0, 1, 0, 1, 0, 1, 0, 1, 0] * 50
}
df = pd.DataFrame(data)
print(f"Dataset criado com {len(df)} reviews.")
"""
    elif "imagens" in title_lower or "digitos" in title_lower:
        return """
from sklearn.datasets import load_digits
print("Carregando dataset de Dígitos (MNIST simplificado)...")
digits = load_digits()
df = pd.DataFrame(digits.data, columns=[f"pixel_{i}" for i in range(digits.data.shape[1])])
df['target'] = digits.target
print(f"Dataset carregado: {df.shape}")
"""
    elif "generative" in title_lower:
        return """
# Texto base para geração
text_corpus = \"\"\"
A inteligência artificial transformou o mundo. 
A tecnologia avança a passos largos.
O futuro da ciência de dados é promissor.
Crie algoritmos que aprendam com dados.
\"\"\" * 10
print(f"Corpus base carregado com {len(text_corpus)} caracteres.")
"""
    elif "casas" in title_lower or "housing" in title_lower:
        return """
from sklearn.datasets import fetch_california_housing
print("Carregando California Housing dataset...")
data = fetch_california_housing()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target
print(f"Dataset imobiliário carregado: {df.shape}")
"""

    # --- PART 2: CLEANING ---
    elif "titanic" in title_lower:
        return """
import seaborn as sns
print("Carregando dataset Titanic...")
# Tenta carregar do seaborn, se falhar cria mock
try:
    df = sns.load_dataset('titanic')
except:
    print("Offline: Criando Mock Titanic...")
    df = pd.DataFrame({
        'survived': np.random.choice([0, 1], 891),
        'pclass': np.random.choice([1, 2, 3], 891),
        'sex': np.random.choice(['male', 'female'], 891),
        'age': np.random.normal(30, 14, 891),
        'fare': np.random.exponential(32, 891)
    })
    # Inserindo sujeira
    df.loc[::10, 'age'] = np.nan
print(f"Dataset Titanic carregado: {df.shape}")
"""
    elif "wine" in title_lower:
        return """
from sklearn.datasets import load_wine
print("Carregando dataset Wine...")
data = load_wine()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target
print(f"Dataset de Vinhos carregado: {df.shape}")
"""
    elif "regex" in title_lower:
        return """
# Dados Sujos Reais (Simulação de scraping/input manual)
data = {
    'id': range(1, 101),
    'valor_monetario': [f'R$ {np.random.randint(10, 1000)},{np.random.randint(0, 99):02d}' for _ in range(100)],
    'telefone': [f'({np.random.randint(10, 99)}) 9{np.random.randint(1000, 9999)}-{np.random.randint(1000, 9999)}' for _ in range(100)],
    'data_extenso': ['01 de Janeiro de 2024', '15 de Março de 2023'] * 50
}
df = pd.DataFrame(data)
print("Dataset com formatos de texto sujos criado.")
"""

    # --- PART 3: CORRELATION ---
    elif "iris" in title_lower:
        return """
from sklearn.datasets import load_iris
print("Carregando Iris dataset...")
data = load_iris()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['species'] = pd.Categorical.from_codes(data.target, data.target_names)
print(f"Dataset Iris carregado: {df.shape}")
"""
    elif "espúria" in title_lower or "causalidade" in title_lower:
        return """
# Dados de Séries Temporais para Correlação
print("Gerando séries temporais correlacionadas...")
t = np.linspace(0, 100, 200)
s1 = np.sin(t) + np.random.normal(0, 0.1, 200) # Série A
s2 = np.sin(t) * 1.5 + 2 + np.random.normal(0, 0.1, 200) # Série B (correlacionada)
s3 = np.cumsum(np.random.normal(0, 1, 200)) # Random Walk (pode gerar correlação espúria)

df = pd.DataFrame({'Tempo': t, 'Vendas_Sorvete': s1, 'Ataques_Tubarao': s2, 'Preco_Bitcoin_Mock': s3})
print(f"Dataset temporal carregado: {df.shape}")
"""

    # --- PART 4 & 5: STATS ---
    elif "ab_test" in title_lower or "chi" in title_lower or "anova" in title_lower:
        return """
# Dados de Experimento Controlado (A/B Test / Dietas)
print("Gerando dados de experimento...")
np.random.seed(42)
grupo_a = np.random.normal(100, 15, 100) # Controle
grupo_b = np.random.normal(105, 15, 100) # Tratamento (Ligeira melhora)
grupo_c = np.random.normal(95, 15, 100)  # Tratamento 2 (Piora)

df = pd.DataFrame({
    'valor': np.concatenate([grupo_a, grupo_b, grupo_c]),
    'grupo': ['A']*100 + ['B']*100 + ['C']*100
})
print(f"Dataset de experimento carregado: {df.shape}")
"""

    # --- PART 6 & 7: ETL / FEATURE ENG ---
    elif "etl" in title_lower or "json" in title_lower:
        return """
# Dados JSON Complexos (Log de Acesso)
import json
print("Simulando logs de servidor em JSON...")
raw_data = [
    json.dumps({"user_id": 101, "timestamp": "2024-01-01T10:00:00", "actions": [{"type": "click", "page": "home"}, {"type": "view", "item": "A"}]}),
    json.dumps({"user_id": 102, "timestamp": "2024-01-01T10:05:00", "actions": [{"type": "purchase", "amount": 50.0}]}),
    json.dumps({"user_id": 103, "timestamp": "2024-01-01T10:10:00", "actions": []})
] * 50
print(f"Lista de {len(raw_data)} strings JSON criada.")
df = pd.DataFrame({'raw_log': raw_data})
"""
    elif "tips" in title_lower or "quality" in title_lower:
        return """
import seaborn as sns
print("Carregando dataset Tips (Gorjetas)...")
try:
    df = sns.load_dataset('tips')
except:
    df = pd.DataFrame({
        'total_bill': np.random.lognormal(3, 0.5, 200),
        'tip': np.random.lognormal(1, 0.5, 200),
        'sex': np.random.choice(['Male', 'Female'], 200),
        'smoker': np.random.choice(['Yes', 'No'], 200),
        'day': np.random.choice(['Thur', 'Fri', 'Sat', 'Sun'], 200),
        'time': np.random.choice(['Lunch', 'Dinner'], 200)
    })
print(f"Dataset carregado: {df.shape}")
"""

    # --- PART 8: TIME SERIES ---
    elif "series" in title_lower or "prophet" in title_lower or "rolling" in title_lower or "lag" in title_lower:
        return """
# Dados de Vendas Diárias (Série Temporal)
print("Gerando dados de vendas com sazonalidade...")
dates = pd.date_range(start='2022-01-01', periods=365*2, freq='D')
values = np.linspace(50, 150, len(dates)) # Tendência
values += 20 * np.sin(np.linspace(0, 3.14*20, len(dates))) # Sazonalidade
values += np.random.normal(0, 5, len(dates)) # Ruído

df = pd.DataFrame({'data': dates, 'vendas': values})
df.set_index('data', inplace=True)
print(f"Série temporal diária carregada: {df.shape}")
"""

    # --- PART 9 & 10: OUTLIERS ---
    elif "fraud" in title_lower or "iforest" in title_lower:
        return """
# Dados de Detecção de Fraude (Simulado)
print("Gerando dados de transações financeiras (CC Fraud)...")
# Maioria transações normais, pequena fração fraudes
n_samples = 1000
X_normal = np.random.normal(0, 1, (n_samples, 10))
X_fraud = np.random.uniform(-4, 4, (50, 10)) # Distribuição diferente

# Adicionando shift
X_fraud += 5

X = np.vstack([X_normal, X_fraud])
y = np.array([0]*n_samples + [1]*50)
col_names = [f"V{i}" for i in range(1, 11)]

df = pd.DataFrame(X, columns=col_names)
df['Class'] = y # 0 = Normal, 1 = Fraude
print(f"Dataset de Fraude carregado: {df.shape} (Fraudes: {sum(y)})")
"""
    elif "outlier" in title_lower or "dbscan" in title_lower:
        return """
from sklearn.datasets import make_blobs
# Dados de Clusters com Ruído
print("Gerando clusters com outliers...")
X, _ = make_blobs(n_samples=300, centers=3, cluster_std=1.0, random_state=42)
# Adicionando outliers aleatórios
outliers = np.random.uniform(low=-10, high=10, size=(20, 2))
X = np.vstack([X, outliers])

df = pd.DataFrame(X, columns=['Feature_1', 'Feature_2'])
print(f"Dataset com clusters e outliers criado: {df.shape}")
"""

    # --- PART 11: NLP ---
    elif "spam" in title_lower:
        return """
# Dataset SMS Spam Collection (Mock)
print("Criando dataset de mensagens Spam/Ham...")
ham_msgs = [
    "Me liga quando chegar em casa.",
    "Reunião confirmada para as 15h.",
    "Onde vamos almoçar hoje?",
    "Não esqueça de comprar leite.",
    "Projeto entregue com sucesso."
] * 20
spam_msgs = [
    "VOCÊ GANHOU UM CARRO! CLIQUE AQUI.",
    "Empréstimo fácil e rápido, sem consulta.",
    "Promoção imperdível, só hoje.",
    "Aumente seu score de crédito agora.",
    "Prêmio em dinheiro aguardando saque."
] * 20

df = pd.DataFrame({
    'message': ham_msgs + spam_msgs,
    'label': ['ham']*len(ham_msgs) + ['spam']*len(spam_msgs)
})
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
print(f"Dataset Spam carregado: {df.shape}")
"""
    elif "news" in title_lower:
        return """
from sklearn.datasets import fetch_20newsgroups
print("Carregando 20 Newsgroups (subset)...")
# Usando subset pequeno para rapidez
categories = ['rec.sport.baseball', 'sci.space', 'talk.politics.guns']
try:
    newsgroups = fetch_20newsgroups(subset='train', categories=categories, remove=('headers', 'footers', 'quotes'))
    df = pd.DataFrame({'text': newsgroups.data, 'category': [newsgroups.target_names[t] for t in newsgroups.target]})
except:
    print("Offline: Mocking news data...")
    df = pd.DataFrame({'text': ['O lançamento do foguete foi um sucesso.', 'O jogo de beisebol terminou empatado.', 'Nova lei sobre armas aprovada.'], 'category': ['sci.space', 'rec.sport.baseball', 'talk.politics.guns']})
print(f"Dataset de Notícias carregado: {df.shape}")
"""

    # FALLBACK GENERIC BUT NICER
    else:
        return f"""
# Dataset Genérico de Regressão/Classificação
# (Usado pois o tópico '{title}' não tem dataset específico mapeado)
from sklearn.datasets import make_classification
print("Gerando dataset sintético padrão...")
X, y = make_classification(n_samples=500, n_features=10, n_informative=5, random_state=42)
df = pd.DataFrame(X, columns=[f"Feature_{{i+1}}" for i in range(10)])
df['target'] = y
print(f"Dataset genérico carregado: {{df.shape}}")
"""

def create_rich_content(title, category):
    data_code = get_data_code(title, category)
    
    content = '''
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import classification_report, mean_squared_error, r2_score
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)

# ==============================================================================
# PROJETO: __TITLE__
# ==============================================================================
# Este projeto utiliza dados temáticos para demonstrar o conceito.
#
# FASES DO PROJETO:
# 1. Definição do Problema e Importação
# 2. Carga de Dados (Temática para o tópico)
# 3. Análise Exploratória de Dados (EDA)
# 4. Modelagem / Análise
# 5. Avaliação e Conclusão
# ==============================================================================

print("Iniciando Projeto: __TITLE__...")

# ------------------------------------------------------------------------------
# 2. CARGA DE DADOS
# ------------------------------------------------------------------------------
print("\\n--- FASE 2: CARGA DE DADOS TEMÁTICOS ---")
__DATA_CODE__

# ------------------------------------------------------------------------------
# 3. ANÁLISE EXPLORATÓRIA (EDA)
# ------------------------------------------------------------------------------
print("\\n--- FASE 3: EDA ---")
print(df.info())
print(df.head())

# Identificando colunas
num_cols = df.select_dtypes(include=np.number).columns
cat_cols = df.select_dtypes(include='object').columns

# Plotando
if len(num_cols) > 0:
    col_to_plot = num_cols[0]
    if 'target' in df.columns and 'target' != col_to_plot:
        # Se for classificação binária/curta, use hue
        if df['target'].nunique() < 10:
            sns.histplot(data=df, x=col_to_plot, hue='target', kde=True)
        else:
            sns.scatterplot(data=df, x=col_to_plot, y='target')
    else:
        sns.histplot(df[col_to_plot], kde=True)
    plt.title(f"Distribuição de {col_to_plot}")
    plt.show()

if len(num_cols) > 1:
    plt.figure(figsize=(10, 8))
    sns.heatmap(df[num_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Correlação")
    plt.show()

# ------------------------------------------------------------------------------
# 4. MODELAGEM / ANÁLISE (Inteligente)
# ------------------------------------------------------------------------------
print("\\n--- FASE 4: MODELAGEM/ANÁLISE ---")

# Texto?
if any(c in df.columns for c in ['text', 'review', 'message']):
    print("Detectado pipeline de TEXTO.")
    text_col = [c for c in df.columns if c in ['text', 'review', 'message']][0]
    target_col = [c for c in df.columns if c not in [text_col]][0] if len(df.columns) > 1 else None
    
    vec = TfidfVectorizer(max_features=1000)
    X = vec.fit_transform(df[text_col])
    print(f"Matriz TF-IDF: {X.shape}")
    
    if target_col:
        model = LogisticRegression()
        X_train, X_test, y_train, y_test = train_test_split(X, df[target_col], test_size=0.3)
        model.fit(X_train, y_train)
        print("Acurácia (Texto):", model.score(X_test, y_test))

# Supervisionado? (target exists)
elif 'target' in df.columns or 'label' in df.columns or 'Class' in df.columns or 'species' in df.columns:
    target = 'target' if 'target' in df.columns else ('label' if 'label' in df.columns else ('Class' if 'Class' in df.columns else 'species'))
    
    # Pre-processamento simples
    if len(cat_cols) > 0:
        df = pd.get_dummies(df, columns=[c for c in cat_cols if c != target], drop_first=True)
    
    X = df.drop(columns=[target]).select_dtypes(include=np.number)
    y = df[target]
    
    # Se target for object, converter
    if y.dtype == 'object':
        from sklearn.preprocessing import LabelEncoder
        y = LabelEncoder().fit_transform(y)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # Regressão ou Classificação?
    if y.nunique() < 15:
        print("Modelo: Classificação (Logistic Regression)")
        model = LogisticRegression(max_iter=1000)
        model.fit(X_train, y_train)
        print(classification_report(y_test, model.predict(X_test)))
    else:
        print("Modelo: Regressão (Linear Regression)")
        model = LinearRegression()
        model.fit(X_train, y_train)
        print(f"R2 Score: {r2_score(y_test, model.predict(X_test)):.4f}")

# Não supervisionado?
else:
    print("Sem target detectado. Aplicando Clustering (KMeans)...")
    X = df.select_dtypes(include=np.number).dropna()
    kmeans = KMeans(n_clusters=3)
    labels = kmeans.fit_predict(X)
    
    if X.shape[1] >= 2:
        plt.scatter(X.iloc[:,0], X.iloc[:,1], c=labels, cmap='viridis')
        plt.title("Clusterização Automática")
        plt.show()

# ------------------------------------------------------------------------------
# 5. CONCLUSÃO
# ------------------------------------------------------------------------------
print("\\n--- FASE 5: CONCLUSÃO ---")
print("O Pipeline foi executado com sucesso utilizando dados apropriados para o problema.")
'''
    return content.replace("__TITLE__", title).replace("__DATA_CODE__", data_code)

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
            
            # Generate RICH content with SPECIFIC DATA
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
                
            print(f"Updated (Smart Data) {path}")
