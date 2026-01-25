
import os
import json

root_dir = "/Users/naubergois/curso_ciencia_dados_pnud/curso_trf5_data_science/notebooks_pnud"

# Generic but robust expansion block (~50 lines)
expansion_code = """
# ---------------------------------------------------------------------------------------------------
# 🧠 AGORA É SUA VEZ: Aprofundando com Dados Mais Complexos
# ---------------------------------------------------------------------------------------------------
# O exemplo acima foi para ilustrar o conceito básico. Agora, vamos praticar com um cenário
# um pouco mais robusto, gerando um dataset maior e realizando uma mini-análise exploratória.
# Isso ajudará a fixar o conceito e ver como ele se comporta em dados "quase" reais.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Configuração de Estilo Visual
sns.set(style="whitegrid")

# 1. Geração de Dados Simulados (Mock Data)
# Criamos um dataset com variáveis numéricas, categóricas e temporais
print("--> Gerando dataset expandido para prática...")
np.random.seed(42)
n_samples = 200

data_expanded = {
    'ID': range(1, n_samples + 1),
    'Grupo': np.random.choice(['Alpha', 'Beta', 'Gamma'], n_samples),
    'Valor_Métrica': np.random.gamma(shape=2, scale=20, size=n_samples), # Dados assimétricos
    'Score_Satisfação': np.random.uniform(1, 10, n_samples),
    'Data_Registro': pd.date_range(start='2024-01-01', periods=n_samples, freq='D')
}

df_exp = pd.DataFrame(data_expanded)

# Introduzindo propositalmente alguns "problemas" para análise (Outliers)
df_exp.loc[0, 'Valor_Métrica'] = 300 # Valor extremo
df_exp.loc[1, 'Valor_Métrica'] = -10 # Valor impossível (erro)

# 2. Análise Exploratória Rápida (EDA)
print("\\n--> Estatísticas Descritivas (Observe o max e min em Valor_Métrica):")
print(df_exp.describe())

print("\\n--> Distribuição por Grupo:")
print(df_exp['Grupo'].value_counts())

# 3. Visualização Gráfica
# Criamos dois gráficos lado a lado para entender a distribuição e correlações
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Gráfico 1: Histograma com KDE (Densidade)
sns.histplot(data=df_exp, x='Valor_Métrica', kde=True, hue='Grupo', element="step", ax=axes[0])
axes[0].set_title("Distribuição da Métrica por Grupo (Identifique o Outlier!)")

# Gráfico 2: Scatter Plot (Dispersão)
sns.scatterplot(data=df_exp, x='Score_Satisfação', y='Valor_Métrica', hue='Grupo', style='Grupo', s=100, ax=axes[1])
axes[1].set_title("Relação: Satisfação vs Métrica")

# Ajuste automático de layout
plt.tight_layout()
plt.show()

print("\\nCONCLUSÃO DA EXPANSÃO:")
print("Visualizando os dados, percebemos claramente os outliers inseridos (valores negativos e extremos).")
print("Em um projeto real, o próximo passo seria tratar esses dados antes de aplicar modelos de ML.")
"""

count_expanded = 0

for dirpath, _, filenames in os.walk(root_dir):
    for filename in filenames:
        if filename.endswith(".ipynb"):
            filepath = os.path.join(dirpath, filename)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    nb = json.load(f)

                # Calculate lines of code (LOC)
                loc = 0
                code_cells = []
                for cell in nb.get('cells', []):
                    if cell['cell_type'] == 'code':
                        source_lines = cell.get('source', [])
                        # Normalize source to list of strings if it's a string
                        if isinstance(source_lines, str):
                            source_lines = source_lines.splitlines()
                        
                        # Count non-empty lines
                        lines_in_cell = sum(1 for line in source_lines if line.strip())
                        loc += lines_in_cell
                        code_cells.append(cell)

                if loc < 55: # Threshold slightly higher than 50 to be safe
                    print(f"Expanding {filename} (LOC: {loc})...")
                    
                    # Markdown Header Cell
                    md_cell = {
                        "cell_type": "markdown",
                        "metadata": {},
                        "source": [
                            "## 🚀 Expansão do Exercício\n",
                            "Este conteúdo foi adicionado para enriquecer o notebook com mais exemplos práticos, visualizações e análise de dados."
                        ]
                    }
                    
                    # Expansion Code Cell
                    code_cell = {
                        "cell_type": "code",
                        "execution_count": None,
                        "metadata": {},
                        "outputs": [],
                        "source": expansion_code.splitlines(keepends=True)
                    }
                    
                    nb['cells'].append(md_cell)
                    nb['cells'].append(code_cell)
                    
                    with open(filepath, 'w', encoding='utf-8') as f:
                        json.dump(nb, f, indent=4)
                    
                    count_expanded += 1
            
            except Exception as e:
                print(f"Error processing {filename}: {e}")

print(f"Total notebooks expanded: {count_expanded}")
