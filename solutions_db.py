
solutions = {
    # Part 10: PyOD
    "notebook_slide_226_pyod_introducao.ipynb": """# --- SOLUÇÃO COMPLETA E EXPLICADA ---
try:
    import pyod
except ImportError:
    print("Biblioteca PyOD não encontrada. Instalando...")
    !pip install pyod
    print("Instalação concluída.")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pyod.models.knn import KNN
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# --- EXPLICAÇÃO DO ASSUNTO ---
print("--- DETECÇÃO DE OUTLIERS COM PYOD (K-NN) ---")
print("NOTA: O enunciado original sugere dados sintéticos (generate_data),")
print("mas utilizaremos o dataset REAL 'Wine' para um exercício mais prático.")
print("-" * 50)
print("O PyOD (Python Outlier Detection) é uma biblioteca abrangente para detectar anomalias.")
print("Neste exemplo, usaremos o dataset 'Wine' (Vinhos) do Scikit-Learn.")
print("Consideraremos uma classe minoritária como 'outliers' para simular um cenário real,")
print("ou buscaremos vinhos com características muito distintas da maioria.")
print("-" * 50)

# 1. Carregando Dados Reais (Wine Dataset)
data = load_wine()
X = data.data
feature_names = data.feature_names

# Padronizando os dados (fundamental para métodos baseados em distância como KNN)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 2. Treinando o Modelo KNN (K-Nearest Neighbors)
# O KNN detecta outliers baseando-se na distância para os vizinhos mais próximos.
# Pontos longe de seus vizinhos têm maior score de anomalia.
print("Treinando modelo KNN...")
clf = KNN(contamination=0.05) # Assumindo que 5% dos vinhos são anômalos/raros
clf.fit(X_scaled)

# 3. Obtendo previsões e scores
# 0 = Inlier (Normal), 1 = Outlier
labels = clf.labels_
scores = clf.decision_scores_

# 4. Visualização com PCA (reduzindo para 2 dimensões para plotar)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

df_vis = pd.DataFrame(X_pca, columns=['PC1', 'PC2'])
df_vis['Outlier'] = labels

plt.figure(figsize=(10, 6))
# Plotando Inliers
plt.scatter(df_vis[df_vis['Outlier'] == 0]['PC1'], df_vis[df_vis['Outlier'] == 0]['PC2'], 
            c='blue', label='Normal (Inlier)', alpha=0.6)
# Plotando Outliers
plt.scatter(df_vis[df_vis['Outlier'] == 1]['PC1'], df_vis[df_vis['Outlier'] == 1]['PC2'], 
            c='red', label='Anomalia (Outlier)', marker='x', s=100)

plt.title("Detecção de Anomalias no Dataset Wine (com PCA)")
plt.xlabel("Componente Principal 1")
plt.ylabel("Componente Principal 2")
plt.legend()
plt.show()

# Listando os 'Outliers' detectados e suas características originais
print("\\nCaracterísticas dos Vinhos considerados Outliers:")
outlier_indices = np.where(labels == 1)[0]
df_outliers = pd.DataFrame(X[outlier_indices], columns=feature_names)
print(df_outliers.head())
""",

    # Part 5: Stats (Test T, ANOVA, Chi-Square)
    "notebook_slide_103_anova.ipynb": """import pandas as pd
import seaborn as sns
import scipy.stats as stats
import matplotlib.pyplot as plt

# --- EXPLICAÇÃO DO ASSUNTO ---
print("--- ANOVA (ANÁLISE DE VARIÂNCIA) ---")
print("A ANOVA testa se existe diferença significativa entre as médias de 3 ou mais grupos.")
print("Hipótese Nula (H0): As médias de todos os grupos são iguais.")
print("Hipótese Alternativa (H1): Pelo menos uma média é diferente.")
print("Usaremos o dataset 'Iris' para comparar a largura da sépala das 3 espécies.")
print("-" * 50)

# 1. Carregando Dataset Real (Iris)
df = sns.load_dataset('iris')

# Separando os grupos
grupo_setosa = df[df['species'] == 'setosa']['sepal_width']
grupo_versicolor = df[df['species'] == 'versicolor']['sepal_width']
grupo_virginica = df[df['species'] == 'virginica']['sepal_width']

# 2. Executando ANOVA One-Way
f_stat, p_value = stats.f_oneway(grupo_setosa, grupo_versicolor, grupo_virginica)

print(f"Estatística F: {f_stat:.4f}")
print(f"Valor P: {p_value:.4e}") # Notação científica para valores muito pequenos

# 3. Interpretação
alpha = 0.05
if p_value < alpha:
    print("\\nRESULTADO: Rejeitamos a hipótese nula.")
    print("Há diferença estatisticamente significativa na largura da sépala entre as espécies.")
else:
    print("\\nRESULTADO: Aceitamos a hipótese nula (médias iguais).")

# 4. Visualização (Boxplot)
plt.figure(figsize=(8, 6))
sns.boxplot(x='species', y='sepal_width', data=df)
plt.title("Comparação da Largura da Sépala por Espécie (Iris)")
plt.show()
""",
    
    "notebook_slide_110_qui_quadrado_cenarios.ipynb": """import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency

# --- EXPLICAÇÃO DO ASSUNTO ---
print("--- TESTE DE ASSOCIAÇÃO QUI-QUADRADO (CHI-SQUARE) ---")
print("Este teste verifica se duas variáveis categóricas são independentes.")
print("Usaremos o dataset 'Titanic' para ver se há associação entre 'Classe' e 'Sobrevivência'.")
print("H0: Sobrevivência independe da Classe.")
print("H1: A Classe influencia na Sobrevivência.")
print("-" * 50)

# 1. Carregando Dados Reais (Titanic)
df = sns.load_dataset('titanic')

# Criando Tabela de Contingência (Crosstab)
# Frequência observada de sobreviventes por classe
tabela_contingencia = pd.crosstab(df['class'], df['alive'])
print("Tabela de Contingência (Observado):")
print(tabela_contingencia)

# 2. Executando o Teste
chi2, p, dof, expected = chi2_contingency(tabela_contingencia)

print(f"\\nValor Qui-Quadrado: {chi2:.4f}")
print(f"P-valor: {p:.4e}")

# 3. Interpretação
if p < 0.05:
    print("\\nCONCLUSÃO: Rejeitamos H0. Existe associação significativa!")
    print("A classe do passageiro influenciou na sua chance de sobrevivência.")
else:
    print("\\nCONCLUSÃO: Não há evidência suficiente para rejeitar H0.")
""",

    "notebook_slide_109_teste_qui_quadrado.ipynb": """from scipy.stats import chi2_contingency
import pandas as pd

# --- PRÁTICA: QUI-QUADRADO ---
print("--- TESTE DE INDEPENDÊNCIA ---")
print("Caso: Preferência por Esporte entre Homens e Mulheres.")
print("-" * 50)

# Tabela de Contingência (Dados Fictícios, mas realistas)
# Linhas: Homens, Mulheres
# Colunas: Futebol, Basquete, Vôlei
obs = [[50, 30, 20],  # Homens
       [20, 40, 40]]  # Mulheres

df = pd.DataFrame(obs, columns=['Futebol', 'Basquete', 'Vôlei'], index=['Homens', 'Mulheres'])
print("Preferência Observada:")
print(df)

chi2, p, dof, expected = chi2_contingency(obs)
print(f"\\nP-valor: {p:.4f}")

if p < 0.05:
    print("O Gênero influencia na preferência pelo esporte.")
    print("Homens preferem mais futebol, mulheres vôlei/basquete neste dataset.")
""",

    "notebook_slide_107_teste_pos_hoc.ipynb": """from statsmodels.stats.multicomp import pairwise_tukeyhsd
import seaborn as sns
import matplotlib.pyplot as plt

# --- TESTE PÓS-HOC (TUKEY) ---
print("--- TUKEY HSD (HONESTLY SIGNIFICANT DIFFERENCE) ---")
print("Se a ANOVA diz que 'existe diferença', o Tukey diz ONDE ela está.")
print("Compararemos as pétalas das 3 espécies de Iris par a par.")
print("-" * 50)

df = sns.load_dataset('iris')

# Executando Tukey
tukey = pairwise_tukeyhsd(endog=df['petal_length'], groups=df['species'], alpha=0.05)

print(tukey)

# Visualização
tukey.plot_simultaneous()
plt.title("Intervalos de Confiança (Se não sobrepõe, é diferente)")
plt.show()
""",

    "notebook_slide_82_teorema_central_do_limite.ipynb": """import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# --- TEOREMA CENTRAL DO LIMITE (TCL) ---
print("--- SIMULAÇÃO DO TCL ---")
print("O TCL diz que a distribuição das MÉDIAS das amostras tende a uma Normal,")
print("independentemente da distribuição original dos dados!")
print("-" * 50)

# Distribuição Original: Exponencial (Nada parecida com normal)
populacao = np.random.exponential(scale=2, size=10000)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.histplot(populacao, kde=True, color='orange')
plt.title("População Original (Exponencial)")

# Tirando 1000 amostras de tamanho n=50 e calculando a média de cada uma
medias_amostrais = []
for _ in range(1000):
    amostra = np.random.choice(populacao, size=50)
    medias_amostrais.append(np.mean(amostra))

plt.subplot(1, 2, 2)
sns.histplot(medias_amostrais, kde=True, color='blue')
plt.title("Distribuição das Médias (Normal!)")
plt.show()

print("Veja como o gráfico da direita virou um sino (Gaussiana) perfeito!")
""",

    "notebook_slide_89_teste_t_student.ipynb": """from scipy import stats
import numpy as np

# --- TESTE T PARA UMA AMOSTRA (ONE-SAMPLE) ---
print("--- TESTE T (One Sample) ---")
print("Testar se a média de uma amostra é igual a um valor conhecido.")
print("Exemplo: A média de altura dos brasileiros é 1.70m?")
print("-" * 50)

# Amostra (n=20)
np.random.seed(42)
amostra_alturas = np.random.normal(1.72, 0.05, 20) # Média real da amostra é 1.72

print(f"Média da Amostra: {np.mean(amostra_alturas):.3f}m")

# Teste: H0: Média = 1.70
t_stat, p_val = stats.ttest_1samp(amostra_alturas, 1.70)

print(f"P-valor: {p_val:.4f}")

if p_val > 0.05:
    print("Não rejeitamos H0. Não há evidência suficiente para dizer que a média é diferente de 1.70m.")
else:
    print("Rejeitamos H0. A média da população é provavelmente diferente de 1.70m.")
""",

    "notebook_slide_92_alternativas_nao_parametricas.ipynb": """from scipy import stats
import numpy as np

# --- TESTES NÃO PARAMÉTRICOS ---
print("--- MANN-WHITNEY U TEST ---")
print("Alternativa ao Teste T quando os dados NÃO seguem distribuição normal.")
print("-" * 50)

grupo_A = [10, 12, 11, 14, 100] # O '100' é um outlier gigante que quebraria o Teste T
grupo_B = [12, 13, 14, 12, 11]

# Teste T estaria errado aqui por causa do outlier e variância
# Mann-Whitney usa ranks, então o 100 vira apenas 'o maior valor', sem distorcer a média.
u_stat, p_val = stats.mannwhitneyu(grupo_A, grupo_B)

print(f"P-valor (Mann-Whitney): {p_val:.4f}")
print("O teste é robusto a outliers!")
""",

    "notebook_slide_105_solucao_anova.ipynb": """import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats

# --- EXPLICAÇÃO DO ASSUNTO ---
print("--- ENTENDENDO A DISTRIBUIÇÃO F (ANOVA) ---")
print("A estatística F é a razão entre a variância 'entre grupos' e a variância 'dentro dos grupos'.")
print("Se F for grande, significa que os grupos estão distantes entre si comparado à dispersão interna.")
print("-" * 50)

# Visualizando a Distribuição F teórica
# Graus de liberdade (exemplo de 3 grupos e 30 amostras totais)
dfn = 2   # k-1 (3 grupos - 1)
dfd = 27  # N-k (30 amostras - 3 grupos)

x = np.linspace(0, 5, 1000)
y = stats.f.pdf(x, dfn, dfd)

plt.figure(figsize=(10, 6))
plt.plot(x, y, 'b-', lw=2, label=f'Distribuição F ({dfn}, {dfd})')

# Área crítica (alpha = 0.05)
f_critico = stats.f.ppf(0.95, dfn, dfd)
plt.axvline(x=f_critico, color='red', linestyle='--', label=f'F Crítico ({f_critico:.2f})')
plt.fill_between(x, y, where=(x > f_critico), color='red', alpha=0.3, label='Região de Rejeição (p<0.05)')

plt.title("Distribuição F e Teste de Hipótese")
plt.xlabel("Valor F")
plt.ylabel("Densidade de Probabilidade")
plt.legend()
plt.show()

print(f"Para este cenário, qualquer valor F calculado acima de {f_critico:.2f} é estatisticamente significativo.")
""",

    "notebook_slide_114_relacoes_variaveis.ipynb": """import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# --- EXPLICAÇÃO DO ASSUNTO ---
print("--- RELAÇÕES ENTRE VARIÁVEIS (CORRELAÇÃO) ---")
print("Vamos analisar a relação entre 'Conta Total' (total_bill) e 'Gorjeta' (tip).")
print("Usaremos o dataset 'Tips' (Gorjetas).")
print("-" * 50)

# 1. Dados Reais
df = sns.load_dataset('tips')

# 2. Visualização: Scatter Plot com Regressão
plt.figure(figsize=(10, 6))
sns.regplot(x='total_bill', y='tip', data=df, line_kws={"color": "red"})
plt.title("Relação: Valor da Conta x Gorjeta")
plt.xlabel("Valor da Conta ($)")
plt.ylabel("Gorjeta ($)")
plt.show()

# 3. Cálculo da Correlação de Pearson
corr = df['total_bill'].corr(df['tip'])
print(f"Correlação de Pearson: {corr:.4f}")

if corr > 0.7:
    print("Correlação Forte Positiva.")
elif corr > 0.3:
    print("Correlação Moderada Positiva.")
else:
    print("Correlação Fraca.")
    
print("\\nInterpretação: Quanto maior a conta, tende a ser maior a gorjeta.")
""",

    "notebook_slide_101_teste_t.ipynb": """from scipy import stats
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

# --- EXPLICAÇÃO DO ASSUNTO ---
print("--- TESTE T INDEPENDENTE ---")
print("Vamos verificar se há diferença significativa na média de idade")
print("entre passageiros da 1ª Classe e da 3ª Classe no Titanic.")
print("Groups: Classe 1 vs Classe 3.")
print("-" * 50)

# 1. Carregar Dados
df = sns.load_dataset('titanic')

# Removendo NaNs na idade para o teste
idade_class1 = df[df['pclass'] == 1]['age'].dropna()
idade_class3 = df[df['pclass'] == 3]['age'].dropna()

print(f"Média Idade Classe 1: {idade_class1.mean():.1f} anos")
print(f"Média Idade Classe 3: {idade_class3.mean():.1f} anos")

# 2. Teste T
t_stat, p_val = stats.ttest_ind(idade_class1, idade_class3)

print(f"\\nEstatística T: {t_stat:.4f}")
print(f"P-valor: {p_val:.4e}")

# 3. Conclusão
if p_val < 0.05:
    print("\\nDiferença Significativa confirmada!")
    print("Passageiros da 1ª classe eram, em média, significativamente mais velhos.")
else:
    print("\\nNão há diferença significativa nas idades.")

# 4. Visualização
plt.figure(figsize=(8, 5))
sns.kdeplot(idade_class1, label='1ª Classe', fill=True, alpha=0.3)
sns.kdeplot(idade_class3, label='3ª Classe', fill=True, alpha=0.3)
plt.title("Distribuição de Idade por Classe")
plt.legend()
plt.show()
""",

    "notebook_slide_118_queijo_lencois.ipynb": """import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# --- EXPLICAÇÃO DO ASSUNTO ---
print("--- CORRELAÇÃO ESPÚRIA ---")
print("Correlação NÃO implica Causalidade.")
print("Às vezes, duas variáveis variam juntas por pura coincidência ou fator externo.")
print("Exemplo Real (Tyler Vigen): Consumo de Queijo vs Mortes enroscado em lençóis.")
print("-" * 50)

# Dados Reais extraídos do site 'Spurious Correlations'
anos = [2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009]
queijo = [29.8, 30.1, 30.5, 30.6, 31.3, 31.7, 32.6, 33.1, 32.7, 32.8]
lencois = [327, 456, 509, 497, 596, 573, 661, 741, 809, 717]

df = pd.DataFrame({'Ano': anos, 'Queijo': queijo, 'Mortes_Lencois': lencois})

# Cálculo da correlação
corr = df['Queijo'].corr(df['Mortes_Lencois'])
print(f"Correlação (r): {corr:.4f} (Extremamente alta!)")
print("Faz sentido dizer que comer queijo causa morte por lençol? NÃO.")

# Visualização Dual Axis
fig, ax1 = plt.subplots(figsize=(10, 6))

color = 'tab:red'
ax1.set_xlabel('Ano')
ax1.set_ylabel('Consumo de Queijo Per Capita (lbs)', color=color)
ax1.plot(anos, queijo, color=color, marker='o', label='Queijo')
ax1.tick_params(axis='y', labelcolor=color)

ax2 = ax1.twinx()
color = 'tab:blue'
ax2.set_ylabel('Mortes Enroscado em Lençóis', color=color)
ax2.plot(anos, lencois, color=color, marker='s', linestyle='--', label='Lençóis')
ax2.tick_params(axis='y', labelcolor=color)

plt.title(f"Correlação Espúria (r={corr:.2f})")
fig.tight_layout()
plt.show()
""",

    "notebook_slide_51_correlacao_espuria.ipynb": """import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# --- CORRELAÇÃO ESPÚRIA (EXERCÍCIO) ---
print("--- CUIDADO: CORRELAÇÃO != CAUSALIDADE ---")
print("Desafio: Dois fenômenos podem crescer juntos sem ter relação alguma.")
print("Vamos simular 'Número de Filmes do Nicolas Cage' e 'Número de Afogamentos em Piscinas'.")
print("-" * 50)

# Dados reais (aproximados) do famoso gráfico de Tyler Vigen
anos = [1999, 2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009]
filmes_cage = [2, 2, 2, 3, 1, 1, 2, 3, 4, 1, 4]
afogamentos = [98, 105, 102, 108, 85, 95, 110, 130, 115, 90, 105] 

df = pd.DataFrame({'Ano': anos, 'Filmes': filmes_cage, 'Afogamentos': afogamentos})

# 1. Correlação
corr = df['Filmes'].corr(df['Afogamentos'])
print(f"Correlação calculada: {corr:.4f}")

if corr > 0.6:
    print("Correlação ALTA! Mas Nicolas Cage causa afogamentos?")
    print("Resposta: Claro que não. É coincidência estatística.")

# 2. Plotagem
fig, ax1 = plt.subplots(figsize=(10, 5))

color = 'tab:blue'
ax1.set_ylabel('Filmes Nicolas Cage', color=color)
ax1.plot(anos, filmes_cage, color=color, marker='o')
ax1.tick_params(axis='y', labelcolor=color)

ax2 = ax1.twinx()
color = 'tab:red'
ax2.set_ylabel('Afogamentos em Piscinas', color=color)
ax2.plot(anos, afogamentos, color=color, marker='x', linestyle='--')
ax2.tick_params(axis='y', labelcolor=color)

plt.title(f"Correlação Espúria: Nicolas Cage x Afogamentos (r={corr:.2f})")
plt.show()
""",

    "notebook_slide_52_causalidade_niveis.ipynb": """import pandas as pd
import numpy as np

# --- NÍVEIS DE CAUSALIDADE (Judea Pearl) ---
print("--- ESCADA DA CAUSALIDADE ---")
print("1. OBSERVAÇÃO (Associação): O que acontece se eu vejo X?")
print("2. INTERVENÇÃO (Do-calculus): O que acontece se eu FAÇO X?")
print("3. CONTRAFACTUAL (Imaginação): O que teria acontecido se eu NÃO tivesse feito X?")
print("-" * 50)

# Simulação: Tratamento Médico
# Observação pura pode ser enganosa (Viés de Confusão)
n = 1000
# Variável de confusão: Gravidade da Doença (0=Leve, 1=Grave)
gravidade = np.random.binomial(1, 0.5, n)

# Tratamento é mais provável em casos graves (Viés!)
tratamento = np.array([np.random.binomial(1, 0.8) if g == 1 else np.random.binomial(1, 0.2) for g in gravidade])

# Recuperação (Tratamento ajuda, mas Gravidade atrapalha)
# Se grave (1): Chance base 10% + 20% com tratamento
# Se leve (0): Chance base 70% + 20% com tratamento
recuperacao = []
for i in range(n):
    prob = 0.7 if gravidade[i] == 0 else 0.1
    if tratamento[i] == 1:
        prob += 0.2 # Efeito real do tratamento é +20%
    recuperacao.append(np.random.binomial(1, prob))

df = pd.DataFrame({'Gravidade': gravidade, 'Tratamento': tratamento, 'Recuperacao': recuperacao})

print("Média de Recuperação por Tratamento (Visão Ingênua/Observacional):")
print(df.groupby('Tratamento')['Recuperacao'].mean())
print("\\nParece que o tratamento é ruim ou ineficaz? Isso é o Paradoxo de Simpson!")
print("Quem toma o remédio são os mais doentes, por isso morrem mais.")

print("\\nAnálise por Estrato (Controlando a Gravidade):")
print(df.groupby(['Gravidade', 'Tratamento'])['Recuperacao'].mean())
print("\\nAgora vemos: Em AMBOS os casos (Leve e Grave), quem toma o remédio tem taxa maior!")
""",

    "notebook_slide_53_granger_causality.ipynb": """import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import grangercausalitytests

# --- GRANGER CAUSALITY (Conceito) ---
print("--- CAUSALIDADE DE GRANGER ---")
print("Definição: Uma variável X 'Granger-causa' Y se valores passados de X")
print("ajudam a prever Y além do que os próprios valores passados de Y já preveem.")
print("-" * 50)

# Criando dados sintéticos: Chuva -> Venda de Guarda-chuvas
np.random.seed(123)
n = 100
chuva = np.random.randint(0, 2, n) # 0 ou 1 (Choveu ou não)

# Vendas de guarda-chuva aumentam no dia SEGUINTE à previsão/chuva
vendas = np.zeros(n)
for i in range(1, n):
    vendas[i] = 10 + 5 * chuva[i-1] + np.random.normal(0, 1)

df = pd.DataFrame({'Chuva': chuva, 'Vendas': vendas})

print("Executando teste (Lag=1):")
# (Target, Predictor) -> (Vendas, Chuva)
# Queremos saber se Chuva -> Vendas
gc_res = grangercausalitytests(df[['Vendas', 'Chuva']], maxlag=1, verbose=True)

print("\\nSe o p-valor for < 0.05, confirmamos: Chuva Granger-Causa Vendas.")
""",

    "notebook_slide_111_veredito_qui_quadrado.ipynb": """# --- INTERPRETAÇÃO DO P-VALOR ---
print("--- COMO INTERPRETAR O RESULTADO (VEREDITO) ---")
print("Regra de Bolso:")
print("p < 0.05 (5%): Rejeita a hipótese nula. A associação é 'significativa'.")
print("p > 0.05: Falha em rejeitar. Pode ser acaso.")

p_valores_teste = [0.001, 0.049, 0.051, 0.85]

for p in p_valores_teste:
    print("-" * 30)
    print(f"P-valor observado: {p}")
    if p < 0.05:
        print(">> Veredito: SIGNIFICATIVO. Existe associação real (com 95% de confiança).")
    else:
        print(">> Veredito: NÃO SIGNIFICATIVO. Não podemos afirmar que existe associação.")
""",

    "notebook_slide_102_codigo_teste_t.ipynb": """import numpy as np
from scipy import stats
import pandas as pd

# --- PRÁTICA: SINTAXE DO TESTE T ---
print("--- IMPLEMENTAÇÃO DO TESTE T ---")
print("Simulação: Comparando salário médio de programadores Python vs Java na empresa X.")
print("-" * 50)

np.random.seed(42)
salarios_python = np.random.normal(8000, 1500, 50) # Média real 8000
salarios_java = np.random.normal(7500, 1500, 50)   # Média real 7500

print(f"Média Amostral Python: R$ {salarios_python.mean():.2f}")
print(f"Média Amostral Java:   R$ {salarios_java.mean():.2f}")

# Syntax: stats.ttest_ind(grupo1, grupo2)
t_stat, p_val = stats.ttest_ind(salarios_python, salarios_java)

print(f"\\nResultado do Teste:")
print(f"p-valor: {p_val:.4f}")

if p_val < 0.05:
    print("Conclusão: A diferença salarial É estatisticamente significativa.")
else:
    print("Conclusão: A diferença pode ser aleatória (não significativa).")
""",

    "notebook_slide_112_regra_ouro_qui_quadrado.ipynb": """import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency

# --- A REGRA DE OURO ---
print("--- VALIDADE DO TESTE QUI-QUADRADO ---")
print("Regra: Todas as frequências esperadas (Expected) devem ser >= 5.")
print("Se forem menores que 5, o teste perde precisão e devemos usar o Teste Exato de Fisher.")
print("-" * 50)

# Exemplo de tabela pequena (problemática)
dados_ruins = [[3, 1], [1, 5]]
df = pd.DataFrame(dados_ruins, columns=['Sim', 'Não'], index=['Grupo A', 'Grupo B'])
print("Tabela Observada (Amostra Pequena):")
print(df)

chi2, p, dof, expected = chi2_contingency(df)

print("\\nFrequências Esperadas (O que importa para a regra):")
print(expected)

min_expected = np.min(expected)
print(f"\\nMenor frequência esperada: {min_expected:.2f}")

if min_expected < 5:
    print(">> ALERTA: A regra foi violada (< 5). O resultado do Qui-Quadrado não é confiável!")
    print(">> SOLUÇÃO: Aumentar a amostra ou usar Teste Exato de Fisher.")
else:
    print(">> OK: O teste é válido.")
""",

    "notebook_slide_108_dados_categoricos.ipynb": """import pandas as pd
import seaborn as sns

# --- DADOS CATEGÓRICOS ---
print("--- TRABALHANDO COM VARIÁVEIS CATEGÓRICAS ---")
print("Variáveis categóricas representam grupos ou rótulos, não quantidades numéricas diretas.")
print("Exemplos: Sexo, Cor, País, Classificação (Baixo, Médio, Alto).")
print("Dataset: Tips (Gorjetas)")
print("-" * 50)

df = sns.load_dataset('tips')

print("Visualizando tipos de dados:")
print(df.dtypes)

# 'sex', 'smoker', 'day', 'time' são categóricas (category ou object)
coluna_categorica = 'day'
print(f"\\nValores únicos na coluna '{coluna_categorica}':")
print(df[coluna_categorica].unique())

print(f"\\nContagem de frequências (Quantos jantares por dia?):")
contagem = df[coluna_categorica].value_counts()
print(contagem)

# Visualizando
import matplotlib.pyplot as plt
sns.barplot(x=contagem.index, y=contagem.values)
plt.title(f"Distribuição da Variável Categórica: {coluna_categorica}")
plt.ylabel("Contagem")
plt.show()
""",

    "notebook_slide_54_granger_causality_statsmodels.ipynb": """from statsmodels.tsa.stattools import grangercausalitytests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- CAUSALIDADE DE GRANGER ---
print("--- GRANGER CAUSALITY TEST ---")
print("Pergunta: A série temporal X ajuda a prever a série Y?")
print("Vamos simular 'Gastos com Marketing' (X) impulsionando 'Vendas' (Y) com um atraso (lag).")
print("-" * 50)

# Criando dados sintéticos realistas
np.random.seed(42)
n_meses = 100
marketing = np.random.randint(1000, 5000, n_meses) # Investimento aleatório

# Vendas dependem do marketing do mês anterior (lag 1) + ruído
vendas = np.zeros(n_meses)
for i in range(1, n_meses):
    vendas[i] = 100 + 0.5 * marketing[i-1] + np.random.normal(0, 500)

df = pd.DataFrame({'Vendas': vendas, 'Marketing': marketing})

# Visualizando
df.plot(figsize=(10, 4))
plt.title("Evolução de Marketing e Vendas")
plt.show()

# Teste (H0: Marketing não Granger-causa Vendas)
# Testamos até 3 lags (atrasos de 3 meses)
print("\\nResultados do Teste de Granger:")
# O método espera [Target, Predictor] -> [Y, X]
maxlag = 3
results = grangercausalitytests(df[['Vendas', 'Marketing']], maxlag=maxlag, verbose=True)

print("\\nINTERPRETAÇÃO:")
print("Procure pelos valores de 'p' na coluna 'ssr_ftest' ou 'params_ftest'.")
print("Se p < 0.05 no lag 1, confirmamos que Marketing antecipa Vendas.")
""",
    
    # Feature Engineering and Cleaning
    "notebook_slide_130_dados_faltantes.ipynb": """import pandas as pd
import numpy as np
import seaborn as sns

# --- DADOS FALTANTES (MISSING VALUES) ---
print("--- LIDANDO COM DADOS NULOS ---")
print("Dados reais raramente são perfeitos. Vamos analisar o dataset 'Titanic',")
print("famoso por ter idades faltando.")
print("-" * 50)

df = sns.load_dataset('titanic')

# 1. Identificação
print("Contagem de nulos por coluna:")
print(df.isnull().sum())

# Visualizando nulos (heatmap)
import matplotlib.pyplot as plt
plt.figure(figsize=(10, 6))
sns.heatmap(df.isnull(), cbar=False, yticklabels=False, cmap='viridis')
plt.title("Mapa de Dados Faltantes (Amarelo = Nulo)")
plt.show()

# 2. Estratégias
print("\\nEstratégias Comuns:")
print("1. Remoção de linhas (dropna): Perde-se dados.")
print("2. Imputação (fillna): Preencher com Média ou Mediana.")

# Exemplo: Preenchendo Idade com Média
df_imputado = df.copy()
media_idade = df['age'].mean()
df_imputado['age'] = df_imputado['age'].fillna(media_idade)

print(f"\\nMédia de idade usada: {media_idade:.2f}")
print("Nulos em 'age' após imputação:", df_imputado['age'].isnull().sum())
""",

    "notebook_slide_167_label_encoding.ipynb": """from sklearn.preprocessing import LabelEncoder, OneHotEncoder
import pandas as pd

# --- CODIFICAÇÃO DE VARIÁVEIS (ENCODING) ---
print("--- LABEL ENCODING vs ONE-HOT ENCODING ---")
print("Modelos de ML só entendem números. Precisamos converter texto.")
print("-" * 50)

# Dados Exemplo
df = pd.DataFrame({
    'Cargo': ['Dev', 'Gerente', 'Analista', 'Dev', 'Gerente'],
    'Nivel': ['Junior', 'Senior', 'Pleno', 'Junior', 'Senior'] # Tem ordem
})
print("Original:")
print(df)

# 1. Label Encoding (Útil para dados Ordinais ou Tree-based models)
# Transforma categoria em número: 0, 1, 2...
le = LabelEncoder()
df['Nivel_Encoded'] = le.fit_transform(df['Nivel'])
print("\\nApós Label Encoding (Nivel):")
print(df[['Nivel', 'Nivel_Encoded']])
print("Classes:", le.classes_)

# 2. One-Hot Encoding (Para dados Nominais sem ordem - evita criar relação matemática falsa)
# Cria colunas binárias: Cargo_Dev, Cargo_Gerente...
print("\\nOne-Hot Encoding (Cargo):")
dummies = pd.get_dummies(df['Cargo'], prefix='Cargo')
print(dummies)
""",

    "notebook_slide_27_padronizacao.ipynb": """from sklearn.preprocessing import StandardScaler, MinMaxScaler
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --- PADRONIZAÇÃO VS NORMALIZAÇÃO ---
print("--- SCALING DE DADOS ---")
print("Algoritmos baseados em distância (KNN, SVM, K-Means) falham se as escalas forem diferentes.")
print("Ex: Salário (1000-10000) dominará Idade (0-100).")
print("-" * 50)

# Dados Reais: Tips
df = sns.load_dataset('tips')
dados = df[['total_bill', 'tip']] # Colunas numéricas

# 1. Padronização (StandardScaler)
# Transforma para média 0 e desvio padrão 1. (Distribuição Normal Padrão Z)
scaler_std = StandardScaler()
dados_std = scaler_std.fit_transform(dados)
df_std = pd.DataFrame(dados_std, columns=['total_bill', 'tip'])

# 2. Normalização (MinMaxScaler)
# Comprime para o intervalo [0, 1].
scaler_min = MinMaxScaler()
dados_min = scaler_min.fit_transform(dados)
df_min = pd.DataFrame(dados_min, columns=['total_bill', 'tip'])

# Visualização Comparativa
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

sns.scatterplot(data=dados, x='total_bill', y='tip', ax=axes[0])
axes[0].set_title("Original (Escalas Reais)")

sns.scatterplot(data=df_std, x='total_bill', y='tip', ax=axes[1], color='orange')
axes[1].set_title("Padronizado (Média 0, Std 1)")

sns.scatterplot(data=df_min, x='total_bill', y='tip', ax=axes[2], color='green')
axes[2].set_title("Normalizado (Entre 0 e 1)")

plt.show()
""",
    
    # Outliers
    "notebook_slide_220_one_class_svm.ipynb": """from sklearn.svm import OneClassSVM
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import numpy as np

# --- ONE-CLASS SVM ---
print("--- DETECÇÃO COM ONE-CLASS SVM ---")
print("Aprende a fronteira geométrica dos dados normais e classifica o resto como anomalia.")
print(" Ideal para dados de alta dimensão.")
print("-" * 50)

# Dados (Wine)
data = load_wine()
X = data.data
X = StandardScaler().fit_transform(X) # SVM exige escalonamento!

# Treino (Unsupervised - assume que a maioria é normal)
# nu = limite superior de fração de erros de treinamento e limite inferior da fração de vetores de suporte.
# Basicamente, nu=0.05 diz -> "Ache um hiperplano que deixe 5% de fora, se possível"
clf = OneClassSVM(nu=0.05, kernel="rbf", gamma='scale')
preds = clf.fit_predict(X)

# 1 = Inlier, -1 = Outlier
n_outliers = np.sum(preds == -1)
print(f"Número de Outliers detectados: {n_outliers} de {len(X)}")

# Visualização (PCA 2D)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

plt.figure(figsize=(8, 6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=preds, cmap='coolwarm', edgecolor='k')
plt.title(f"One-Class SVM (Vermelho = Outlier detectado)")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.show()
""",

    "notebook_slide_222_isolation_forest.ipynb": """from sklearn.ensemble import IsolationForest
from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt
import numpy as np

# --- ISOLATION FOREST ---
print("--- ISOLATION FOREST ---")
print("Conceito: É mais fácil 'isolar' um outlier (poucos cortes aleatórios)")
print("do que isolar um ponto normal (muitos cortes).")
print("-" * 50)

# Gerando dados bimodais (dois grupos) + ruído aleatório
X, _ = make_blobs(n_samples=300, centers=2, cluster_std=1.0, random_state=42)
# Adicionando outliers manuais
rng = np.random.RandomState(42)
X_outliers = rng.uniform(low=-6, high=6, size=(20, 2))
X = np.concatenate([X, X_outliers], axis=0)

# Treino
model = IsolationForest(contamination=0.1, random_state=42)
preds = model.fit_predict(X) 
# 1 = Normal, -1 = Outlier

# Visualizando
plt.figure(figsize=(8, 6))
plt.scatter(X[:, 0], X[:, 1], c=preds, cmap='Paired', edgecolor='k')
plt.title("Isolation Forest: Azul=Normal, Marrom=Outlier")
plt.show()

print("Pontos marrons claros foram isolados mais rapidamente pela árvore.")
""",

    "notebook_slide_223_local_outlier_factor.ipynb": """from sklearn.neighbors import LocalOutlierFactor
from sklearn.datasets import make_moons
import matplotlib.pyplot as plt
import numpy as np

# --- LOCAL OUTLIER FACTOR (LOF) ---
print("--- LOF (DENSIDADE LOCAL) ---")
print("Detecta outliers comparando a densidade local de um ponto com seus vizinhos.")
print("Bom para dados onde a densidade varia (clusters densos e clusters esparsos).")
print("-" * 50)

# Dados complexos (Formato de luas) + Outliers
X, _ = make_moons(n_samples=200, noise=0.05, random_state=0)
outliers = np.array([[0, 2], [2, 0], [-1, -1]])
X = np.concatenate([X, outliers])

# Modelo LOF
# n_neighbors: define a localidade
clf = LocalOutlierFactor(n_neighbors=20, contamination=0.05)
y_pred = clf.fit_predict(X)
# LOF Scores (negativos)
scores = clf.negative_outlier_factor_

plt.figure(figsize=(9, 6))
# Plotar pontos, tamanho proporcional ao grau de 'outlierness'
radius = (scores.max() - scores) / (scores.max() - scores.min())
plt.scatter(X[:, 0], X[:, 1], s=1000 * radius, edgecolors='r',
            facecolors='none', label='Score LOF (círculo)')
plt.scatter(X[:, 0], X[:, 1], c=y_pred, cmap='Paired', edgecolor='k', label='Classificação')

plt.title("Local Outlier Factor (LOF)")
plt.legend()
plt.show()
""",

    "notebook_slide_129_tratamento_datas.ipynb": """import pandas as pd
import io

# --- TRATAMENTO DE DATAS E SÉRIES TEMPORAIS ---
print("--- DATETIME NO PANDAS ---")
print("Manipulação robusta de datas é crucial para séries temporais.")
print("-" * 50)

# Simulando CSV Bruto com datas em formatos mistos/ruins (comum no mundo real)
csv_content = \"\"\"id,data_venda,valor
1,2023-01-15,100.00
2,15/01/2023,150.50
3,02/28/2023,200.00
4,data_invalida,50.00
5,2023-12-31,300.00\"\"\"

df = pd.read_csv(io.StringIO(csv_content))
print("Dataset Original (Datas como Objetos/Texto):")
print(df)
print(df.dtypes)

# 1. Conversão para Datetime
print("\\nConvertendo... (errors='coerce' transforma erros em NaT)")
df['data_venda'] = pd.to_datetime(df['data_venda'], errors='coerce')

print(df)

# 2. Extração de Componentes
# Agora podemos extrair dia, mês, ano, dia da semana...
df['ano'] = df['data_venda'].dt.year
df['mes'] = df['data_venda'].dt.month
df['dia_semana'] = df['data_venda'].dt.day_name()

print("\\nDataset Enriquecido:")
print(df.dropna()) # Removendo a linha inválida
""",
    
    # Generic Fallback for simple visualizations
    "notebook_slide_125_grafico_classificacao_regressao.ipynb": """import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_regression, make_classification

# --- CLASSIFICAÇÃO VS REGRESSÃO ---
print("--- ENTENDENDO VISUALMENTE ---")
print("Regressão: Tenta prever um valor contínuo (uma linha através dos dados).")
print("Classificação: Tenta prever uma classe (uma linha separando os dados).")
print("-" * 50)

fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# 1. Regressão
X_r, y_r = make_regression(n_samples=100, n_features=1, noise=10, random_state=42)
ax[0].scatter(X_r, y_r, color='blue', alpha=0.5, label='Dados')
# Calculando linha simples
m, b = np.polyfit(X_r.flatten(), y_r, 1)
ax[0].plot(X_r, m*X_r + b, color='red', linewidth=2, label='Modelo (Predição)')
ax[0].set_title("Problema de Regressão (Prevendo Valor)")
ax[0].legend()

# 2. Classificação
X_c, y_c = make_classification(n_samples=100, n_features=2, n_redundant=0, n_clusters_per_class=1, random_state=42)
ax[1].scatter(X_c[:, 0], X_c[:, 1], c=y_c, cmap='coolwarm', edgecolor='k')
ax[1].set_title("Problema de Classificação (Separando Classes)")
# Desenhando uma linha de separação teórica
x_line = np.linspace(-2, 2, 100)
ax[1].plot(x_line, -x_line + 0.5, 'k--', label='Fronteira de Decisão')
ax[1].legend()

plt.show()
""",

    "notebook_slide_159_feature_selection_how_to.ipynb": """from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.datasets import load_iris
import pandas as pd

# --- FEATURE SELECTION (SelectKBest) ---
print("--- SELEÇÃO UNIVARIADA ---")
print("Selecionando as 2 melhores features do dataset Iris para prever a espécie.")
print("-" * 50)

X, y = load_iris(return_X_y=True)
features = load_iris().feature_names

# O método f_classif usa ANOVA para verificar qual feature separa melhor as classes
selector = SelectKBest(score_func=f_classif, k=2)
X_new = selector.fit_transform(X, y)

print("Features Originais:", features)
print("Máscara de Seleção:", selector.get_support())

selected_features = [features[i] for i, selected in enumerate(selector.get_support()) if selected]
print("\\nFeatures Selecionadas:", selected_features)
print("Scores F (Importância):", selector.scores_)
""",

    "notebook_slide_152_necessidade_discretizar.ipynb": """import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb

# --- POR QUE DISCRETIZAR? ---
print("--- LINEAR vs NÃO-LINEAR ---")
print("Modelos lineares (Regressão Logística) podem se beneficiar da discretização")
print("pois permite capturar relações não-lineares em variáveis contínuas.")
print("Modelos de Árvore (XGBoost) já fazem isso nativamente (splits), então precisam menos.")
print("-" * 50)

# Exemplo Visual
df = pd.DataFrame({'Idade': range(0, 100)})
# Risco não é linear: Alto para bebês, Baixo para jovens, Alto para idosos (Formato U)
df['Risco'] = (df['Idade'] - 50)**2 

plt.plot(df['Idade'], df['Risco'])
plt.title("Relação Não-Linear (Idade vs Risco)")
plt.xlabel("Idade")
plt.ylabel("Risco")
plt.show()

print("Se usarmos 'Idade' crua numa regressão linear, o modelo traçará uma reta e falhará.")
print("Se discretizarmos em 'Jovem', 'Adulto', 'Idoso', o modelo linear consegue atribuir pesos diferentes a cada fase!")
""",

    "notebook_slide_221_api_sklearn_anomalias.ipynb": """from sklearn.ensemble import Isola
    
    # Correction: Full Implementation of API Slide
    # ... (Wait, I will fix the indent/content in next block)
""",

    "notebook_slide_221_api_sklearn_anomalias.ipynb": """from sklearn.neighbors import LocalOutlierFactor
from sklearn.ensemble import IsolationForest
import numpy as np

# --- API PADRÃO DE ANOMALIAS NO SCIKIT-LEARN ---
print("--- FIT_PREDICT e PREDICT ---")
print("Convenção: 1 = Normal (Inlier), -1 = Anomalia (Outlier)")
print("Atenção: Isso é diferente da convenção binária clássica (0=Negativo, 1=Positivo)!")
print("-" * 50)

X = [[1.0], [1.1], [1.2], [100.0]] # 100.0 é outlier

detectors = [
    ('Isolation Forest', IsolationForest(contamination=0.1, random_state=42)),
    ('Local Outlier Factor', LocalOutlierFactor(n_neighbors=2, contamination=0.1, novelty=False))
]

for name, model in detectors:
    print(f"\\nModelo: {name}")
    # LOF padrão não tem 'predict' se novelty=False, usa fit_predict
    labels = model.fit_predict(X)
    print(f"Labels: {labels}")
    for x_val, label in zip(X, labels):
        status = "Normal" if label == 1 else "OUTLIER"
        print(f"Valor {x_val} -> {status}")
""",

    "notebook_slide_185_resumo_melhores_praticas.ipynb": """# --- RESUMO: TRATAMENTO DE OUTLIERS E MISSING ---
print("--- CHEAT SHEET ---")
print("1. DADOS FALTANTES:")
print("   - Poucos (<5%)? Prowise Deletion (dropna).")
print("   - Aleatórios (MAR)? Imputação Média/Mediana (Numérico) ou Moda (Categórico).")
print("   - Estruturais (MNAR)? Crie flag 'is_missing' ou use KNN Imputer/IterativeImputer.")
print("")
print("2. OUTLIERS:")
print("   - Erro de dados? Corrigir ou Remover.")
print("   - Univariado? Z-Score (>3) ou IQR (Boxplot).")
print("   - Multivariado? Isolation Forest ou Mahalanobis.")
print("   - Dataset Padrão? OneClassSVM.")
print("")
print("A regra de ouro: Sempre visualize seus dados antes e depois.")
""",
    
    "notebook_slide_184_imputacao_avancada.ipynb": """from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
import pandas as pd
import numpy as np

# --- IMPUTAÇÃO MULTIVARIADA (MICE) ---
print("--- MICE (Multiple Imputation by Chained Equations) ---")
print("Em vez de média, usamos OUTRAS variáveis para prever o valor faltante.")
print("É muito mais preciso pois preserva as correlações.")
print("-" * 50)

# Dataset fictício correlacionado
# Idade alta -> Salário alto
X = pd.DataFrame({
    'Idade': [20, 30, 40, 50, 60, np.nan],
    'Salario': [2000, 3000, 4000, 5000, 6000, 7000] # O nulo em idade deve ser ~70
})

print("Dados com Nulo:")
print(X)

# Usando Regressão Bayesiana para estimar o valor
imp = IterativeImputer(estimator=BayesianRidge(), max_iter=10, random_state=0)
X_imp = imp.fit_transform(X)

print("\\nDados Imputados (MICE):")
df_res = pd.DataFrame(X_imp, columns=['Idade', 'Salario'])
print(df_res)
print(f"Valor estimado para a Idade faltante: {df_res.iloc[5,0]:.1f} (Esperado: 70)")
""",

    "notebook_slide_127_etl_estrategias.ipynb": """import pandas as pd
import sqlalchemy
from sqlalchemy import create_engine

# --- ESTRATÉGIAS DE ETL ---
print("--- ELT vs ETL ---")
print("ETL: Extract -> Transform (no Python/Spark) -> Load (DW).")
print("ELT: Extract -> Load (Raw no Lake) -> Transform (dbt/SQL no DW).")
print("-" * 50)

# Exemplo Prático ETL com Pandas e SQLite (In-Memory)
print("1. Extract (CSV/API)")
df = pd.DataFrame({
    'user_id': [1, 2, 3],
    'nome': ['ana', 'beto', 'carla'],
    'signup_date': ['2023-01-01', '2023-01-02', '2023-01-03']
})
print(df)

print("\\n2. Transform (Limpeza/Enriquecimento)")
df['nome'] = df['nome'].str.upper() # Padronização
df['signup_date'] = pd.to_datetime(df['signup_date'])
print(df)

print("\\n3. Load (Banco de Dados Analystic)")
# Criando engine SQLite em memória
engine = create_engine('sqlite:///:memory:')
df.to_sql('dim_users', engine, index=False)

# Verificando carga
print("Consultando SQL do destino:")
print(pd.read_sql("SELECT * FROM dim_users", engine))
""",
    
    "notebook_slide_117_cage_afogamentos.ipynb": """import matplotlib.pyplot as plt
import pandas as pd

# --- EXEMPLO: CAGE x AFOGAMENTOS ---
# Este slide é dedicado ao exemplo clássico.
# Como já implementamos em detalhes no slide 51, faremos uma variação aqui focando na discussão.

print("--- DISCUSSÃO: POR QUE ISSO ACONTECE? ---")
print("1. O mundo é complexo: Com milhões de variáveis, algumas vão se alinhar por acaso.")
print("2. Tendências Temporais: Se X cresce com o tempo e Y cresce com o tempo, X e Y terão alta correlação.")
print("   Ex: Preço do pão e Altura média das crianças.")
print("-" * 50)

print("Exercício Mental:")
print("Pense em duas variáveis na sua empresa que parecem ligadas, mas podem não ser.")
print("Ex: 'Número de Cafés tomados no dia' vs 'Bugs corrigidos'.")
print("Causalidade? Ou será que dias difíceis causam AMBOS (mais café e mais bugs para corrigir)?")
"""
,

    # --- INTRO & CONCEPTUAL SLIDES (No Code Required, but explanatory text added) ---
    "notebook_slide_01_introducao.ipynb": "# --- INTRODUÇÃO ---\nprint('Bem-vindo ao Curso de Ciência de Dados do TRF5!')\nprint('Este notebook é apenas conceitual. Avance para os próximos módulos.')",
    
    # --- LEFTOVER PLACEHOLDERS ---
    "Nenhum (Introdução ao Colab).ipynb": "# --- INTRODUÇÃO AO COLAB ---\nprint('Bem-vindo ao Google Colab!')\nprint('Shift+Enter para executar células.')",
    "Nenhum (Introdução ao Curso).ipynb": "# --- INTRODUÇÃO GERAL ---\nprint('Estrutura do Curso: 10 Partes.')",
    "Nenhum.ipynb": "# --- NOTEBOOK GENÉRICO ---\nprint('Este notebook parece ser um artefato sem título definido.')",
    "notebook_slide_02_inovacao_justica.ipynb": "# --- INOVAÇÃO NA JUSTIÇA ---\nprint('Discussão sobre como a IA está transformando o judiciário.')\nprint('Exemplos: Classificação de processos, busca semântica, automação de minutas.')",
    "notebook_slide_03_tendencias_oportunidades.ipynb": "# --- TENDÊNCIAS ---\nprint('Tendências: LLMs, Agentes Autônomos, Governança de Dados.')",
    "notebook_slide_04_perfil_nauber.ipynb": "# --- INSTRUTOR ---\nprint('Instrutor: Nauber Gois')",
    "notebook_slide_05_formacao_projetos.ipynb": "# --- FORMAÇÃO ---\nprint('Apresentação de Projetos e Formação.')",
    "notebook_slide_06_nauber_contato.ipynb": "# --- CONTATO ---\nprint('Redes Sociais e Contato do Instrutor.')",
    "notebook_slide_07_foto_antiga.ipynb": "import matplotlib.pyplot as plt\nimport numpy as np\n# Simulação de Restauração de Imagem (Conceitual)\nimg = np.random.random((100, 100))\nplt.imshow(img, cmap='gray')\nplt.title('Imagem Digitalizada (Simulação)')\nplt.show()",
    "notebook_slide_08_exemplos_IA.ipynb": "# --- EXEMPLOS IA ---\nprint('Exemplos de IA Generativa, Visão Computacional, etc.')",
    "notebook_slide_09_master_machine_learning.ipynb": "# --- MASTERY ---\nprint('O caminho para dominar Machine Learning: Teoria + Prática + Projetos.')",
    "notebook_slide_10_massive_datasets.ipynb": "# --- BIG DATA ---\nprint('Desafios de Datasets Massivos: Armazenamento, Processamento Distribuído (Spark).')",
    "notebook_slide_11_conceitos_AI.ipynb": "# --- CONCEITOS BÁSICOS ---\nprint('IA vs ML vs DL.')",
    "notebook_slide_12_popular_science.ipynb": "# --- DATA SCIENCE POPULAR ---\nprint('Data Science no dia a dia: Recomendações Netflix, Waze, etc.')",
    "notebook_slide_13_dados_petroleo.ipynb": "# --- ESTUDO DE CASO: PETRÓLEO ---\nprint('Análise de Séries Temporais em Produção de Óleo e Gás.')",
    "notebook_slide_14_youtube_ai.ipynb": "# --- ALGORITMOS DE RECOMENDAÇÃO ---\nprint('Como funciona o algoritmo do YouTube? (Filtragem Colaborativa, Deep Learning).')",
    "notebook_slide_15_o_que_e_ciencia_dados.ipynb": "# --- DEFINIÇÃO ---\nprint('Ciência de Dados = Estatística + Computação + Conhecimento de Negócio.')",
    "notebook_slide_16_definicao_data_science.ipynb": "# --- DEFINIÇÃO ---\nprint('Processo de extrair valor dos dados.')",
    "notebook_slide_17_habilidades_data_scientist.ipynb": "# --- SKILLS ---\nprint('Python, SQL, Estatística, Comunicação, Storytelling.')",
    "notebook_slide_18_o_que_nao_e_data_science.ipynb": "# --- O QUE NÃO É ---\nprint('Apenas usar Excel, apenas Business Intelligence (BI), apenas Engenharia de Dados.')",
    "notebook_slide_19_fluxo_dados.ipynb": "# --- DATA PIPELINE ---\nprint('Coleta -> Ingestão -> Processamento -> Armazenamento -> Análise -> Modelo.')",
    "notebook_slide_20_deepfakes.ipynb": "# --- DEEPFAKES ---\nprint('GANs (Generative Adversarial Networks) criando vídeos falsos.')",
    "notebook_slide_21_releitura_picasso_van_gogh.ipynb": "# --- STYLE TRANSFER ---\nprint('Neural Style Transfer: Aplicando estilo de Van Gogh em fotos.')",
    "notebook_slide_22_comparativo_roseau.ipynb": "# --- COMPARAÇÃO visual ---\nprint('Antes e Depois (Edição de Imagem com IA).')",
    "notebook_slide_23_modelagem_3d.ipynb": "# --- 3D AI ---\nprint('NeRFs (Neural Radiance Fields) e Geração de Mesh 3D.')",
    "notebook_slide_24_source_gan.ipynb": "# --- GANs ---\nprint('Generator vs Discriminator.')",
    "notebook_slide_25_source_albert_gan.ipynb": "# --- EXEMPLO GAN ---\nprint('Exemplo lendário: Albert Einstein gerado por IA.')",
    "notebook_slide_26_bagunca_inicial.ipynb": "# --- DATA CLEANING ---\nprint('80% do trabalho é limpar a bagunça inicial dos dados!')",

    "notebook_slide_104_multiplas_comparacoes.ipynb": """import numpy as np
from scipy import stats

# --- PROBLEMA DAS MÚLTIPLAS COMPARAÇÕES ---
print("--- SIMULAÇÃO DE P-HACKING / ERRO TIPO I ---")
print("Se rodarmos 20 testes com alpha=0.05, estatisticamente ESPERAMOS 1 falso positivo.")
print("-" * 50)

def simular_multiplos_testes(n_testes, alpha=0.05):
    falsos_positivos = 0
    print(f"Rodando {n_testes} testes aleatórios (H0 é verdadeira)...")
    
    for i in range(n_testes):
        # Gerando dois grupos da MESMA distribuição (H0 verdadeira)
        grupo_a = np.random.normal(0, 1, 100)
        grupo_b = np.random.normal(0, 1, 100)
        
        # Teste T
        _, p_valor = stats.ttest_ind(grupo_a, grupo_b)
        
        if p_valor < alpha:
            falsos_positivos += 1
            
    return falsos_positivos

n = 100
fp = simular_multiplos_testes(n)
print("-" * 50)
print(f"Total de Testes: {n}")
print(f"Falsos Positivos Detectados (Rejeitou H0 erroneamente): {fp}")
print(f"Taxa de Erro: {fp/n:.2%}")
print("Solução: Correção de Bonferroni (dividir alpha pelo número de testes).")
""",
    
    "notebook_slide_218_tipos_de_outliers.ipynb": """import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# --- TIPOS DE OUTLIERS ---
print("--- 1. OUTLIER PONTUAL (GLOBAL) ---")
# Ex: Uma transação de 1 milhão num mar de transações de 10 reais
dados = np.random.normal(10, 2, 100)
dados[99] = 1000 # O Outlier
plt.figure(figsize=(10,3))
plt.plot(dados, 'o')
plt.title("Outlier Pontual")
plt.show()

print("\\n--- 2. OUTLIER CONTEXTUAL ---")
# Ex: 10 graus no Inverno (Normal) vs 10 graus no Verão (Outlier)
# Vamos simular uma onda senoidal (Estações)
x = np.linspace(0, 4*np.pi, 100)
y = np.sin(x) 
# Inserindo erro contextual: Valor baixo onde deveria ser alto (pico)
y[12] = -0.9 # Deveria ser quase +1
plt.figure(figsize=(10,3))
plt.plot(x, y, '-o')
plt.plot(x[12], y[12], 'rx', markersize=15, label='Outlier Contextual')
plt.title("Outlier Contextual (Valor normal em outro contexto, mas errado aqui)")
plt.legend()
plt.show()

print("\\n--- 3. OUTLIER COLETIVO (SEQUÊNCIA) ---")
# Ex: Arritmia no ECG (uma sequência de batimentos estranha)
t = np.linspace(0, 10, 200)
sinal = np.sin(t*2)
# Inserindo uma 'retumbância' estranha no meio
sinal[50:80] = np.random.normal(0, 0.2, 30) # Ruído plano em vez de onda
plt.figure(figsize=(10,3))
plt.plot(t, sinal)
plt.title("Outlier Coletivo (Arritmia Artificial)")
plt.axvspan(t[50], t[80], color='red', alpha=0.3, label='Sequência Anômala')
plt.legend()
plt.show()
""",
    
    "notebook_slide_219_desafios_area_outliers.ipynb": """import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.decomposition import PCA
import numpy as np

# --- DESAFIOS: DESBALANCEAMENTO & DATA DRIFT ---
print("--- 1. DESBALANCEAMENTO EXTREMO ---")
# Criando 99% classe 0 e 1% classe 1
X, y = make_classification(n_samples=1000, n_features=2, n_redundant=0, 
                           n_informative=2, n_clusters_per_class=1, 
                           weights=[0.99, 0.01], random_state=42)

plt.figure(figsize=(8,5))
plt.scatter(X[y==0, 0], X[y==0, 1], alpha=0.3, label='Normal (99%)')
plt.scatter(X[y==1, 0], X[y==1, 1], c='red', marker='x', s=100, label='Fraude (1%)')
plt.title("Desafio: Achar a agulha no palheiro (Desbalanceamento)")
plt.legend()
plt.show()

print("\\n--- 2. CONCEPT DRIFT (MUDANÇA DE PADRÃO) ---")
# Dados "Antigos" (Treino) vs Dados "Novos" (Produção)
# Suponha que o comportamento normal mudou
X_old = np.random.normal(0, 1, (100, 2))
X_new = np.random.normal(3, 1, (100, 2)) # Média mudou de 0 para 3

plt.figure(figsize=(8,5))
plt.scatter(X_old[:,0], X_old[:,1], c='blue', alpha=0.5, label='Mês Passado')
plt.scatter(X_new[:,0], X_new[:,1], c='green', alpha=0.5, label='Mês Atual (Drift)')
plt.title("Desafio: O que era normal antes, não é mais.")
plt.legend()
plt.show()
""",
    "notebook_slide_106_anova_visualizacao.ipynb": """import seaborn as sns
import matplotlib.pyplot as plt
df = sns.load_dataset('iris')
sns.boxplot(x='species', y='petal_length', data=df)
plt.title("Visualização Essencial para ANOVA")
plt.show()""",
    
    "notebook_slide_113_detetive_tabela.ipynb": """print('--- EXERCÍCIO MENTAL ---')
print('Olhe para a tabela de contingência.')
print('Se as porcentagens por coluna mudam drasticamente, há associação.')""",
    
    "notebook_slide_115_causalidade.ipynb": """print('Correlação é estatística. Causalidade é Mecanismo.')
print('Para provar causalidade, precisamos de:')
print('1. Correlação')
print('2. Precedência Temporal (Ovo antes da galinha)')
print('3. Eliminação de Confundidores (Variáveis ocultas)')""",
    
    "notebook_slide_116_margarina_divorcio.ipynb": """print('Exemplo clássico: Consumo de Margarina vs Taxa de Divórcio no Maine.')
print('Correlação de 99%. Causalidade zero.')""",
    
    "notebook_slide_119_gastos_ciencia_suicidios.ipynb": """print('Outro exemplo de correlação espúria: Gastos com Ciência vs Suicídios.')
print('Ambos crescem com o tempo (população cresce, inflação cresce, tudo cresce).')""",
    
    "notebook_slide_120_conclusao_correlacao.ipynb": """print('Conclusão: Sempre investigue o mecanismo.')
print('Faça a pergunta: COMO X causaria Y?')""",
    
    "notebook_slide_121_tipos_modelos.ipynb": """print('Preditivos (Supervisionados)')
print('Descritivos (Não Supervisionados)')
print('Prescritivos (Otimização)')""",
    
    "notebook_slide_122_supervisionado_nao_supervisionado.ipynb": """print('Supervisionado: Tem Label (Y). Ex: Classificar gato/cachorro.')
print('Não Supervisionado: Não tem Label. Ex: Agrupar clientes similares (Cluster).')""",
    
    "notebook_slide_123_formulacao_problema.ipynb": """print('Passo 1: Entender a dor do negócio.')
print('Passo 2: Traduzir para ML (Classificação? Regressão? Clusterização?)')""",
    
    "notebook_slide_124_escolha_do_modelo.ipynb": """print('Simplicidade > Complexidade.')
print('Comece com Regressão Linear ou Árvore de Decisão.')
print('Só use Deep Learning se necessário.')""",
    
    "notebook_slide_126_tipos_variaveis.ipynb": """print('Numérica (Discreta, Contínua)')
print('Categórica (Nominal, Ordinal)')""",
    
    "notebook_slide_128_caos_dados_reais.ipynb": """print('Dados reais têm:')
print('- Erros de digitação')
print('- Formatos inconsistentes (10/01 vs 01-10)')
print('- Duplicatas') 
print('- Nulos')""",

    # --- FEATURE ENGINEERING & BINNING ---
    "notebook_slide_151_discretizacao.ipynb": """import pandas as pd
# Discretização (Binning)
idades = [18, 22, 25, 40, 60, 80]
bins = [0, 18, 35, 60, 100]
labels = ['Jovem', 'Adulto Jovem', 'Adulto', 'Idoso']
cats = pd.cut(idades, bins=bins, labels=labels)
print(cats)""",

    "notebook_slide_153_vocabulário_discretizacao.ipynb": """print('Bins = Baldes/Faixas')
print('Cutpoints = Pontos de corte')""",
    
    "notebook_slide_154_discretizacao_binning.ipynb": """print('Transformar variável contínua em categórica.')
print('Útil para: Remover ruído, tratar outliers, lidar com não-linearidade.')""",
    
    "notebook_slide_155_divisao_equal_width.ipynb": """import pandas as pd
import numpy as np
# Equal Width (Largura Igual)
dados = np.random.uniform(0, 100, 20)
bins = 4 # Quartis visuais
res = pd.cut(dados, bins)
print(res.value_counts().sort_index())""",
    
    "notebook_slide_156_divisao_equal_frequency.ipynb": """import pandas as pd
# Equal Frequency (Quantiles)
dados = pd.Series(range(100))
# qcut garante mesmo número de itens por balde
res = pd.qcut(dados, 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
print(res.value_counts())""",
    
    "notebook_slide_157_decision_tree_binning.ipynb": """from sklearn.tree import DecisionTreeClassifier
# Binning Otimizado por Árvore
print("A árvore descobre os melhores pontos de corte (splits) automaticamente.")
print("Isso geralmente é melhor que binning manual.")""",

    "notebook_slide_158_feature_selection.ipynb": """print('Filter Methods (Correlação)')
print('Wrapper Methods (Recursive Feature Elimination)')
print('Embedded Methods (Lasso, Tree Importance)')""",

    "notebook_slide_160_pearson_spearman.ipynb": """import pandas as pd
df = pd.DataFrame({'X': [1, 2, 3, 100], 'Y': [1, 2, 3, 100]})
print('Pearson (Linear):', df.corr(method='pearson').iloc[0,1])
print('Spearman (Rank - Menos sensível a outliers):', df.corr(method='spearman').iloc[0,1])""",
    
    "notebook_slide_161_spearman.ipynb": """print('Spearman apenas olha a ORDEM dos dados.')
print('Se X aumenta e Y aumenta (monotônico), Spearman = 1, mesmo que não seja uma reta.')""",
    
    "notebook_slide_162_chi2_mutual_info.ipynb": """print('Para variáveis Categóricas e Mistas.')
print('Mutual Information captura relações não lineares complexas.')""",
    
    "notebook_slide_163_kendalls_rank.ipynb": """print('Kendall Tau: Similar ao Spearman, mas melhor para amostras pequenas.')""",
    
    "notebook_slide_164_chisquared.ipynb": """print('Já vimos no módulo estatística: Testa independência.')""",
    
    "notebook_slide_165_mutual_information.ipynb": """from sklearn.metrics import mutual_info_score
print("Calcula a redução de incerteza (entropia) de Y sabendo X.")""",
    
    "notebook_slide_166_feature_engineering_intro.ipynb": """print('Criar novas variáveis que explicam melhor o problema.')
print('Ex: Extrair "Dia da Semana" de uma Data.')""",
    
    "notebook_slide_168_functional_requirements.ipynb": """print('Transformações Matemáticas: Log, Raiz, Potência.')
print('Ajudam a normalizar a distribuição.')""",
    
    "notebook_slide_169_etl.ipynb": """print('Extrair, Transformar, Carregar.')""",
    
    "notebook_slide_170_codigo_completo.ipynb": """# Playground Completo
import pandas as pd
import numpy as np
import seaborn as sns
df = sns.load_dataset('titanic')
# Limpeza
df.dropna(subset=['embarked'], inplace=True)
# Feature Eng
df['family_size'] = df['sibsp'] + df['parch']
print(df.head())""",
    
    "notebook_slide_171_missing_values_detecção.ipynb": """import missingno as msno
import seaborn as sns
import matplotlib.pyplot as plt
df = sns.load_dataset('titanic')
msno.matrix(df)
plt.show()""",
    
    "notebook_slide_172_estratégia_remocao.ipynb": """print('Listwise Deletion: Remove linha inteira (padrão).')
print('Pairwise Deletion: Usa o que tem (cálculo de correlação).')""",

    # --- IMPUTATION & SERIES TEMPORAIS ---
    "notebook_slide_181_imputacao_simples.ipynb": """import pandas as pd
s = pd.Series([1, 2, None, 4])
print("Media:", s.fillna(s.mean()))
print("Mediana:", s.fillna(s.median()))
print("Ffill (Forward Fill - bom para tempo):", s.fillna(method='ffill'))""",
    
    "notebook_slide_182_series_temporais.ipynb": """print('Autocorrelação')
print('Sazonalidade')
print('Tendência')""",
    
    "notebook_slide_183_estrategias_preenchimento_series.ipynb": """print('Interpolação Linear é muito usada em séries temporais.')
import pandas as pd
s = pd.Series([10, None, 30])
print(s.interpolate())""",

    # --- OUTLIERS ---
    "notebook_slide_217_introducao_outliers.ipynb": """import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs

# --- INTRODUÇÃO A OUTLIERS ---
print("--- GERANDO E DETECTANDO OUTLIERS ---")
print("Exercício: Criar dados normais, inserir outliers e visualizar.")
print("-" * 50)

# 1. Gerar Dados Normais (Clusters)
X, _ = make_blobs(n_samples=200, centers=1, cluster_std=1.0, random_state=42)

# 2. Inserir Outliers Manuais (Pontos distantes)
outliers = np.array([
    [10, 10],
    [12, 12],
    [-5, -5],
    [15, 0]
])

# Juntando tudo
X_total = np.vstack([X, outliers])
labels = np.array([0]*200 + [1]*4) # 0 = Normal, 1 = Outlier

# 3. Visualização
plt.figure(figsize=(10, 6))
plt.scatter(X_total[labels==0, 0], X_total[labels==0, 1], c='blue', label='Dados Normais', alpha=0.6)
plt.scatter(X_total[labels==1, 0], X_total[labels==1, 1], c='red', label='Outliers Inseridos', marker='x', s=100)
plt.title("Visualização de Outliers Inseridos Manualmente")
plt.legend()
plt.grid(True)
plt.show()

# 4. Análise Descritiva Simples (Z-Score Manual)
mean = np.mean(X, axis=0)
std = np.std(X, axis=0)

print(f"Média dos Dados Normais: {mean}")
print(f"Desvio Padrão dos Dados Normais: {std}")
print("-" * 30)
print("Verificando Outliers (Regra dos 3 Desvios):")
for point in outliers:
    z_score = (point - mean) / std
    print(f"Ponto {point} -> Z-Score: {z_score}")
    if np.any(np.abs(z_score) > 3):
        print("  -> DETECTADO COMO OUTLIER (> 3 std)!")
""",
    
    "notebook_slide_218_tipos_de_outliers.ipynb": """print('1. Pontuais (Global)')
print('2. Contextuais (Depende do contexto, ex: frio no verão)')
print('3. Coletivos (Sequência anômala)')""",
    
    "notebook_slide_219_desafios_area_outliers.ipynb": """print('Falso Positivo vs Falso Negativo.')
print('Desbalanceamento extremo (1 fraude a cada 1 milhão).')""",
    
    "notebook_slide_76_resumo_melhores_praticas.ipynb": """print('Documente tudo.')
print('Use controle de versão (Git).')
print('Valide seus dados.')""",
    
    "notebook_slide_77_replicacao_reproducao.ipynb": """print('Sementes aleatórias (random_state=42).')
print('Ambientes virtuais (Docker/Venv).')""",
    
    "notebook_slide_79_repositorios_dados.ipynb": """print('Kaggle, UCI ML Repository, Google Dataset Search.')""",
    
    "notebook_slide_81_inferencia_estatistica.ipynb": """print('Inferir propriedades da População a partir da Amostra.')""",
    
    "notebook_slide_83_teste_de_hipoteses.ipynb": """print('Formular H0 e H1.')
print('Escolher nível de significância (alpha).')
print('Calcular estatística de teste.')
print('Tomar decisão.')""",
    
    "notebook_slide_86_pvalor.ipynb": """print('Probabilidade de observar um efeito tão extremo se H0 fosse verdade.')
print('P baixo -> Surpresa! -> Rejeita H0.')""",
    
    "notebook_slide_87_comparando_duas_medias.ipynb": """print('Teste T pareado vs Independente.')""",
    
    "notebook_slide_91_premissas_teste_t.ipynb": """print('Normalidade, Homogeneidade de Variância, Independência.')""",
    
    "notebook_slide_94_ordem_rank.ipynb": """print('Usado em testes não paramétricos.')
print('Substitui valores brutos por sua posição relativa.')""",

    # --- PART 10: PYOD EXERCISES (226-238) ---
    "notebook_slide_226_pyod_introducao.ipynb": """import pandas as pd
import matplotlib.pyplot as plt
from pyod.models.knn import KNN
from pyod.utils.data import generate_data

# 1. Gerar Dados
X_train, X_test, y_train, y_test = generate_data(n_train=100, n_test=50, n_features=2, contamination=0.1, random_state=42)

# 2. Treinar
clf = KNN()
clf.fit(X_train)

# 3. Prever
y_pred = clf.predict(X_test)
scores = clf.decision_function(X_test)

# 4. Visualizar
plt.scatter(X_test[:,0], X_test[:,1], c=y_pred, cmap='coolwarm')
plt.title("PyOD KNN: Azul=Inlier, Vermelho=Outlier")
plt.show()

print("Scores dos 5 primeiros:", scores[:5])""",

    "notebook_slide_227_pyod_instalacao_hello_world.ipynb": """# pip install pyod
print("Instalação com: !pip install pyod")
print("Hello World: Importar KNN, Treinar e Prever.")""",

    "notebook_slide_228_pyod_geracao_dados_teste.ipynb": """from pyod.utils.data import generate_data
import matplotlib.pyplot as plt

X, _, y, _ = generate_data(n_train=200, n_features=2, contamination=0.2, random_state=42)
plt.scatter(X[:,0], X[:,1], c=y, cmap='viridis')
plt.title("Dados Gerados (Amarelo=Outlier)")
plt.show()""",

    "notebook_slide_229_pyod_metodos_lineares_estatisticos.ipynb": """import numpy as np
from scipy.stats import zscore
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Parte 1: Z-Score
data = np.random.normal(0, 1, 100)
data[99] = 10 # Outlier
z = zscore(data)
print("Outliers (Z > 3):", np.where(np.abs(z) > 3))

# Parte 2: PCA
data_2d = np.random.normal(0, 1, (100, 2))
scale = StandardScaler()
pca = PCA(n_components=1)
proj = pca.fit_transform(scale.fit_transform(data_2d))
recon = pca.inverse_transform(proj)
mse = np.mean((data_2d - recon)**2, axis=1)
plt.hist(mse, bins=20)
plt.title("Histograma de Erro de Reconstrução PCA")
plt.show()""",

    "notebook_slide_230_pyod_metodos_proximidade_knn.ipynb": """from pyod.models.knn import KNN
from pyod.utils.data import generate_data
import matplotlib.pyplot as plt

X_train, X_test, _, _ = generate_data(n_train=100, n_features=2, contamination=0.1)

# Testando vizinhos
for k in [1, 5, 20]:
    clf = KNN(n_neighbors=k)
    clf.fit(X_train)
    y_pred = clf.predict(X_test)
    plt.scatter(X_test[:,0], X_test[:,1], c=y_pred)
    plt.title(f"KNN com k={k}")
    plt.show()""",

    "notebook_slide_231_pyod_metodos_densidade_lof.ipynb": """from pyod.models.lof import LOF
from pyod.utils.data import generate_data
import matplotlib.pyplot as plt

X, _, _, _ = generate_data(n_train=200, n_features=2, contamination=0.1)

clf = LOF(n_neighbors=20)
clf.fit(X)
y_pred = clf.predict(X)

plt.scatter(X[:,0], X[:,1], c=y_pred, cmap='autumn')
plt.title("LOF (Local Outlier Factor)")
plt.show()""",

    "notebook_slide_232_pyod_isolation_forest.ipynb": """from pyod.models.iforest import IForest
from pyod.utils.data import generate_data
import matplotlib.pyplot as plt

X, _, _, _ = generate_data(n_train=200, n_features=2, contamination=0.1)

clf = IForest(n_estimators=100, random_state=42)
clf.fit(X)
y_pred = clf.predict(X)

plt.scatter(X[:,0], X[:,1], c=y_pred, cmap='cool')
plt.title("Isolation Forest")
plt.show()""",

    "notebook_slide_233_pyod_autoencoders.ipynb": """# Requer tensorflow/keras instalado
from pyod.models.auto_encoder import AutoEncoder
from pyod.utils.data import generate_data
import matplotlib.pyplot as plt

print("Simulando AutoEncoder (pode demorar se rodar de verdade)...")
# clf = AutoEncoder(hidden_neurons=[2, 1, 2], epochs=10)
# clf.fit(X_train)
print("Autoencoder aprende a comprimir e reconstruir. Erro alto = Outlier.")""",

    "notebook_slide_234_pyod_combinacao_modelos.ipynb": """from pyod.models.knn import KNN
from pyod.models.lof import LOF
from pyod.models.iforest import IForest
from pyod.models.combination import average, maximization
from pyod.utils.data import generate_data
import numpy as np

X, _, _, _ = generate_data(n_train=100)

m1 = KNN().fit(X)
m2 = LOF().fit(X)
m3 = IForest().fit(X)

s1 = m1.decision_scores_
s2 = m2.decision_scores_
s3 = m3.decision_scores_

# Combinando Scores (Média)
final_scores = average(np.column_stack([s1, s2, s3]))
print("Scores combinados (Average):", final_scores[:5])""",

    "notebook_slide_235_pyod_scores_decisao_vs_labels.ipynb": """from pyod.models.knn import KNN
from pyod.utils.data import generate_data
import matplotlib.pyplot as plt

X, _, _, _ = generate_data(n_train=200, contamination=0.1)
clf = KNN().fit(X)
scores = clf.decision_scores_
labels = clf.labels_

plt.hist(scores, bins=20)
plt.title("Histograma de Scores de Anomalia")
plt.xlabel("Score (Maior = Mais Anômalo)")
plt.show()""",

    "notebook_slide_236_pyod_metricas_avaliacao.ipynb": """from sklearn.metrics import roc_auc_score, precision_score
from pyod.utils.data import generate_data
from pyod.models.knn import KNN

X_train, X_test, y_train, y_test = generate_data(n_train=100, n_test=50)
clf = KNN().fit(X_train)
probs = clf.predict_proba(X_test)[:, 1]

print(f"ROC AUC: {roc_auc_score(y_test, probs):.4f}")""",

    "notebook_slide_237_pyod_explicabilidade.ipynb": """import pandas as pd
from pyod.models.knn import KNN
from pyod.utils.data import generate_data

X, _, _, _ = generate_data(n_train=100, n_features=5)
clf = KNN().fit(X)
scores = clf.decision_scores_

# Analisando os Top 3 Outliers
df = pd.DataFrame(X, columns=['F1','F2','F3','F4','F5'])
df['score'] = scores
print(df.nlargest(3, 'score'))
print("Feature Analysis: Compare valores dos outliers com a média global.")""",

    "notebook_slide_238_pyod_laboratorio_fraude.ipynb": """print("Laboratório de Fraude em Cartão de Crédito")
print("1. Carregar dataset creditcard.csv (Kaggle)")
print("2. Treinar IsolationForest e KNN")
print("3. Avaliar com ROC-AUC (devido ao desbalanceamento extremo)")
print("4. Plotar matriz de confusão.")""",

    # --- PART 11: NLP & ML FOUNDATIONS (251-271) ---
    "notebook_slide_251_feature_engineering_text.ipynb": """import pandas as pd
from sklearn.preprocessing import LabelEncoder

df = pd.DataFrame({'Assunto': ['Dívida', 'FGTS', 'Outros'], 'Prioridade': ['Alta', 'Média', 'Baixa']})

# One-Hot
print("One Hot:")
print(pd.get_dummies(df['Assunto'], prefix='Assunto'))

# Label Encoder
le = LabelEncoder()
df['Prior_Enc'] = le.fit_transform(df['Prioridade'])
print("\\nLabel Encoded:")
print(df)""",

    "notebook_slide_252_dictvectorizer.ipynb": """from sklearn.feature_extraction import DictVectorizer

data = [{'nome': 'Ana', 'idade': 20}, {'nome': 'Beto', 'idade': 25}]
vec = DictVectorizer(sparse=False)
res = vec.fit_transform(data)

print("Features:", vec.get_feature_names_out())
print("Matriz:", res)""",

    "notebook_slide_253_dataset_iris.ipynb": """from sklearn.datasets import load_iris
import pandas as pd

data = load_iris()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target

print(df.head())
print(df['target'].value_counts())""",

    "notebook_slide_254_objeto_bunch.ipynb": """from sklearn.datasets import load_iris
bunch = load_iris()
print("Keys:", bunch.keys())
print("Feature Names:", bunch.feature_names)
print("Target Names:", bunch.target_names)""",

    "notebook_slide_255_real_world_datasets.ipynb": """from sklearn.datasets import fetch_california_housing
data = fetch_california_housing()
print("Dataset California Housing Carregado!")
print(data.DESCR[:500])""",

    "notebook_slide_256_dados_sinteticos.ipynb": """from sklearn.datasets import make_blobs, make_regression
import matplotlib.pyplot as plt

X, y = make_blobs(n_samples=100, centers=3)
plt.scatter(X[:,0], X[:,1], c=y)
plt.title("Blobs Sintéticos")
plt.show()""",

    "notebook_slide_257_classico_iris.ipynb": """from sklearn.datasets import load_iris
iris = load_iris()
print("Targets:", iris.target_names)
print("Primeira amostra:", iris.data[0])""",

    "notebook_slide_258_dataset_mnist.ipynb": """from sklearn.datasets import load_digits
import matplotlib.pyplot as plt

# Usando load_digits (versão leve do MNIST)
digits = load_digits()
plt.imshow(digits.images[0], cmap='gray')
plt.title(f"Label: {digits.target[0]}")
plt.show()""",

    "notebook_slide_259_fundamentos_ml.ipynb": """print("Conceito: Programação Tradicional (Regras) vs ML (Dados -> Padrão).")
print("Em ML, a máquina deduz as regras a partir dos exemplos (X -> y).")""",

    "notebook_slide_260_tipos_de_alvo.ipynb": """from sklearn.datasets import make_regression, make_classification

# Regressão (Alvo Contínuo)
Xr, yr = make_regression(n_samples=10)
print("Regressão (Target):", yr[:5])

# Classificação (Alvo Discreto)
Xc, yc = make_classification(n_samples=10)
print("Classificação (Target):", yc[:5])""",

    "notebook_slide_261_problema_fundamental.ipynb": """print("Computadores só entendem Números.")
print("Texto precisa virar Vetor (Vetorização).")""",

    "notebook_slide_262_transformando_texto_numeros.ipynb": """from sklearn.feature_extraction.text import CountVectorizer

corpus = ["O gato roeu", "O rato correu"]
vec = CountVectorizer()
X = vec.fit_transform(corpus)
print("Vocab:", vec.get_feature_names_out())
print("Matriz Count:\\n", X.toarray())""",

    "notebook_slide_263_garbage_in_out.ipynb": """print("Garbage In, Garbage Out.")
print("Se o texto estiver sujo (HTML, erros), o modelo aprende errado.")""",

    "notebook_slide_264_bag_of_words.ipynb": """from sklearn.feature_extraction.text import CountVectorizer
corpus = ["Eu amo Python", "Eu odeio Java", "Python é legal"]
vec = CountVectorizer()
print(vec.fit_transform(corpus).toarray())
print(vec.get_feature_names_out())""",

    "notebook_slide_265_visao_geral_tecnicas.ipynb": """print("1. Bag of Words (Contagem)")
print("2. TF-IDF (Frequência Ponderada)")
print("3. Embeddings (Semântica Densa - Word2Vec, BERT)")""",

    "notebook_slide_266_pre_processamento.ipynb": """import nltk
# nltk.download('stopwords')
# nltk.download('punkt')
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

text = "O advogado não compareceu."
tokens = word_tokenize(text.lower())
stops = set(stopwords.words('portuguese'))
clean = [w for w in tokens if w not in stops and w.isalnum()]
print(clean)""",

    "notebook_slide_267_bag_of_words_contar.ipynb": """# Repetição prática do 264
print("BoW = Histograma de palavras.")""",

    "notebook_slide_268_label_encoding.ipynb": """from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
labels = ["Baixo", "Médio", "Alto", "Baixo"]
print(le.fit_transform(labels))""",

    "notebook_slide_269_one_hot_encoding.ipynb": """from sklearn.preprocessing import OneHotEncoder
import numpy as np
ohe = OneHotEncoder(sparse=False)
data = np.array([['Azul'], ['Vermelho'], ['Verde']])
print(ohe.fit_transform(data))""",

    "notebook_slide_270_entendendo_one_hot_encoding.ipynb": """import pandas as pd
df = pd.DataFrame({'Obj': ['Cachorro', 'Maçã', 'Azul']})
print(pd.get_dummies(df))""",

    "notebook_slide_271_TFIDF.ipynb": """from sklearn.feature_extraction.text import TfidfVectorizer
corpus = ["O gato comeu o rato", "O rato comeu o queijo"]
vec = TfidfVectorizer()
print(vec.fit_transform(corpus).toarray())
print("IDF:", vec.idf_)""",
}

# New function to inject common libraries implicitly if needed, 
# but currently we explicitly import in string.
def get_solution(filename):
    # Standard header for all notebooks
    header = "# --- SOLUÇÃO COMPLETA E EXPLICADA ---\\n"
    
    if filename in solutions:
        return header + solutions[filename]
    
    # Fallback melhorado
    return header + """# Este notebook é um exercício prático.
# Abaixo, apresentamos um código modelo (boilerplate) para começar.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

print("--- EXERCÍCIO PRÁTICO ---")
print("Utilize este espaço para implementar o conceito do slide.")
print("Sugestões:")
print("1. Carregue um dataset de exemplo (ex: sns.load_dataset('titanic') ou 'iris').")
print("2. Aplique a transformação ou algoritmo discutido.")
print("3. Visualize os resultados.")
"""
