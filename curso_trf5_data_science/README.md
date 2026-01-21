# Curso: Ciência de Dados Aplicada ao Judiciário (TRF-5)

**Advanced Data Science & Jurimetria: Do Dados à Produção**

Este repositório contém o material prático do curso desenhado para a equipe técnica do Tribunal Regional Federal da 5ª Região (TRF-5). O objetivo é capacitar os alunos a transformar dados judiciais brutos em modelos preditivos robustos e produtivos.

## Estrutura do Curso

O curso está dividido em 7 módulos, cobrindo todo o ciclo de vida de ciência de dados (end-to-end):

*   **Módulo 1: Fundamentos, Arquitetura e Engenharia de Dados**
    *   Foco: Extração, SQL avançado, Ingestão e Limpeza de dados do DataJud/PJe.
*   **Módulo 2: Análise Exploratória (EDA) e Estatística Aplicada**
    *   Foco: Estatística robusta, detecção de anomalias e visualização estratégica.
*   **Módulo 3: Feature Engineering**
    *   Foco: Preparação de dados, tratamento de variáveis temporais e categóricas.
*   **Módulo 4: Machine Learning em Dados Estruturados**
    *   Foco: Algoritmos de árvore (LightGBM/XGBoost), classificação e previsão de tempo.
*   **Módulo 5: NLP e Inteligência Artificial Generativa**
    *   Foco: Processamento de textos jurídicos, embeddings e RAG com LLMs.
*   **Módulo 6: Avaliação de Modelos e Otimização**
    *   Foco: Métricas de negócio, validação correta e tuning com Optuna.
*   **Módulo 7: MLOps e Deploy**
    *   Foco: Containerização, APIs e monitoramento de modelos em produção.

## Pré-requisitos

*   Python 3.10+
*   Conhecimentos básicos de Pandas e SQL.
*   Conta no Google (para uso do Google Colab).

## Como utilizar

Cada diretório de módulo contém uma pasta `notebooks/` com os exercícios e exemplos práticos.
Você pode abrir os notebooks diretamente no Google Colab ou executar localmente.

## Instalação Local (Opcional)

Se preferir rodar localmente, recomenda-se criar um ambiente virtual:

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate  # Windows

pip install -r requirements.txt
```
