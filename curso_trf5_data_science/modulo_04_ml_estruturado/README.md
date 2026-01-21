# Módulo 4: Machine Learning em Dados Estruturados

Agora que temos dados limpos e numéricos (ABT), vamos treinar os modelos.
Esqueça Deep Learning por um momento. Em dados tabulares judiciais, **Gradient Boosting** (XGBoost, LightGBM, CatBoost) é rei.

## Conteúdo

1.  **4.1 - Por que Árvores?**:
    *   Vantagens: Lidam bem com dados faltantes, não precisam de escala (StandardScaler) e capturam não-linearidade.
    *   Do Decision Tree ao Gradient Boosting.
2.  **4.2 - Classificação (Risco e Probabilidade)**:
    *   Prevendo BINÁRIOS: Vai ter recurso? (Sim/Não).
    *   O output `predict_proba()` é mais importante que o `predict()`.
3.  **4.3 - Regressão (Estimando Tempo)**:
    *   Prevendo QUANTIDADE: Quantos dias até a sentença?
    *   Métrica RMSE vs MAE (Erro em dias).
4.  **4.4 - Séries Temporais (Forecasting)**:
    *   Prevendo o futuro: Quantos processos entrarão mês que vem?
    *   Usando o **Facebook Prophet**.

## Lab Prático

*   **Treinando um LightGBM**: Vamos pegar a ABT criada no Módulo 3 e treinar um modelo capaz de prever se um recurso será interposto, atingindo alta performance.
