# Módulo 6: Avaliação de Modelos e Otimização (Tuning)

Criar um modelo é fácil. Criar um modelo **confiável** e **explicável** é o desafio.
Neste módulo, vamos aprofundar no ciclo de melhoria contínua e interpretação.

## Conteúdo

1.  **6.1 - Métricas de Avaliação Avançadas**:
    *   O perigo da Acurácia em datasets desbalanceados (99% de acurácia chutando sempre "Não").
    *   Precision, Recall, F1-Score e ROC-AUC.
    *   Matriz de Custos: Quanto custa um Falso Positivo vs Falso Negativo no Judiciário?
2.  **6.2 - Validação Cruzada (Cross-Validation)**:
    *   Stratified K-Fold: Garantindo que todas as pastas tenham a mesma proporção.
    *   Time Series Split: Respeitando a linha do tempo (não treinar com o futuro).
3.  **6.3 - Otimização de Hiperparâmetros (Tuning)**:
    *   Saindo do padrão (`n_estimators=100`).
    *   Usando **Optuna** para busca Bayesiana inteligente.
4.  **6.4 - Interpretabilidade (XAI)**:
    *   Abrindo a caixa preta.
    *   **SHAP Values:** Explicando *por que* aquele processo específico teve risco alto.
    *   **LIME:** Explicando previsões locais.

## Lab Prático

*   **Competição de Tuning & XAI**: Você receberá um modelo base e terá que:
    1.  Selecionar as melhores features.
    2.  Otimizar com Optuna.
    3.  Explicar os resultados com SHAP para um auditor.
