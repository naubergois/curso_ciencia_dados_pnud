# Módulo 7: MLOps e Deploy (Produção)

O modelo funcionou no seu notebook. E agora?
O juiz não vai abrir o Jupyter para rodar um `shift+enter`. Precisamos entregar uma API robusta.

## Conteúdo

1.  **7.1 - Empacotamento de Modelos**:
    *   Não basta salvar o modelo. Tem que salvar o Scaler, o Encoder e a Lógica de Limpeza.
    *   Uso do `pipeline` do Scikit-Learn e `joblib`.
2.  **7.2 - Containerização (Docker)**:
    *   "Na minha máquina funciona" não é aceitável.
    *   Criando um `Dockerfile` para garantir que o Python e as libs sejam as mesmas em qualquer servidor.
3.  **7.3 - Monitoramento e Drift**:
    *   O modelo envelhece. Se a lei mudar, o modelo erra.
    *   Detectando *Data Drift* (os dados mudaram) e *Concept Drift* (a relação mudou).

## Lab Prático Final (Capstone)

*   **API de Previsão de Sentenças**:
    1.  Criar uma API com **FastAPI**.
    2.  Receber um JSON com dados do processo.
    3.  Aplicar todo o pipeline (limpeza -> input -> modelo).
    4.  Retornar a previsão e a explicação (SHAP).
    5.  Rodar tudo dentro de um Docker.
