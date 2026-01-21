# Módulo 5: NLP e Inteligência Artificial Generativa

O Direito é texto. Até agora, usamos números (tabelas), mas a riqueza do conhecimento jurídico está nas petições e sentenças.
Neste módulo, vamos ensinar o computador a ler.

## Conteúdo

1.  **5.1 - Pré-processamento de Texto Jurídico**:
    *   Limpar o "juridiquês" (Stopwords).
    *   Lemmatização: Transformar "julgado", "julgou", "julgará" em "JULGAR".
    *   NER (Named Entity Recognition): Extrair nomes de juízes e leis automaticamente.
2.  **5.2 - Vetorização e Embeddings**:
    *   Do TF-IDF (contagem de palavras) ao Word2Vec (significado semântico).
    *   Por que "Rei - Homem + Mulher = Rainha"?
3.  **5.3 - LLMs e RAG (Retrieval-Augmented Generation)**:
    *   Como usar a OpenAI/Langchain para "conversar" com a jurisprudência.
    *   O que é Vector Database?

## Lab Prático

*   **Classificador Automático de Petições**: Criar um modelo que lê o texto da petição inicial e descobre automaticamente qual é a competência (Cível, Criminal, Previdenciário).
