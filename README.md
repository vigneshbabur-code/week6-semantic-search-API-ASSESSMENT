# Week 6 — Semantic Search API (Embeddings + Vector Databases)

End-to-end semantic search pipeline built for company policy and manual documents: embeddings, chunking with stable IDs, ANN vector indexing (FAISS + Qdrant), FastAPI search service, retrieval evaluation, and `pytest` API tests.

## Project Structure

```text
week6-semantic-search-api/
├── .gitignore
├── pytest.ini
├── requirements.txt
├── README.md
├── data/
│   └── docs/
├── src/
│   ├── __init__.py
│   ├── task1_embeddings.py
│   ├── task2_chunking_metadata.py
│   ├── task3_vector_ann.py
│   ├── evaluate.py
│   └── api.py
└── tests/
    └── test_api.py
