# Production-Oriented RAG System

A domain-specific Retrieval-Augmented Generation (RAG) system built with local LLMs and a hybrid retrieval pipeline.

The system combines semantic vector search and BM25 keyword search, merges their results using Reciprocal Rank Fusion (RRF), reranks the candidates using a cross-encoder, and generates answers with citation enforcement.

The project is designed to evolve toward a production-grade RAG system with automated evaluation, retrieval benchmarking, citation verification, and CI quality gates.

## Architecture

```text
                         Documents
                             │
                             ▼
                         Ingestion
                             │
                  ┌──────────┴──────────┐
                  │                     │
                  ▼                     ▼
            Chroma Vector          OpenSearch
             Retrieval               BM25
                  │                     │
                  └──────────┬──────────┘
                             ▼
                    Reciprocal Rank
                       Fusion (RRF)
                             │
                             ▼
                    Cross-Encoder
                      Reranking
                             │
                             ▼
                       Top-K Chunks
                             │
                             ▼
                  Citation-Enforced
                       Generation
                             │
                             ▼
                         Qwen 2.5
                             │
                             ▼
                          Answer
