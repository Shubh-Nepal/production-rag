import json
from pathlib import Path
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.documents import Document
from opensearchpy import OpenSearch
from sentence_transformers import CrossEncoder

PERSISTENT_DIRECTORY = "db/chroma_db"
PROMPT_FILE = "config/prompts.json"

embeddings = OllamaEmbeddings(model="nomic-embed-text")

db = Chroma(
    persist_directory=PERSISTENT_DIRECTORY,
    embedding_function=embeddings
)

model = ChatOllama(
    model="qwen2.5:3b",
    temperature=0,
    num_predict=512
)

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

client = OpenSearch(
    hosts=[{"host": "localhost", "port": 9200}]
)

def load_prompts():
    with open(PROMPT_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

prompts = load_prompts()

def bm25_retrieve(question, k=20):
    response = client.search(
        index="documents",
        body={
            "query": {
                "match": {
                    "text": question
                }
            },
            "size": k
        }
    )

    results = []

    for hit in response["hits"]["hits"]:
        results.append(
            Document(
                page_content=hit["_source"]["text"],
                metadata={
                    "source": hit["_source"]["source"]
                }
            )
        )

    return results

def reciprocal_rank_fusion(vector_docs, bm25_docs, k=60):
    scores = {}
    documents = {}

    for rank, doc in enumerate(vector_docs, start=1):
        doc_id = doc.metadata["source"] + doc.page_content
        documents[doc_id] = doc
        scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank)

    for rank, doc in enumerate(bm25_docs, start=1):
        doc_id = doc.metadata["source"] + doc.page_content
        documents[doc_id] = doc
        scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank)

    ranked = sorted(
        documents,
        key=lambda doc_id: scores[doc_id],
        reverse=True
    )

    return [
        (documents[doc_id], scores[doc_id])
        for doc_id in ranked
    ]

def rerank_documents(question, rrf_docs, top_k=5):
    documents = [doc for doc, rrf_score in rrf_docs]

    pairs = [
        [question, doc.page_content]
        for doc in documents
    ]

    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(documents, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return ranked[:top_k]

def retrieve_documents(question):
    vector_retriever = db.as_retriever(
        search_kwargs={"k": 20}
    )

    vector_docs = vector_retriever.invoke(question)
    bm25_docs = bm25_retrieve(question, k=20)

    rrf_docs = reciprocal_rank_fusion(
        vector_docs,
        bm25_docs
    )

    reranked_docs = rerank_documents(
        question,
        rrf_docs,
        top_k=5
    )

    return {
        "vector_docs": vector_docs,
        "bm25_docs": bm25_docs,
        "rrf_docs": rrf_docs,
        "reranked_docs": reranked_docs
    }

def generate_answer(question, reranked_docs):
    context_parts = []

    for i, (doc, score) in enumerate(reranked_docs, start=1):
        context_parts.append(
            f"DOC{i}:\n{doc.page_content}"
        )

    context = "\n\n".join(context_parts)

    system_prompt = prompts["answer_generation"]

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(
            content=f"""
Question:
{question}

Documents:
{context}
"""
        )
    ]

    result = model.invoke(messages)

    try:
        return json.loads(result.content)
    except json.JSONDecodeError:
        return {
            "answer": "",
            "claims": []
        }

def run_rag(question):
    retrieval = retrieve_documents(question)

    reranked_docs = retrieval["reranked_docs"]

    result = generate_answer(
        question,
        reranked_docs
    )

    return {
        "question": question,
        "answer": result.get("answer", ""),
        "claims": result.get("claims", []),
        "retrieved_documents": [
            {
                "document": doc,
                "score": score
            }
            for doc, score in reranked_docs
        ],
        "vector_docs": retrieval["vector_docs"],
        "bm25_docs": retrieval["bm25_docs"],
        "rrf_docs": retrieval["rrf_docs"]
    }