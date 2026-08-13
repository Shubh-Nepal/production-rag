import os

from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings
from opensearchpy import OpenSearch



client = OpenSearch(
    hosts=[{"host": "localhost", "port": 9200}]
)
#Loading

def load_documents(docs_path ="docs"):
    
    loader = DirectoryLoader(
    path=docs_path,
    glob="*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"}
    )

    documents = loader.load()

    for i, doc in enumerate(documents[:2]):
            content_preview = " ".join(doc.page_content.split()[:100])
            print(f"\n--- Document {i+1} ---")
            print(f"Source: {doc.metadata.get('source', 'N/A')}")
            print(f"Content Length: {len(doc.page_content)} characters")
            print(f"Content Preview (100 words): {content_preview}")
            print(f"Metadata: {doc.metadata}")

    return documents

# Chunking

def split_documents(documents, chunk_size=1000, chunk_overlap=100):
    text_splitter = CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,    
    )

    chunks = text_splitter.split_documents(documents)

    if chunks:
        for i, chunk in enumerate(chunks[:5]):
            print(f"\n-- Chunk -- {i+1} ---")
            print(f"Source: {chunk.metadata.get('source', 'N/A')}")
            print(f"Length: {len(chunk.page_content)} characters")
            print("Content:")
            print(chunk.page_content)
            print("-" * 50)

    return chunks

def get_chunks():
    documents = load_documents("docs")
    chunks = split_documents(documents)

    return chunks

def create_bm25_index(chunks, index_name="documents"):
    if client.indices.exists(index=index_name):
        client.indices.delete(index=index_name)

    client.indices.create(
        index=index_name,
        body={
            "mappings": {
                "properties": {
                    "text": {
                        "type": "text"
                    },
                    "source": {
                        "type": "keyword"
                    }
                }
            }
        }
    )

    for i, chunk in enumerate(chunks):
        client.index(
            index=index_name,
            id=str(i),
            body={
                "text": chunk.page_content,
                "source": chunk.metadata.get("source", "")
            }
        )

    client.indices.refresh(index=index_name)

    print(f"Indexed {len(chunks)} chunks into OpenSearch.") 

#vectorization

def create_vector_store(chunks, persist_directory="db/chroma_db"):
     embedding_model = OllamaEmbeddings(model = "nomic-embed-text")  

     print("Creating vector store.......")

     vectorstore = Chroma.from_documents(
          documents=chunks,
          embedding=embedding_model,
          persist_directory=persist_directory,
          collection_metadata={"hnsw:space":"cosine"}
     )

     print("-------DONE-------")
     print(f"Vector store created and stored to {persist_directory}")
     return vectorstore

def main():
    print("Main Function")

    documents = load_documents(docs_path="docs")
    chunks = split_documents(documents)

    create_vector_store(chunks)
    create_bm25_index(chunks)


main()