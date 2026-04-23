from dotenv import load_dotenv
load_dotenv()
from openai import OpenAI
import faiss
import numpy as np
from src.save_progress import load_chunks, load_embeddings
from src.embedder import model
from src.retriever import build_index, retrieve

client = OpenAI()

def ask(query: str, chunks: list, index: faiss.Index, top_k: int = 3) -> dict:
    # 1. Retrieve relevant chunks
    results = retrieve(query, chunks, index, model, top_k=top_k)
    context = "\n\n".join([r["text"] for r in results])

    # 2. Ask GPT-4o
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "You are a financial analyst assistant. Answer questions based only on the provided context from SEC 10-K filings."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}
        ],
        temperature=0
    )

    answer = response.choices[0].message.content

    return {
        "query": query,
        "answer": answer,
        "sources": [r["source"] for r in results],
        "top_k": top_k
    }

if __name__ == "__main__":
    print("Loading saved data...")
    chunks = load_chunks()
    embeddings = load_embeddings()
    index = build_index(embeddings)

    # Test question
    result = ask("What was Tesla's total revenue in 2025?", chunks, index)
    print(f"\nQ: {result['query']}")
    print(f"A: {result['answer']}")
    print(f"Sources: {result['sources']}")