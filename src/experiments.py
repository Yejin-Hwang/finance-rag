from dotenv import load_dotenv
load_dotenv()
import pandas as pd
import time
from openai import OpenAI
from src.save_progress import load_chunks, load_embeddings
from src.embedder import model
from src.retriever import build_index, retrieve
from src.chunker import chunk_all_docs
from src.parser import parse_all_pdfs

client = OpenAI()

# 10 Test questions
QUESTIONS = [
    {"query": "What was Tesla's total revenues in 2025 in millions?", "answer": "94827"},
    {"query": "What was Apple's total net sales in 2025 in millions?", "answer": "416161"},
    {"query": "What was Microsoft's total revenue in 2025 in millions?", "answer": "281724"},
    {"query": "What was Google's total revenues in 2025 in millions?", "answer": "402836"},
    {"query": "What was Amazon's total net sales in 2025 in millions?", "answer": "716924"},
    {"query": "What was Tesla's net income in 2025 in millions?", "answer": "3855"},
    {"query": "What was Apple's operating income in 2025 in millions?", "answer": "133050"},
    {"query": "What was Microsoft's net income in 2025 in millions?", "answer": "128528"},
    {"query": "What was Tesla's gross profit in 2025 in millions?", "answer": "17094"},
    {"query": "What was Amazon's net income in 2025 in millions?", "answer": "77670"},
]

def ask_gpt(query: str, chunks: list, index, top_k: int) -> dict:
    results = retrieve(query, chunks, index, model, top_k=top_k)
    context = "\n\n".join([r["text"] for r in results])
    start = time.time()
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "You are a financial analyst assistant. Answer questions based only on the provided context from SEC 10-K filings. Be concise."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}
        ],
        temperature=0
    )
    latency = round(time.time() - start, 2)
    answer = response.choices[0].message.content
    return {"answer": answer, "latency": latency}

def run_experiments():
    print("Loading saved data...")
    chunks = load_chunks()
    embeddings = load_embeddings()

    # 실험 조합
    chunk_sizes = [256, 512, 1024]
    top_ks = [1, 3, 5]

    rows = []

    for chunk_size in chunk_sizes:
        print(f"\n=== Chunk size: {chunk_size} ===")
        # chunk size별로 다시 chunking
        docs = parse_all_pdfs("docs")
        chunks = chunk_all_docs(docs, chunk_size=chunk_size)
        from src.embedder import embed_chunks
        embeddings = embed_chunks(chunks)
        index = build_index(embeddings)

        for top_k in top_ks:
            print(f"  top_k={top_k}")
            for q in QUESTIONS:
                result = ask_gpt(q["query"], chunks, index, top_k)
                rows.append({
                    "chunk_size": chunk_size,
                    "top_k": top_k,
                    "query": q["query"],
                    "expected": q["answer"],
                    "got": result["answer"],
                    "latency": result["latency"]
                })
                print(f"    Q: {q['query'][:50]}...")
                print(f"    A: {result['answer'][:80]}")
                time.sleep(0.5)  # API rate limit 방지

    df = pd.DataFrame(rows)
    df.to_csv("results/results.csv", index=False)
    print(f"\nSaved → results/results.csv")
    print(df.groupby(["chunk_size", "top_k"])["latency"].mean())

if __name__ == "__main__":
    run_experiments()
