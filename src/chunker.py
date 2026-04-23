def chunk_text(text: str, chunk_size: int = 512, overlap: int = 50) -> list:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def chunk_all_docs(docs: dict, chunk_size: int = 512) -> list:
    all_chunks = []
    for filename, text in docs.items():
        chunks = chunk_text(text, chunk_size=chunk_size)
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "source": filename,
                "chunk_id": i,
                "text": chunk
            })
        print(f"{filename}: {len(chunks)} chunks")
    return all_chunks