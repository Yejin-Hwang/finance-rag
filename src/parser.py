import fitz  # pymupdf
import os

def parse_pdf(pdf_path: str) -> str:
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()
    return text

def parse_all_pdfs(docs_dir: str) -> dict:
    results = {}
    for filename in os.listdir(docs_dir):
        if filename.endswith(".pdf"):
            path = os.path.join(docs_dir, filename)
            print(f"Parsing {filename}...")
            results[filename] = parse_pdf(path)
            print(f"  Done — {len(results[filename])} characters")
    return results

if __name__ == "__main__":
    docs = parse_all_pdfs("docs")
    for name, text in docs.items():
        print(f"\n{name}: {len(text)} chars")
        print(text[:300])  # 앞부분 300자 미리보기