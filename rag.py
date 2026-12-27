"""
HR POLICY ASSISTANT - SIMPLE VERSION (for teaching RAG)
=======================================================
RAG = Retrieval-Augmented Generation. The LLM answers from YOUR documents, not from memory.

  1. LOAD      read every document in data/policies
  2. CHUNK     cut each document into small pieces
  3. EMBED     turn each piece into a vector (numbers that capture meaning)
  4. STORE     save the vectors in a vector database (Chroma)
  5. RETRIEVE  find the pieces most similar to the question
               (follow-ups are first rewritten into full questions, using the chat history)
  6. PROMPT    put the rules + recent chat history + those pieces + the question into one prompt
  7. GENERATE  the LLM (gpt-oss-20b on Groq) writes the answer from those pieces
"""
from pathlib import Path

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from openai import OpenAI
import os

# ---------------- Settings ----------------
DOCS_FOLDER = Path(__file__).parent / "data" / "policies"
DB_FOLDER = Path(__file__).parent / "vector_db"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # embedding model (~90 MB)
LLM_MODEL = "openai/gpt-oss-120b"                       # larger free model on Groq: better answers
CHUNK_WORDS = 100     # words per chunk
OVERLAP_WORDS = 20    # words repeated between neighbouring chunks
TOP_K = 3             # chunks given to the LLM
MIN_SCORE = 0.15   # ignore chunks with a weaker match than this (e.g. for "hi")



# ---------------- 1. LOAD ----------------
def load_documents(folder=DOCS_FOLDER):
    """Read .txt, .md and .pdf files. Returns [{'source': file name, 'text': full text}]."""
    docs = []
    for path in sorted(folder.glob("*")):
        ext = path.suffix.lower()
        if ext == ".pdf":
            text = "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
        elif ext in (".txt", ".md"):
            text = path.read_text(encoding="utf-8", errors="ignore")
        else:
            continue                      # skip unsupported files
        text = text.replace("#", "")       # remove markdown heading symbols
        docs.append({"source": path.name, "text": text})
    return docs


# ---------------- 2. CHUNK ----------------
def split_into_chunks(text, size=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    """Split text into overlapping windows of words.
    Overlap keeps a sentence that crosses a boundary readable in both chunks."""
    words = text.split()
    chunks = []
    for start in range(0, len(words), size - overlap):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


# ---------------- 3. EMBED ----------------
embedder = SentenceTransformer(EMBED_MODEL)

def embed(texts):
    """Text -> vectors. Normalized vectors make cosine similarity easy to compare."""
    return embedder.encode(texts, normalize_embeddings=True).tolist()


# ---------------- 4. STORE ----------------
client = chromadb.PersistentClient(path=str(DB_FOLDER))   # saved on disk in vector_db/
collection = None

def build_index():
    """Load -> chunk -> embed -> store. Rebuilds from scratch. Returns number of chunks."""
    global collection
    try:
        client.delete_collection("hr_docs")    # start fresh each time
    except Exception:
        pass
    collection = client.create_collection("hr_docs", metadata={"hnsw:space": "cosine"})

    ids, texts, metadatas = [], [], []
    for doc in load_documents():
        for i, chunk in enumerate(split_into_chunks(doc["text"])):
            ids.append(f"{doc['source']}-{i}")          # unique id per chunk
            texts.append(chunk)
            metadatas.append({"source": doc["source"]})  # remember which file it came from

    if texts:
        collection.add(ids=ids, documents=texts, embeddings=embed(texts), metadatas=metadatas)
    return len(texts)


# ---------------- 5. RETRIEVE ----------------
def retrieve(question, k=TOP_K):
    """Return the k chunks closest to the question."""
    k = min(k, collection.count())
    if k == 0:
        return []
    result = collection.query(query_embeddings=embed([question]), n_results=k)
    return [
        {"text": text, "source": meta["source"], "score": 1 - distance}   # distance -> similarity
        for text, meta, distance in zip(result["documents"][0],
                                        result["metadatas"][0],
                                        result["distances"][0])
    ]


# ---------------- 6. PROMPT ----------------
SYSTEM_PROMPT = (
    "You are a friendly HR assistant for employees. Talk naturally, like a helpful colleague: "
    "reply to greetings and small talk warmly and briefly, and use the conversation history "
    "to understand follow-up questions such as 'what is the procedure for this?'. "
    "For questions about company policies (leave, attendance, pay, benefits, travel, rules), answer ONLY "
    "from the context, including numbers and conditions. If the context has related information, use it "
    "to help even when the employee's words differ (for example 'HR wing' means the HR team). Never add "
    "steps, numbers or details that are not in the context, and never use outside knowledge for company "
    "facts. If the context has nothing related, say: I don't know, please contact HR. "
    "Keep answers short and clear.")

def build_prompt(question, chunks, history=None):
    if chunks:
        context = "\n\n".join(f"[{i}] ({c['source']}) {c['text']}" for i, c in enumerate(chunks, 1))
    else:
        context = "(No relevant HR policy text was found for this message.)"
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += (history or [])[-6:]     # memory: the last 3 question-answer pairs
    messages.append({"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"})
    return messages


# ---------------- 7. GENERATE ----------------
# The LLM runs on Groq's cloud servers: no download, answers in about 1 second.
llm = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=os.environ["GROQ_API_KEY"],
             timeout=30, max_retries=3)   # wait up to 30s, retry 3 times on network errors

def generate(messages):
    response = llm.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=0,           # 0 = factual, no randomness
        max_tokens=1000,         # room for the model's thinking + the answer
        reasoning_effort="low",  # think briefly, so answers come back fast
    )
    return response.choices[0].message.content.strip()


# ---------------- Full RAG: question -> answer ----------------
def rewrite_question(question, history):
    """Turn a follow-up like 'what about sick leave?' into a full question for searching."""
    if not history:
        return question
    convo = "\n".join(f"{m['role']}: {m['content']}" for m in history[-4:])
    try:
        return generate([
            {"role": "system", "content": "Rewrite the latest question as one complete, standalone "
                                          "question using the conversation. Return only the question."},
            {"role": "user", "content": f"Conversation:\n{convo}\n\nLatest question: {question}"},
        ])
    except Exception:
        return question


def ask(question, history=None):
    # keep only role + text from the chat history (Gradio adds extra fields)
    history = [{"role": m["role"], "content": m["content"]}
               for m in (history or []) if isinstance(m.get("content"), str)]
    if collection.count() == 0:
        return "No documents loaded yet.", []
    search_question = rewrite_question(question, history)        # query rewriting
    chunks = [c for c in retrieve(search_question)               # step 5
              if c["score"] >= MIN_SCORE]                        # drop weak matches (small talk)
    try:
        answer = generate(build_prompt(question, chunks, history))  # steps 6 + 7, with memory
    except Exception as e:
        answer = f"The LLM could not be reached ({type(e).__name__}). Please try again."
    return answer, chunks


# Run in the terminal:  python rag.py
if __name__ == "__main__":
    print("Indexed", build_index(), "chunks. Type 'exit' to stop.")
    history = []                                   # conversation memory for the terminal
    while (q := input("\nQuestion: ").strip()).lower() != "exit":
        answer, chunks = ask(q, history)
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": answer}]
        print("Answer:", answer)
        for c in chunks:
            print(f"  - {c['source']} (match {c['score']:.0%})")
