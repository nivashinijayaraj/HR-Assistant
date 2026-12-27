# HR Policy Assistant (simple RAG demo)

## Purpose
A chatbot that answers employees' questions about company HR policies (leave, attendance, pay, benefits, travel and rules). It uses RAG (Retrieval-Augmented Generation): it searches your documents first, then an LLM writes the answer from the text it found. If the documents don't cover a question, it is instructed to say "I don't know, please contact HR."

## Files
| File | What it does |
|---|---|
| `rag.py` | The RAG pipeline; also a terminal chat |
| `app.py` | Gradio web app: an "Ask HR" tab (chat and retrieved chunks) and a "Manage documents" tab (upload and re-index) |
| `evaluate.py` | Tests retrieval, answers and refusals |
| `eval_results.csv` | Results saved by `evaluate.py` |
| `requirements.txt` | Python packages to install |
| `data/policies/` | HR documents (`.txt`, `.md`, `.pdf`) |
| `vector_db/` | Chroma database, created automatically |

## Run
You need Python (3.12 was used here), an internet connection and a free Groq API key from https://console.groq.com.

1. Install the packages:
   ```
   python -m pip install -r requirements.txt
   ```
2. Save your API key (Windows), once:
   ```
   setx GROQ_API_KEY "your_key_here"
   ```
   Then close and reopen VS Code or the terminal so the key is picked up.
3. Start the assistant:
   ```
   python app.py        # web app at http://127.0.0.1:7860
   python rag.py        # terminal chat, type exit to stop
   python evaluate.py   # run the tests
   ```

The first run downloads the embedding model (about 90 MB). The answering model runs on Groq's servers, so it is not downloaded. Your question, recent chat and the retrieved policy text are sent to Groq.

## How it works
1. **Load:** read every document in `data/policies`.
2. **Chunk:** split the text into 100-word pieces that overlap by 20 words.
3. **Embed:** turn each chunk into a vector with `all-MiniLM-L6-v2`.
4. **Store:** save the vectors in ChromaDB (rebuilt at each start).
5. **Retrieve:** find the 3 closest chunks and drop those scoring below 0.15. Follow-up questions are first rewritten as full questions.
6. **Prompt:** combine the rules, the last 6 chat messages, the chunks and the question.
7. **Generate:** `openai/gpt-oss-120b` on Groq writes the answer.

## Changes made during development
- Added chat memory and follow-up question rewriting.
- Changed the model from `gpt-oss-20b` to `gpt-oss-120b`.
- Added a minimum match score (first 0.25, then lowered to 0.15 so useful chunks are not dropped).
- Made the prompt friendlier, while still forbidding details that are not in the documents.

## Test results (saved run)
| Check | Result |
|---|---|
| Right document retrieved | 16/16 |
| Answer contains the expected fact | 16/16 |
| Unanswerable questions refused | 3/3 |

## Known limitation
The web app does not yet pass chat history to `rag.ask()`, so memory and follow-ups work only in the terminal. To fix it, change this line in `app.py`:
```python
answer, chunks = rag.ask(question)
```
to
```python
answer, chunks = rag.ask(question, history)
```
