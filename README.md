# HR Policy Assistant - simple RAG demo

| File | What it does |
|---|---|
| `rag.py` | The whole RAG pipeline in 7 labelled steps (load, chunk, embed, store, retrieve, prompt, generate) |
| `app.py` | Gradio web page: chat, retrieved chunks, document upload |
| `data/policies/` | Sample HR policies (fictional). Add your own .txt, .md or .pdf files here |

## Run
```
pip install -r requirements.txt
python app.py      # web app at http://127.0.0.1:7860
python rag.py      # terminal version
```
The first question downloads the LLM (Qwen2.5-0.5B-Instruct, about 1 GB). Later runs use the cached copy.
For a smaller, faster model change `LLM_MODEL` in `rag.py` to `HuggingFaceTB/SmolLM2-360M-Instruct`.
