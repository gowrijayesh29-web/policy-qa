# Policy and Contract Q&A
Live demo link: https://policy-app-fxvye3vayvdytd2iqkhen2.streamlit.app/

A citation-grounded RAG app. Upload a PDF and ask questions. Answers come only from
the document, with a page number and quoted passage, or "Not found in document".

## How it works
1. **Parse:** `pypdf` extracts text page by page.
2. **Chunk:** up to 350 words (about 500 tokens) with 60 words of overlap. Chunks do
   not cross pages, so each has one exact page number.
3. **Embed and index:** `BAAI/bge-small-en-v1.5` runs locally; vectors are held in an
   in-memory NumPy index.
4. **Retrieve:** the top 4 chunks by cosine similarity (minimum score 0.45).
5. **Answer:** `openai/gpt-oss-120b` on Groq, told to answer only from those chunks.
6. **Citation check:** if the quoted text is not in a retrieved chunk, the app declines.

Embeddings and indexing run inside the app itself, with no embedding API. The question and retrieved passages are sent to Groq.

## Why this tech stack
| Choice | Reason |
|---|---|
| Python | Required by the brief; mature libraries for PDFs, embeddings and LLM APIs |
| Streamlit | Upload, chat and expandable panels in one language, quick to deploy |
| pypdf | Lightweight and gives text page by page, which citations need |
| fastembed (bge-small) | Small model that runs on CPU, with no embedding API or cost |
| NumPy index | One document has few chunks, so a vector database is unnecessary |
| Groq (gpt-oss-120b) | Free API tier and fast replies |

## Design choices
- **Chunk size:** about 500 tokens fits the embedding model's 512 token limit.
- **Overlap:** keeps sentences at a chunk boundary from being lost.
- **Top 4 chunks:** keeps each request within the free tier token limit.
- **Temperature 0:** less random answers.

## Security and safety
- No API key is in the code. It comes from the sidebar, or the `GROQ_API_KEY`
  environment variable / Streamlit secret.
- A server-side key is never sent to the visitor's browser.
- The prompt says to ignore instructions inside documents (reduces, but does not
  remove, prompt injection risk).
- The quote check blocks invented quotes. It does not prove the answer is right.
- On the live demo, the PDF is processed on Streamlit's server, and questions and
  passages go to Groq. Do not upload confidential documents.
- Known risk: anyone with the public link can use up the key's free quota.

## Possible improvements
- Rate limit per visitor.
- Pin library versions.
- Handle answers that span pages, and add OCR for scanned PDFs.

## Run (Windows)
    py -m venv venv
    .\venv\Scripts\python -m pip install -r requirements.txt
    .\venv\Scripts\python -m streamlit run app.py

Enter a free Groq API key in the sidebar.

## Evaluation
    .\venv\Scripts\python eval.py license.pdf

Document: Apache License 2.0. 15 questions: 10 answerable, 5 unanswerable.
Answers were checked manually.

| Measure | Result |
|---|---|
| Correct answers (answerable) | 9 of 10 |
| Wrongly declined | 1 of 10 |
| Out-of-scope correctly declined | 5 of 5 |
| Hallucination rate | 0 of 15 (0%) |

The one miss: "What happens to your patent license if you start patent litigation over
the Work?" The license says such patent licenses terminate, but the app declined.

## Limitations
- Scanned (image only) PDFs are not supported.
- An answer spanning two pages may be missed.
- The evaluation is small and uses one document.

## Summary
Built a citation-grounded RAG system with local embeddings; correctly declined 5 of 5
out-of-scope questions, with no hallucinated answers in a 15-question evaluation.
