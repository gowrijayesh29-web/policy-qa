# Policy and Contract Q&A
Live demo:https://policy-app-fxvye3vayvdytd2iqkhen2.streamlit.app/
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

Embeddings and indexing are local. The question and retrieved passages are sent to Groq.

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
