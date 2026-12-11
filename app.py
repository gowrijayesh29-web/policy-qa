import hashlib
import os

import streamlit as st

from rag import answer_question, build_index

st.set_page_config(page_title="Policy Q and A", layout="wide")
st.title("Policy Q and A")


def show(result):
    if result["found"]:
        st.text(result["answer"])
        source = result["source"]
        with st.expander(f"Source: page {source['page']}", expanded=False):
            st.markdown("**Quoted passage**")
            st.text(f'"{source["quote"]}"')
            st.markdown(f"**Full retrieved chunk** (similarity {source['score']:.2f})")
            st.text(source["passage"])
    else:
        st.warning(result["answer"])
        st.caption("No supporting passage, so the app declines instead of guessing.")


with st.sidebar:
    # A server-side key is used without ever being sent to the visitor's browser.
    typed_key = st.text_input("Groq API key", type="password")
    api_key = typed_key or os.environ.get("GROQ_API_KEY", "")
    st.header("Document")
    upload = st.file_uploader("Upload PDF", type="pdf")
    st.caption("Pages are split into chunks and indexed locally.")

if upload is None:
    st.info("Upload a PDF to begin.")
    st.stop()

data = upload.getvalue()
doc_id = hashlib.sha256(data).hexdigest()
if st.session_state.get("doc_id") != doc_id:
    try:
        with st.spinner("Indexing (first run downloads the embedding model)..."):
            index = build_index(data)
    except Exception as error:
        st.error(f"Could not index this PDF: {error}")
        st.stop()
    st.session_state.update(doc_id=doc_id, index=index, history=[])

st.sidebar.success(f"Indexed and ready: {len(st.session_state.index['chunks'])} chunks")

for question, result in st.session_state.history:
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        show(result)

question = st.chat_input("Ask about this document", max_chars=500)
if question:
    if not api_key:
        st.error("Enter your Groq API key in the sidebar.")
        st.stop()
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the document..."):
                result = answer_question(st.session_state.index, question, api_key)
        except Exception as error:
            st.error(f"Groq request failed: {error}")
            st.stop()
        show(result)
    st.session_state.history.append((question, result))
