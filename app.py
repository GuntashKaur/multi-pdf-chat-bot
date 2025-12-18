import streamlit as st
import tempfile

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import pipeline

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(page_title="Multi PDF Chat Bot", layout="centered")

st.title("📚 Multi-PDF Chat Bot")
# -----------------------------
# Reset Button
# -----------------------------
if st.button("🔄 Reset Chat & Upload New PDFs"):
    st.session_state.vectorstore = None
    st.session_state.messages = []
    st.session_state.llm = None
    st.rerun()


st.caption("🔒 PDFs are processed locally. No data is stored.")
st.caption("🤖 Answers are generated ONLY from uploaded PDFs.")

# -----------------------------
# Session State
# -----------------------------
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "llm" not in st.session_state:
    st.session_state.llm = None

# -----------------------------
# Upload PDFs
# -----------------------------
st.info("Upload one or more PDF files to start chatting")

uploaded_files = st.file_uploader(
    "Upload PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

# -----------------------------
# Process PDFs
# -----------------------------
if uploaded_files and st.session_state.vectorstore is None:

    with st.spinner("Processing PDFs..."):

        all_documents = []

        for uploaded_file in uploaded_files:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                pdf_path = tmp.name

            loader = PyPDFLoader(pdf_path)
            documents = loader.load()

            for doc in documents:
                doc.metadata["source"] = uploaded_file.name

            all_documents.extend(documents)

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )

        chunks = splitter.split_documents(all_documents)

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        st.session_state.vectorstore = FAISS.from_documents(
            chunks, embeddings
        )

        @st.cache_resource
        def load_llm():
            return pipeline(
                "text2text-generation",
                model="google/flan-t5-base",
                max_length=512
            )

        st.session_state.llm = load_llm()

    st.success("PDFs processed successfully. Start chatting below!")

# -----------------------------
# Chat Interface
# -----------------------------
if st.session_state.vectorstore:

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    question = st.chat_input("Ask a question about the uploaded PDFs")

    if question:
        st.session_state.messages.append(
            {"role": "user", "content": question}
        )
        with st.chat_message("user"):
            st.write(question)

        with st.spinner("Thinking..."):
            docs = st.session_state.vectorstore.similarity_search(
                question, k=4
            )

            context = "\n\n".join(
                f"[{doc.metadata.get('source')}]\n{doc.page_content}"
                for doc in docs
            )

            prompt = f"""
Answer the question using ONLY the context below.
If the answer is not found, say "Not found in the documents."

Context:
{context}

Question:
{question}

Answer:
"""

            response = st.session_state.llm(prompt)
            answer = response[0]["generated_text"]

        st.session_state.messages.append(
            {"role": "assistant", "content": answer}
        )
        with st.chat_message("assistant"):
            st.write(answer)
