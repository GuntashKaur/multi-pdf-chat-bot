# 📚 Multi-PDF Chat Bot

A Streamlit-based conversational AI application that allows users to upload multiple PDF documents and ask questions answered strictly from the document content.

🔗 **Live App:** https://multi-pdf-chat-bot.streamlit.app

---

## 🚀 Features

- Upload one or multiple PDF files
- Ask natural language questions about the documents
- Chat-style conversational interface
- Answers generated only from uploaded PDFs
- Prevents hallucinations by restricting responses to document context
- Reset option to clear chat and upload new PDFs
- No external APIs required
- Privacy-friendly (no data stored permanently)

---

## 🧠 How It Works

1. PDF documents are uploaded through the UI
2. Text is extracted and split into small chunks
3. Each chunk is converted into vector embeddings
4. FAISS vector search retrieves the most relevant content
5. A lightweight language model generates answers using only retrieved context

---

## 🛠️ Tech Stack

- **Frontend:** Streamlit
- **Document Loading:** PyPDF
- **Text Processing:** LangChain
- **Embeddings:** Sentence Transformers
- **Vector Store:** FAISS
- **Language Model:** FLAN-T5
- **Language:** Python

---

## ▶️ Run Locally

```bash
git clone https://github.com/your-username/multi-pdf-chat-bot.git
cd multi-pdf-chat-bot
pip install -r requirements.txt
streamlit run app.py
