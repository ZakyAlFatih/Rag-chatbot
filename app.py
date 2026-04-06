import streamlit as st
from dotenv import load_dotenv
import tempfile
import os

# Import terbaru untuk LangChain 2026
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import RetrievalQA

load_dotenv()

st.title("Chat PDF Gratis (RAG via Groq)")

# Masukkan API Key Groq di sini atau di file .env
groq_api_key = os.getenv("GROQ_API_KEY") 

uploaded_file = st.file_uploader("Upload PDF", type="pdf")

if uploaded_file:
    # 1. Simpan file sementara
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(uploaded_file.read())
        path = tmp.name

    # 2. Load PDF
    loader = PyPDFLoader(path)
    docs = loader.load()

    # 3. Split Text
    splitter = RecursiveCharacterTextSplitter(chunk_size=5000, chunk_overlap=100)
    chunks = splitter.split_documents(docs)

    # 4. Embeddings (GRATIS - Berjalan Lokal)
    # Model 'all-MiniLM-L6-v2' ringan dan cukup akurat
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # 5. Vector DB (Lokal)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever()

    # 6. LLM (GRATIS via Groq)
    # Anda bisa menggunakan model 'llama-3.3-70b-versatile' atau 'mixtral-8x7b-32768'
    llm = ChatGroq(
        groq_api_key=groq_api_key, 
        model_name="llama-3.3-70b-versatile"
    )

    # 7. RAG Chain
    qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

    question = st.text_input("Tanyakan sesuatu tentang PDF ini")

    if question:
        with st.spinner("Sedang berpikir..."):
            answer = qa.invoke(question)
            st.write("### Jawaban")
            st.write(answer["result"])