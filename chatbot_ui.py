import streamlit as st
from dotenv import load_dotenv
import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_classic.chains import RetrievalQA

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

st.set_page_config(page_title="DL Notes Chatbot", page_icon=" ")
st.title(" DL Notes RAG Chatbot")
st.caption("Apne Deep Learning notes se kuch bhi pucho!")

# Chat history initialize
if "messages" not in st.session_state:
    st.session_state.messages = []

# RAG setup (sirf ek baar load ho)
@st.cache_resource
def load_rag():
    loader = PyPDFDirectoryLoader(r"C:\Users\PMYLS\Documents\6th Semester DL Notes")
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    llm = ChatGroq(api_key=api_key, model_name="llama-3.3-70b-versatile", temperature=0)
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True  # Source pages ke liye
    )
    return qa_chain

with st.spinner("Notes load ho rahe hain... "):
    qa_chain = load_rag()

# Purani chat dikhao
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# User input
if question := st.chat_input("Kuch bhi pucho apne notes se..."):
    # User message dikhao
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    # Answer lo
    with st.chat_message("assistant"):
        with st.spinner("Soch raha hoon... "):
            result = qa_chain.invoke(question)
            answer = result["result"]
            sources = result["source_documents"]

            st.write(answer)

            # Source pages dikhao
            with st.expander(" Sources (kahan se liya yeh answer)"):
                for i, doc in enumerate(sources):
                    page = doc.metadata.get("page", "?")
                    st.write(f"**Source {i+1}:** Page {page + 1}")
                    st.caption(doc.page_content[:200] + "...")

    st.session_state.messages.append({"role": "assistant", "content": answer})