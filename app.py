from dotenv import load_dotenv
load_dotenv()
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_classic.chains import RetrievalQA

# API Key load karo
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

# PDF files load karo
print(" Documents load ho rahe hain...")
loader = PyPDFDirectoryLoader(r"C:\Users\PMYLS\Documents\6th Semester DL Notes")
documents = loader.load()
print(f" {len(documents)} pages load hue!")

# Chunks banao
print("Chunks ban rahe hain...")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = splitter.split_documents(documents)
print(f" {len(chunks)} chunks bane!")

# Embeddings + Vector Store
print(" Vector store ban raha hai...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}
)
vectorstore = FAISS.from_documents(chunks, embeddings)
print(" Vector store ready!")

# Chatbot setup
llm = ChatGroq(
    api_key=api_key,
    model_name="llama-3.3-70b-versatile"
)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3})
)

# Chat loop
print("\n Chatbot ready! (band karne ke liye 'exit' likho)\n")
while True:
    question = input("Tum: ")
    if question.lower() == "exit":
        break
    answer = qa_chain.invoke(question)
    print(f"Bot: {answer['result']}\n")