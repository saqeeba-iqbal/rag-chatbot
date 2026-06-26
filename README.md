#  DL Notes RAG Chatbot

A RAG (Retrieval Augmented Generation) chatbot built from scratch that answers questions from Deep Learning notes.

##  Tech Stack
- LangChain
- FAISS Vector Store
- HuggingFace Embeddings
- Groq (LLaMA 3.3)
- Streamlit

##  Features
- Chat with your PDF notes
- Chat history
- Source page references

##  Setup
1. Clone the repo
2. Install requirements: `pip install -r requirements.txt`
3. Add your API keys in `.env` file
4. Run: `streamlit run chatbot_ui.py`
