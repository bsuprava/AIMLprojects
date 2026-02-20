# Airline HR Policy RAG Chatbot

Production-ready Retrieval-Augmented Generation system
built using:

- LLM (Mistral / Llama)
- Chroma Vector Database
- Sentence Transformers
- Streamlit UI
- Evaluation Framework

## Features

✔ Context-grounded answers  
✔ Vector similarity retrieval  
✔ Evaluation metrics  
✔ Deployable via Docker  
✔ HuggingFace Spaces ready  

## Architecture

User → Retriever → Context → LLM → Evaluation → Response

User Query
   ↓
Text Embedding (MiniLM)
   ↓
Chroma Vector Store
   ↓
Top-K Retrieval
   ↓
Prompt Template
   ↓
LLM (Mistral / Llama)
   ↓
Evaluation Layer
   ↓
Final Response


## Run Locally

pip install -r requirements.txt  
streamlit run app.py

## Deployment

Deploy via HuggingFace Spaces or Docker.
