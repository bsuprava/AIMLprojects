# rag_pipeline.py

from retriever import load_vectorstore
from config import *
from llama_cpp import Llama

# Load LLM (adjust path to your GGUF model)
llm = Llama(
    model_path="models/mistral.gguf",
    n_ctx=2048,
    n_threads=6
)

vectorstore = load_vectorstore()
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": RETRIEVAL_K}
)

def generate_answer(query):

    docs = retriever.get_relevant_documents(query)
    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
You are an HR assistant.
Answer strictly based on the context below.
If answer not found, say you do not know.

Context:
{context}

Question:
{query}

Answer:
"""

    response = llm(
        prompt=prompt,
        max_tokens=300,
        temperature=0
    )

    answer = response["choices"][0]["text"]

    return answer, docs
