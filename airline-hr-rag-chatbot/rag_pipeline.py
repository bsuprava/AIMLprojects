# rag_pipeline.py

from config import *
from retriever import get_retriever
from llama_cpp import Llama


# Load LLM once
llm_model = Llama(
    model_path="models/mistral.gguf",  # adjust path
    n_ctx=2048,
    n_threads=6
)

retriever = get_retriever()


def rag_policy_answer(
    query,
    max_tokens=256,
    temperature=0.2,
    top_p=0.95,
    top_k=50
):

    try:
        retrieved_docs = retriever.get_relevant_documents(query)

        if not retrieved_docs:
            return "No relevant policy information found.", []

        context_list = [doc.page_content for doc in retrieved_docs]
        context_for_query = "\n\n".join(context_list)

        user_message = QNA_USER_TEMPLATE.format(
            context=context_for_query,
            question=query
        )

        prompt = QNA_SYSTEM_MESSAGE + "\n" + user_message

        output = llm_model(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k
        )

        response = output["choices"][0]["text"].strip()

        return response, retrieved_docs

    except Exception as e:
        return f"Error during RAG response: {str(e)}", []
