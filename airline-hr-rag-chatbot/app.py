# app.py(Streamlit Deployment)

import streamlit as st
from rag_pipeline import generate_answer
from evaluation import evaluate_response

st.title("✈ Airline HR Policy Chatbot")

query = st.text_input("Ask your HR policy question:")

if query:
    answer, docs = generate_answer(query)

    scores = evaluate_response(query, docs, answer)

    st.subheader("Answer")
    st.write(answer)

    st.subheader("Evaluation")
    st.write(scores)

    with st.expander("Retrieved Context"):
        for i, doc in enumerate(docs):
            st.write(f"Chunk {i+1}")
            st.write(doc.page_content)
