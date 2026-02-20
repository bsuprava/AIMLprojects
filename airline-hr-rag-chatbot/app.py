# app.py

import streamlit as st
from rag_pipeline import rag_policy_answer
from evaluation import evaluate_response

st.title("✈ Airline HR Policy Chatbot")

query = st.text_input("Ask your HR policy question:")

if query:

    answer, docs = rag_policy_answer(query)

    scores = evaluate_response(query, docs, answer)

    st.subheader("Answer")
    st.write(answer)

    st.subheader("Evaluation Scores")
    st.json(scores)

    with st.expander("Retrieved Policy Chunks"):
        for i, doc in enumerate(docs):
            st.write(f"Chunk {i+1}")
            st.write(doc.page_content)
