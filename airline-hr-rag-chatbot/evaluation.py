# evaluation.py

def evaluate_response(query, context_docs, answer):

    context_text = " ".join([doc.page_content for doc in context_docs])

    grounded_score = 1 if answer.strip() in context_text else 0

    relevance_score = 1 if any(
        word.lower() in answer.lower()
        for word in query.split()
    ) else 0

    return {
        "groundedness": grounded_score,
        "relevance": relevance_score
    }
