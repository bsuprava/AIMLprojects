# evaluation.py

def evaluate_response(query, retrieved_docs, response):

    context_text = " ".join([doc.page_content for doc in retrieved_docs])

    grounded = 1 if response in context_text else 0

    relevance = 1 if any(
        word.lower() in response.lower()
        for word in query.split()
    ) else 0

    return {
        "groundedness": grounded,
        "relevance": relevance
    }
