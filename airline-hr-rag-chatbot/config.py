# config.py

PDF_PATH = "data/Dataset - Flykite Airlines_ HRP.pdf"

VECTOR_DB_DIR = "vectorstore"
COLLECTION_NAME = "hrpolicy_report"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 700
CHUNK_OVERLAP = 120

RETRIEVAL_K = 3

QNA_SYSTEM_MESSAGE = """[INST] <<SYS>>
You are an AI HR assistant for an airline company.
Your job is to provide policy-specific answers to the query provided by the user.

Here are some Rules to follow while answering:
- Answer ONLY using the provided policy context.
- Do NOT use outside knowledge.
- If the context does not contain the answer, say:
  "The policy document does not specify this."
- Be concise and policy-focused.
<</SYS>>"""

QNA_USER_TEMPLATE = """
Policy Context:
{context}

Employee Question:
{question}
[/INST]
"""
