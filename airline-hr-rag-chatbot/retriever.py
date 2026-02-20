# retriever.py
'''
This file contains:

1.PDF loading

2.Structured splitting

3.Chunking

4.Embedding

5.Vectorstore creation

6.Retriever creation
'''
import os
import re
from langchain.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.embeddings import SentenceTransformerEmbeddings
from langchain.schema import Document
from config import *


def split_by_policy_structure(documents):
    structured_docs = []

    for doc in documents:
        text = doc.page_content

        sections = re.split(r"\n\s*(\d+\.\s+[A-Z][^\n]+)", text)

        for i in range(1, len(sections), 2):
            title = sections[i].strip()
            content = sections[i+1].strip()

            structured_docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "section_title": title,
                        "page": doc.metadata.get("page", None),
                        "doc_type": "HR Policy"
                    }
                )
            )
    return structured_docs


def build_vectorstore():

    pdfloader = PyMuPDFLoader(PDF_PATH)
    documents = pdfloader.load()

    policy_sections = split_by_policy_structure(documents)

    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n●", "\n-", "\n", ".", " ", ""]
    )

    split_docs = text_splitter.split_documents(policy_sections)

    embedding_model = SentenceTransformerEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    if not os.path.exists(VECTOR_DB_DIR):
        os.makedirs(VECTOR_DB_DIR)

    vectorstore = Chroma.from_documents(
        split_docs,
        embedding_model,
        collection_name=COLLECTION_NAME,
        persist_directory=VECTOR_DB_DIR
    )

    vectorstore.persist()

    return vectorstore


def load_vectorstore():

    embedding_model = SentenceTransformerEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=VECTOR_DB_DIR,
        embedding_function=embedding_model
    )

    return vectorstore


def get_retriever():

    vectorstore = load_vectorstore()

    retriever = vectorstore.as_retriever(
        search_type='similarity',
        search_kwargs={'k': RETRIEVAL_K}
    )

    return retriever