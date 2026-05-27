import os
from dotenv import load_dotenv

from pinecone import Pinecone
from pinecone_text.sparse import BM25Encoder

from langchain_community.embeddings import HuggingFaceEmbeddings

from helper import load_pdf, split_documents

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = os.getenv("PINECONE_INDEX")

# Initialize Pinecone
pc = Pinecone(api_key=PINECONE_API_KEY)

index = pc.Index(INDEX_NAME)

# HuggingFace Embedding Model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# BM25 Sparse Encoder
bm25 = BM25Encoder.default()

# Load PDF
documents = load_pdf(r"C:\Users\10139529\OneDrive - NTT DATA Business Solutions AG\Desktop\rag\data\ticket_BK1005_printer.pdf")
# Split into chunks
chunks = split_documents(documents)

texts = [doc.page_content for doc in chunks]

# Fit BM25
bm25.fit(texts)

vectors = []

for i, text in enumerate(texts):

    # Dense embeddings
    dense_vector = embeddings.embed_query(text)

    # Sparse embeddings
    sparse_vector = bm25.encode_documents(text)

    vectors.append({
        "id": str(i),
        "values": dense_vector,
        "sparse_values": sparse_vector,
        "metadata": {
            "text": text
        }
    })

# Upload vectors
index.upsert(vectors=vectors)

print("Documents uploaded successfully")