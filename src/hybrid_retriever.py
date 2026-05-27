import os
from dotenv import load_dotenv

from pinecone import Pinecone
from pinecone_text.sparse import BM25Encoder

from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = os.getenv("PINECONE_INDEX")

# Pinecone
pc = Pinecone(api_key=PINECONE_API_KEY)

index = pc.Index(INDEX_NAME)

# Embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Sparse encoder
bm25 = BM25Encoder.default()


def hybrid_search(query, top_k=5):

    # Dense vector
    dense_vector = embeddings.embed_query(query)

    # Sparse vector
    sparse_vector = bm25.encode_queries(query)

    # Hybrid search
    results = index.query(
        vector=dense_vector,
        sparse_vector=sparse_vector,
        top_k=top_k,
        include_metadata=True
    )

    return results