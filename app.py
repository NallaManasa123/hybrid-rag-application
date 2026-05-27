import os
from dotenv import load_dotenv

import streamlit as st

from langchain_groq import ChatGroq

from langchain_core.prompts import PromptTemplate
from langchain.chains import LLMChain

from src.hybrid_retriever import hybrid_search
from src.prompt import prompt_template

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Groq LLM
llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model_name="llama-3.1-8b-instant"
)

# Prompt
prompt = PromptTemplate(
    input_variables=["context", "question"],
    template=prompt_template
)

# Chain
chain = LLMChain(
    llm=llm,
    prompt=prompt
)

# Streamlit UI
st.title("Hybrid Search RAG Application")

query = st.text_input("Ask a question")

if query:

    # Retrieve documents
    results = hybrid_search(query)

    # Combine context
    context = "\n".join([
        match["metadata"]["text"]
        for match in results["matches"]
    ])

    # Generate response
    response = chain.run({
        "context": context,
        "question": query
    })

    st.write(response)