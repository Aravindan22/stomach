"""
Lesson 12: Hybrid Search (Dense Vector Search + Sparse BM25 Keyword Search)
===========================================================================

Converted from 12_hybrid_search.ipynb into a standalone, runnable Python script.

Python Dependencies:
  pip install -U langchain langchain-community langchain-openai \
      langchain-chroma rank_bm25 python-dotenv

Environment Variables (.env):
  OPENAI_API_KEY=...
"""

from dotenv import load_dotenv
from langchain.retrievers import BM25Retriever, EnsembleRetriever
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()


# ──────────────────────────────────────────────────────────────────
# SETUP: Sample Company & Disambiguation Data
# ──────────────────────────────────────────────────────────────────

CHUNKS = [
    "Microsoft acquired GitHub for 7.5 billion dollars in 2018.",
    "Tesla Cybertruck production ramp begins in 2024.",
    "Google is a large technology company with global operations.",
    "Tesla reported strong quarterly results. Tesla continues to lead in electric vehicles. Tesla announced new manufacturing facilities.",
    "SpaceX develops Starship rockets for Mars missions.",
    "The tech giant acquired the code repository platform for software development.",
    "NVIDIA designs Starship architecture for their new GPUs.",
    "Tesla Tesla Tesla financial quarterly results improved significantly.",
    "Cybertruck reservations exceeded company expectations.",
    "Microsoft is a large technology company with global operations.",
    "Apple announced new iPhone features for developers.",
    "The apple orchard harvest was excellent this year.",
    "Python programming language is widely used in AI.",
    "The python snake can grow up to 20 feet long.",
    "Java coffee beans are imported from Indonesia.",
    "Java programming requires understanding of object-oriented concepts.",
    "Orange juice sales increased during winter months.",
    "Orange County reported new housing developments.",
]


def build_retrievers(documents: list[Document]):
    """Build dense vector, sparse BM25, and weighted hybrid (Ensemble) retrievers."""
    # 1. Vector Retriever (Semantic Search / Dense Retrieval)
    print("Setting up Vector Retriever...")
    embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        collection_metadata={"hnsw:space": "cosine"},
    )
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

    # 2. BM25 Retriever (Keyword Search / Sparse Retrieval)
    print("Setting up BM25 Retriever...")
    bm25_retriever = BM25Retriever.from_documents(documents)
    bm25_retriever.k = 3

    # 3. Hybrid Retriever (70% semantic vector search + 30% BM25 keyword search)
    print("Setting up Hybrid Retriever...")
    hybrid_retriever = EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[0.7, 0.3],
    )
    print("Setup complete!\n")

    return vector_retriever, bm25_retriever, hybrid_retriever


def generate_answer(query: str, retrieved_chunks: list[Document]) -> str:
    """Generate a grounded RAG answer using the retrieved chunks."""
    docs_block = "\n".join(f"- {doc.page_content}" for doc in retrieved_chunks)
    combined_input = (
        f"Based on the following documents, please answer this question: {query}\n\n"
        f"Documents:\n{docs_block}\n\n"
        "Please provide a clear, helpful answer using only the information from these documents. "
        'If you can\'t find the answer in the documents, say '
        '"I don\'t have enough information to answer that question based on the provided documents."'
    )

    model = ChatOpenAI(model="gpt-4o")
    messages = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content=combined_input),
    ]
    result = model.invoke(messages)
    return result.content


# ──────────────────────────────────────────────────────────────────
# MAIN EXECUTION
# ──────────────────────────────────────────────────────────────────


def main() -> None:
    documents = [
        Document(page_content=chunk, metadata={"source": f"chunk_{i}"})
        for i, chunk in enumerate(CHUNKS)
    ]

    print("Sample Data:")
    for i, chunk in enumerate(CHUNKS, 1):
        print(f"{i}. {chunk}")
    print("\n" + "=" * 80)

    vector_retriever, bm25_retriever, hybrid_retriever = build_retrievers(documents)

    # Test 1: Pure Semantic Search (works even with zero keyword overlap)
    semantic_query = "space exploration company"
    print(f"[Vector Only] Testing: '{semantic_query}'")
    for doc in vector_retriever.invoke(semantic_query):
        print(f"  Found: {doc.page_content}")
    print()

    # Test 2: Pure BM25 Keyword Search (excels at exact product/entity names)
    keyword_query = "Cybertruck"
    print(f"[BM25 Only] Testing: '{keyword_query}'")
    for doc in bm25_retriever.invoke(keyword_query):
        print(f"  Found: {doc.page_content}")
    print()

    # Test 3: Hybrid Queries combining semantic concepts + exact terms
    hybrid_queries = [
        (
            "purchase cost 7.5 billion",
            "Combines semantic 'purchase cost' with exact '7.5 billion'",
        ),
        (
            "electric vehicle manufacturing Cybertruck",
            "Combines semantic 'electric vehicle manufacturing' with exact 'Cybertruck'",
        ),
        (
            "company performance Tesla",
            "Combines semantic 'company performance' with exact 'Tesla'",
        ),
    ]

    last_query = ""
    last_chunks: list[Document] = []

    for idx, (query, note) in enumerate(hybrid_queries, 1):
        print(f"[Hybrid Query {idx}] '{query}'")
        retrieved_chunks = hybrid_retriever.invoke(query)
        for i, doc in enumerate(retrieved_chunks, 1):
            print(f"  {i}. {doc.page_content}")
        print(f"  -> {note}\n")
        last_query = query
        last_chunks = retrieved_chunks

    # Final Step: Generate an LLM answer from the last hybrid retrieval
    print("--- Generated Response ---")
    print(generate_answer(last_query, last_chunks))


if __name__ == "__main__":
    main()
