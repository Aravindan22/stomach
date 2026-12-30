"""
Production RAG Pipeline — Combined Best Practices (Lessons 1–13)
================================================================

Combines the core techniques from the `rag-for-beginners` repository into one
modular, CLI-driven Python script:

  1. Ingestion & Chunking
     - Fast text mode (`.txt`, `.md`): `RecursiveCharacterTextSplitter` with overlap.
     - Optional multimodal PDF mode (`.pdf` with `--multimodal`): Unstructured `hi_res`
       layout/table/image extraction + title-based chunking + GPT-4o searchable summaries,
       preserving untouched raw text, HTML tables, and base64 images in metadata.
  2. Persistent Vector Store (Idempotent)
     - ChromaDB with cosine HNSW index (`OpenAIEmbeddings(model="text-embedding-3-small")`).
     - Reuses an existing store unless `--rebuild` is passed.
  3. Two-Stage Hybrid Retrieval
     - Stage 1 (High Recall): `EnsembleRetriever` fusing dense vector search and sparse
       BM25 keyword search (built from persisted Chroma documents so no separate index
       file is required).
     - Optional Multi-Query Expansion (`--multi-query`) with manual Reciprocal Rank Fusion
       (RRF, `k=60`).
     - Stage 2 (High Precision): Optional Cohere cross-encoder reranking (`CohereRerank`,
       `rerank-english-v3.0`) when `COHERE_API_KEY` is configured and `--no-rerank` is not set.
  4. Grounded Generation & Chat Mode
     - Strict refusal guardrail to prevent hallucination outside retrieved context.
     - Source citation tags (`[source]`) for every retrieved chunk.
     - Supports single-shot `query` and history-aware interactive `chat` (rewrites follow-ups
       into standalone search queries before retrieval).

Usage:
  python production_rag_pipeline.py ingest --docs-dir docs
  python production_rag_pipeline.py ingest --docs-dir docs --multimodal --rebuild
  python production_rag_pipeline.py query "How much did Microsoft pay to acquire GitHub?"
  python production_rag_pipeline.py query "How does Tesla make money?" --multi-query
  python production_rag_pipeline.py chat

Environment Variables (.env):
  OPENAI_API_KEY=...        (required)
  COHERE_API_KEY=...        (optional; enables Cohere reranking)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, List, Optional, Tuple

from dotenv import load_dotenv
from langchain.retrievers import BM25Retriever, EnsembleRetriever
from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel

load_dotenv()

DEFAULT_DOCS_DIR = "docs"
DEFAULT_DB_DIR = "db/production_chroma_db"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_CHAT_MODEL = "gpt-4o"
DEFAULT_RERANK_MODEL = "rerank-english-v3.0"


# ──────────────────────────────────────────────────────────────────
# Environment Validation
# ──────────────────────────────────────────────────────────────────


def require_openai_key() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError(
            "OPENAI_API_KEY is not set. Add it to your .env file or shell environment."
        )


def has_cohere_key() -> bool:
    return bool(os.getenv("COHERE_API_KEY"))


# ──────────────────────────────────────────────────────────────────
# 1. Ingestion: Text (Recursive Chunking) + Optional Multimodal PDF
# ──────────────────────────────────────────────────────────────────


def load_and_chunk_text_files(
    docs_dir: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[Document]:
    """Load `.txt` and `.md` files and split them with RecursiveCharacterTextSplitter."""
    docs_path = Path(docs_dir)
    if not docs_path.exists():
        raise FileNotFoundError(f"Docs directory not found: {docs_dir}")

    raw_docs: List[Document] = []
    for pattern in ("**/*.txt", "**/*.md"):
        loader = DirectoryLoader(
            path=str(docs_path),
            glob=pattern,
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
            show_progress=False,
        )
        raw_docs.extend(loader.load())

    if not raw_docs:
        print(f"No .txt or .md files found in {docs_dir}.")
        return []

    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " ", ""],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(raw_docs)
    for chunk in chunks:
        chunk.metadata.setdefault("modality", "text")

    print(f"Loaded {len(raw_docs)} text/markdown files -> {len(chunks)} chunks")
    return chunks


def _separate_multimodal_content(chunk: Any) -> dict:
    """Extract raw text, HTML tables, and base64 images from an Unstructured chunk."""
    content_data: dict = {
        "text": chunk.text,
        "tables": [],
        "images": [],
        "types": ["text"],
    }
    if hasattr(chunk, "metadata") and hasattr(chunk.metadata, "orig_elements"):
        for element in chunk.metadata.orig_elements:
            element_type = type(element).__name__
            if element_type == "Table":
                content_data["types"].append("table")
                table_html = getattr(element.metadata, "text_as_html", element.text)
                content_data["tables"].append(table_html)
            elif element_type == "Image":
                if hasattr(element, "metadata") and hasattr(
                    element.metadata, "image_base64"
                ):
                    content_data["types"].append("image")
                    content_data["images"].append(element.metadata.image_base64)
    content_data["types"] = sorted(set(content_data["types"]))
    return content_data


def _summarize_multimodal_chunk(
    text: str,
    tables: List[str],
    images: List[str],
    model_name: str,
) -> str:
    """Create a searchable text description of mixed text/table/image content."""
    try:
        llm = ChatOpenAI(model=model_name, temperature=0)
        prompt_text = (
            "Create a detailed, searchable description for document retrieval.\n\n"
            f"TEXT CONTENT:\n{text}\n\n"
        )
        if tables:
            prompt_text += "TABLES:\n"
            for i, table in enumerate(tables, 1):
                prompt_text += f"Table {i}:\n{table}\n\n"

        prompt_text += (
            "Cover key facts, numbers, main concepts, visual diagrams/charts, "
            "questions this content answers, and alternative search terms.\n"
            "SEARCHABLE DESCRIPTION:"
        )

        message_content: List[dict] = [{"type": "text", "text": prompt_text}]
        for image_base64 in images:
            message_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
                }
            )
        return llm.invoke([HumanMessage(content=message_content)]).content
    except Exception as exc:
        print(f"  Warning: AI summary failed ({exc}); falling back to raw text.")
        suffix = ""
        if tables:
            suffix += f" [Contains {len(tables)} table(s)]"
        if images:
            suffix += f" [Contains {len(images)} image(s)]"
        return f"{text[:1200]}{suffix}"


def load_and_chunk_pdfs_multimodal(
    docs_dir: str,
    model_name: str = DEFAULT_CHAT_MODEL,
) -> List[Document]:
    """Parse PDFs with Unstructured hi_res and produce dual-payload LangChain Documents."""
    try:
        from unstructured.chunking.title import chunk_by_title
        from unstructured.partition.pdf import partition_pdf
    except ImportError as exc:
        raise ImportError(
            'Multimodal PDF mode requires unstructured[all-docs]. '
            'Install it with: pip install -U "unstructured[all-docs]"'
        ) from exc

    pdf_files = sorted(Path(docs_dir).rglob("*.pdf"))
    if not pdf_files:
        print(f"No .pdf files found in {docs_dir}.")
        return []

    all_docs: List[Document] = []
    for pdf_path in pdf_files:
        print(f"Partitioning PDF (hi_res): {pdf_path}")
        elements = partition_pdf(
            filename=str(pdf_path),
            strategy="hi_res",
            infer_table_structure=True,
            extract_image_block_types=["Image"],
            extract_image_block_to_payload=True,
        )
        chunks = chunk_by_title(
            elements,
            max_characters=3000,
            new_after_n_chars=2400,
            combine_text_under_n_chars=500,
        )
        print(f"  Extracted {len(elements)} elements -> {len(chunks)} title-based chunks")

        for i, chunk in enumerate(chunks, 1):
            content_data = _separate_multimodal_content(chunk)
            if content_data["tables"] or content_data["images"]:
                print(
                    f"  Summarizing chunk {i}/{len(chunks)} "
                    f"({len(content_data['tables'])} tables, {len(content_data['images'])} images)..."
                )
                enhanced = _summarize_multimodal_chunk(
                    content_data["text"],
                    content_data["tables"],
                    content_data["images"],
                    model_name=model_name,
                )
                modality = "multimodal"
            else:
                enhanced = content_data["text"]
                modality = "text"

            all_docs.append(
                Document(
                    page_content=enhanced,
                    metadata={
                        "source": str(pdf_path),
                        "modality": modality,
                        "original_content": json.dumps(
                            {
                                "raw_text": content_data["text"],
                                "tables_html": content_data["tables"],
                                "images_base64": content_data["images"],
                            }
                        ),
                    },
                )
            )
    return all_docs


# ──────────────────────────────────────────────────────────────────
# 2. Vector Store (Persistent ChromaDB)
# ──────────────────────────────────────────────────────────────────


def load_or_create_vectorstore(
    db_dir: str = DEFAULT_DB_DIR,
    docs_dir: Optional[str] = None,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    multimodal: bool = False,
    rebuild: bool = False,
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
    chat_model_name: str = DEFAULT_CHAT_MODEL,
) -> Chroma:
    """Load an existing ChromaDB store, or ingest documents and create a new one."""
    require_openai_key()
    embeddings = OpenAIEmbeddings(model=embedding_model_name)

    if rebuild and os.path.exists(db_dir):
        print(f"Removing existing vector store at {db_dir} for rebuild...")
        shutil.rmtree(db_dir)

    if os.path.exists(db_dir) and not rebuild:
        db = Chroma(
            persist_directory=db_dir,
            embedding_function=embeddings,
            collection_metadata={"hnsw:space": "cosine"},
        )
        print(f"Loaded vector store from {db_dir} ({db._collection.count()} chunks)")
        return db

    if not docs_dir:
        raise ValueError(
            f"Vector store not found at {db_dir}. Run the 'ingest' command first."
        )

    chunks = load_and_chunk_text_files(
        docs_dir=docs_dir,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    if multimodal:
        chunks.extend(
            load_and_chunk_pdfs_multimodal(
                docs_dir=docs_dir,
                model_name=chat_model_name,
            )
        )

    if not chunks:
        raise FileNotFoundError(f"No ingestible documents found in {docs_dir}.")

    print(f"Embedding and persisting {len(chunks)} total chunks into {db_dir}...")
    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=db_dir,
        collection_metadata={"hnsw:space": "cosine"},
    )
    print(f"Ingestion complete! Saved {db._collection.count()} chunks to {db_dir}.")
    return db


def load_documents_from_chroma(db: Chroma) -> List[Document]:
    """Reconstruct Document objects from ChromaDB so BM25 stays in sync with the store."""
    payload = db.get(include=["documents", "metadatas"])
    texts = payload.get("documents") or []
    metadatas = payload.get("metadatas") or []
    return [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(texts, metadatas)
        if text
    ]


# ──────────────────────────────────────────────────────────────────
# 3. Retrieval: Hybrid Search + Optional Multi-Query RRF + Rerank
# ──────────────────────────────────────────────────────────────────


class QueryVariations(BaseModel):
    queries: List[str]


def expand_queries(query: str, model_name: str = DEFAULT_CHAT_MODEL, n: int = 3) -> List[str]:
    """Generate alternative search queries while keeping the original query first."""
    llm = ChatOpenAI(model=model_name, temperature=0).with_structured_output(
        QueryVariations
    )
    prompt = (
        f"Generate {n} distinct alternative search queries to improve document retrieval "
        f"for the following user question:\n\n{query}"
    )
    variations = llm.invoke(prompt).queries
    return [query] + [v for v in variations if v.strip().lower() != query.strip().lower()]


def reciprocal_rank_fusion(
    chunk_lists: List[List[Document]],
    k: int = 60,
) -> List[Tuple[Document, float]]:
    """Fuse multiple ranked Document lists using Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = defaultdict(float)
    unique_docs: dict[str, Document] = {}

    for docs in chunk_lists:
        for rank, doc in enumerate(docs, 1):
            key = doc.page_content
            unique_docs[key] = doc
            scores[key] += 1.0 / (k + rank)

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [(unique_docs[key], score) for key, score in ranked]


class HybridRerankRetriever:
    """Two-stage retriever: Ensemble (Vector + BM25) -> optional Cohere Rerank."""

    def __init__(
        self,
        db: Chroma,
        candidate_k: int = 12,
        vector_weight: float = 0.7,
        bm25_weight: float = 0.3,
        use_rerank: bool = True,
        rerank_model: str = DEFAULT_RERANK_MODEL,
        chat_model: str = DEFAULT_CHAT_MODEL,
    ) -> None:
        self.candidate_k = candidate_k
        self.chat_model = chat_model
        self.vector_retriever = db.as_retriever(search_kwargs={"k": candidate_k})

        all_docs = load_documents_from_chroma(db)
        if not all_docs:
            raise ValueError("Vector store is empty. Run 'ingest' first.")

        bm25_retriever = BM25Retriever.from_documents(all_docs)
        bm25_retriever.k = candidate_k

        self.hybrid_retriever = EnsembleRetriever(
            retrievers=[self.vector_retriever, bm25_retriever],
            weights=[vector_weight, bm25_weight],
        )

        self.reranker = None
        if use_rerank and has_cohere_key():
            try:
                from langchain_cohere import CohereRerank

                self.reranker = CohereRerank(model=rerank_model, top_n=candidate_k)
            except ImportError:
                print(
                    "Note: langchain-cohere not installed; continuing without reranking."
                )
        elif use_rerank and not has_cohere_key():
            print(
                "Note: COHERE_API_KEY not set; continuing with Hybrid Search only."
            )

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        use_multi_query: bool = False,
    ) -> List[Document]:
        if use_multi_query:
            queries = expand_queries(query, model_name=self.chat_model)
            print(f"Multi-query expansion ({len(queries)} queries): {queries}")
            result_lists = [self.hybrid_retriever.invoke(q) for q in queries]
            candidates = [doc for doc, _ in reciprocal_rank_fusion(result_lists, k=60)]
        else:
            candidates = self.hybrid_retriever.invoke(query)

        if self.reranker and candidates:
            reranked = list(self.reranker.compress_documents(candidates, query))
            return reranked[:top_k]

        return candidates[:top_k]


# ──────────────────────────────────────────────────────────────────
# 4. Grounded Generation (Text + Multimodal) & History-Aware Chat
# ──────────────────────────────────────────────────────────────────


def generate_grounded_answer(
    query: str,
    docs: List[Document],
    chat_history: Optional[List[BaseMessage]] = None,
    model_name: str = DEFAULT_CHAT_MODEL,
) -> str:
    """Generate a grounded, source-cited answer using raw text, tables, and images."""
    if not docs:
        return "I don't have enough information to answer that question based on the provided documents."

    context_blocks: List[str] = []
    images_base64: List[str] = []

    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", f"chunk_{i}")
        original_raw = doc.metadata.get("original_content")

        if original_raw:
            original_data = json.loads(original_raw)
            block = f"--- Document {i} [source: {source}] ---\n"
            if original_data.get("raw_text"):
                block += f"TEXT:\n{original_data['raw_text']}\n"
            for j, table_html in enumerate(original_data.get("tables_html", []), 1):
                block += f"TABLE {j}:\n{table_html}\n"
            context_blocks.append(block)
            images_base64.extend(original_data.get("images_base64", []))
        else:
            context_blocks.append(
                f"--- Document {i} [source: {source}] ---\n{doc.page_content}"
            )

    context_text = "\n\n".join(context_blocks)
    prompt_text = (
        f"Based ONLY on the documents below, answer the user's question: {query}\n\n"
        f"Documents:\n{context_text}\n\n"
        "Rules:\n"
        "- Answer strictly using the provided documents (and images if attached).\n"
        "- Cite supporting sources inline using [source].\n"
        "- If the documents do not contain enough information, reply exactly: "
        '"I don\'t have enough information to answer that question based on the provided documents."'
    )

    content: List[dict] = [{"type": "text", "text": prompt_text}]
    for img_b64 in images_base64:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
            }
        )

    messages: List[BaseMessage] = [
        SystemMessage(
            content="You are a precise RAG assistant grounded strictly in retrieved documents."
        )
    ]
    if chat_history:
        messages.extend(chat_history)
    messages.append(HumanMessage(content=content))

    llm = ChatOpenAI(model=model_name, temperature=0)
    return llm.invoke(messages).content


def rewrite_followup_query(
    user_question: str,
    chat_history: List[BaseMessage],
    model_name: str = DEFAULT_CHAT_MODEL,
) -> str:
    """Condense a conversational follow-up into a standalone search query."""
    if not chat_history:
        return user_question

    llm = ChatOpenAI(model=model_name, temperature=0)
    messages: List[BaseMessage] = [
        SystemMessage(
            content=(
                "Given the chat history, rewrite the new question to be standalone "
                "and searchable. Return ONLY the rewritten question."
            )
        ),
        *chat_history,
        HumanMessage(content=f"New question: {user_question}"),
    ]
    return llm.invoke(messages).content.strip()


# ──────────────────────────────────────────────────────────────────
# CLI Entrypoint
# ──────────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Production RAG Pipeline (Hybrid Search + Optional Multimodal + Rerank)"
    )
    parser.add_argument("--db-dir", default=DEFAULT_DB_DIR, help="ChromaDB persist directory")
    parser.add_argument("--model", default=DEFAULT_CHAT_MODEL, help="OpenAI chat model")
    parser.add_argument(
        "--embedding-model", default=DEFAULT_EMBEDDING_MODEL, help="OpenAI embedding model"
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_p = subparsers.add_parser("ingest", help="Ingest documents into ChromaDB")
    ingest_p.add_argument("--docs-dir", default=DEFAULT_DOCS_DIR, help="Folder of source files")
    ingest_p.add_argument("--chunk-size", type=int, default=1000)
    ingest_p.add_argument("--chunk-overlap", type=int, default=200)
    ingest_p.add_argument(
        "--multimodal",
        action="store_true",
        help="Also parse PDFs with Unstructured hi_res + GPT-4o vision summaries",
    )
    ingest_p.add_argument(
        "--rebuild", action="store_true", help="Delete and rebuild the vector store"
    )

    query_p = subparsers.add_parser("query", help="Run a single RAG query")
    query_p.add_argument("question", help="User question to answer")
    query_p.add_argument("--top-k", type=int, default=5, help="Chunks passed to the LLM")
    query_p.add_argument("--candidate-k", type=int, default=12, help="Stage-1 recall depth")
    query_p.add_argument(
        "--multi-query", action="store_true", help="Enable multi-query expansion + RRF"
    )
    query_p.add_argument(
        "--no-rerank", action="store_true", help="Disable Cohere reranking"
    )

    chat_p = subparsers.add_parser("chat", help="Start history-aware interactive chat")
    chat_p.add_argument("--top-k", type=int, default=5)
    chat_p.add_argument("--candidate-k", type=int, default=12)
    chat_p.add_argument("--multi-query", action="store_true")
    chat_p.add_argument("--no-rerank", action="store_true")
    chat_p.add_argument(
        "--history-window",
        type=int,
        default=6,
        help="Max recent messages retained for rewriting and context",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "ingest":
        load_or_create_vectorstore(
            db_dir=args.db_dir,
            docs_dir=args.docs_dir,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            multimodal=args.multimodal,
            rebuild=args.rebuild,
            embedding_model_name=args.embedding_model,
            chat_model_name=args.model,
        )
        return 0

    db = load_or_create_vectorstore(
        db_dir=args.db_dir,
        embedding_model_name=args.embedding_model,
        chat_model_name=args.model,
    )
    retriever = HybridRerankRetriever(
        db=db,
        candidate_k=args.candidate_k,
        use_rerank=not args.no_rerank,
        chat_model=args.model,
    )

    if args.command == "query":
        docs = retriever.retrieve(
            args.question,
            top_k=args.top_k,
            use_multi_query=args.multi_query,
        )
        print(f"\nRetrieved {len(docs)} final chunks:")
        for i, doc in enumerate(docs, 1):
            src = doc.metadata.get("source", "unknown")
            score = doc.metadata.get("relevance_score")
            score_str = f" | score={score:.3f}" if isinstance(score, (int, float)) else ""
            print(f"  {i}. [{src}{score_str}] {doc.page_content[:120].replace(chr(10), ' ')}...")

        print("\n--- Answer ---")
        print(generate_grounded_answer(args.question, docs, model_name=args.model))
        return 0

    if args.command == "chat":
        chat_history: List[BaseMessage] = []
        print("Production RAG Chat ready. Type 'quit' to exit.")
        while True:
            try:
                user_q = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break
            if not user_q:
                continue
            if user_q.lower() in {"quit", "exit"}:
                print("Goodbye!")
                break

            search_q = rewrite_followup_query(user_q, chat_history, model_name=args.model)
            if search_q != user_q:
                print(f"[Search query]: {search_q}")

            docs = retriever.retrieve(
                search_q,
                top_k=args.top_k,
                use_multi_query=args.multi_query,
            )
            answer = generate_grounded_answer(
                user_q, docs, chat_history=chat_history, model_name=args.model
            )
            print(f"\nAssistant: {answer}")

            chat_history.append(HumanMessage(content=user_q))
            chat_history.append(AIMessage(content=answer))
            if args.history_window > 0 and len(chat_history) > args.history_window:
                chat_history = chat_history[-args.history_window :]
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
