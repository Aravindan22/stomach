"""
Lesson 8: Multi-Modal RAG (Text, Tables, and Images from PDFs)
==============================================================

Converted from 8_multi_modal_rag.ipynb into a standalone, runnable Python script.

System Dependencies (install before running):
  - Linux: sudo apt-get install poppler-utils tesseract-ocr libmagic-dev
  - macOS: brew install poppler tesseract libmagic

Python Dependencies:
  pip install -U "unstructured[all-docs]" langchain langchain-community \
      langchain-openai langchain-chroma python-dotenv

Environment Variables (.env):
  OPENAI_API_KEY=...
"""

import json
from typing import List

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from unstructured.chunking.title import chunk_by_title
from unstructured.partition.pdf import partition_pdf

load_dotenv()


# ──────────────────────────────────────────────────────────────────
# Step 1: Partition the PDF into Atomic Elements
# ──────────────────────────────────────────────────────────────────


def partition_document(file_path: str):
    """Extract text, table, and image elements from a PDF using Unstructured."""
    print(f"Partitioning document: {file_path}")

    elements = partition_pdf(
        filename=file_path,
        strategy="hi_res",  # Most accurate layout/table/image extraction (slower)
        infer_table_structure=True,  # Preserve tables as structured HTML
        extract_image_block_types=["Image"],  # Extract embedded images
        extract_image_block_to_payload=True,  # Store extracted images as base64
    )

    print(f"Extracted {len(elements)} elements")
    return elements


def inspect_elements(elements) -> None:
    """Print a quick breakdown of element types, images, and tables."""
    element_types = sorted({type(el).__name__ for el in elements})
    images = [el for el in elements if el.category == "Image"]
    tables = [el for el in elements if el.category == "Table"]

    print(f"Element types found: {element_types}")
    print(f"Found {len(images)} images and {len(tables)} tables")


# ──────────────────────────────────────────────────────────────────
# Step 2: Chunk Elements by Title
# ──────────────────────────────────────────────────────────────────


def create_chunks_by_title(elements):
    """Group extracted elements into section-aware chunks using document titles."""
    print("Creating title-based chunks...")

    chunks = chunk_by_title(
        elements,
        max_characters=3000,  # Hard upper limit per chunk
        new_after_n_chars=2400,  # Soft target to start a new chunk
        combine_text_under_n_chars=500,  # Merge tiny trailing sections with neighbors
    )

    print(f"Created {len(chunks)} chunks")
    return chunks


# ──────────────────────────────────────────────────────────────────
# Step 3: Separate Modalities & Create AI-Enhanced Search Summaries
# ──────────────────────────────────────────────────────────────────


def separate_content_types(chunk) -> dict:
    """Extract raw text, HTML tables, and base64 images from a composite chunk."""
    content_data = {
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


def create_ai_enhanced_summary(
    text: str, tables: List[str], images: List[str]
) -> str:
    """Use a vision-capable LLM to produce a rich, searchable text description."""
    try:
        llm = ChatOpenAI(model="gpt-4o", temperature=0)

        prompt_text = (
            "You are creating a searchable description for document content retrieval.\n\n"
            f"CONTENT TO ANALYZE:\nTEXT CONTENT:\n{text}\n\n"
        )

        if tables:
            prompt_text += "TABLES:\n"
            for i, table in enumerate(tables, 1):
                prompt_text += f"Table {i}:\n{table}\n\n"

        # Note: Kept outside `if tables:` so image-only chunks also receive task instructions.
        prompt_text += (
            "YOUR TASK:\n"
            "Generate a comprehensive, searchable description that covers:\n\n"
            "1. Key facts, numbers, and data points from text and tables\n"
            "2. Main topics and concepts discussed\n"
            "3. Questions this content could answer\n"
            "4. Visual content analysis (charts, diagrams, patterns in images)\n"
            "5. Alternative search terms users might use\n\n"
            "Make it detailed and searchable - prioritize findability over brevity.\n\n"
            "SEARCHABLE DESCRIPTION:"
        )

        message_content = [{"type": "text", "text": prompt_text}]

        for image_base64 in images:
            message_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
                }
            )

        response = llm.invoke([HumanMessage(content=message_content)])
        return response.content

    except Exception as e:
        print(f"     AI summary failed: {e}")
        summary = f"{text[:300]}..."
        if tables:
            summary += f" [Contains {len(tables)} table(s)]"
        if images:
            summary += f" [Contains {len(images)} image(s)]"
        return summary


def summarise_chunks(chunks) -> List[Document]:
    """Convert chunks into LangChain Documents, summarizing mixed-media chunks with GPT-4o."""
    print("Processing chunks with AI summaries...")

    langchain_documents: List[Document] = []
    total_chunks = len(chunks)

    for i, chunk in enumerate(chunks, 1):
        print(f"   Processing chunk {i}/{total_chunks}")
        content_data = separate_content_types(chunk)
        print(
            f"     Types: {content_data['types']} | "
            f"Tables: {len(content_data['tables'])}, Images: {len(content_data['images'])}"
        )

        if content_data["tables"] or content_data["images"]:
            print("     -> Creating AI summary for mixed content...")
            try:
                enhanced_content = create_ai_enhanced_summary(
                    content_data["text"],
                    content_data["tables"],
                    content_data["images"],
                )
                print(f"     -> Preview: {enhanced_content[:200]}...")
            except Exception as e:
                print(f"     AI summary failed: {e}")
                enhanced_content = content_data["text"]
        else:
            print("     -> Using raw text (no tables/images)")
            enhanced_content = content_data["text"]

        # Embed the searchable summary, while preserving raw text/tables/images in metadata
        doc = Document(
            page_content=enhanced_content,
            metadata={
                "original_content": json.dumps(
                    {
                        "raw_text": content_data["text"],
                        "tables_html": content_data["tables"],
                        "images_base64": content_data["images"],
                    }
                )
            },
        )
        langchain_documents.append(doc)

    print(f"Processed {len(langchain_documents)} chunks")
    return langchain_documents


def export_chunks_to_json(chunks: List[Document], filename: str = "chunks_export.json"):
    """Export LangChain Document chunks and their original multimodal metadata to JSON."""
    export_data = []
    for i, doc in enumerate(chunks, 1):
        export_data.append(
            {
                "chunk_id": i,
                "enhanced_content": doc.page_content,
                "metadata": {
                    "original_content": json.loads(
                        doc.metadata.get("original_content", "{}")
                    )
                },
            }
        )

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(export_data, f, indent=2, ensure_ascii=False)

    print(f"Exported {len(export_data)} chunks to {filename}")
    return export_data


# ──────────────────────────────────────────────────────────────────
# Step 4: Embed & Persist in ChromaDB
# ──────────────────────────────────────────────────────────────────


def create_vector_store(
    documents: List[Document], persist_directory: str = "dbv2/chroma_db"
) -> Chroma:
    """Create and persist a ChromaDB vector store from processed documents."""
    print("Creating embeddings and storing in ChromaDB...")

    embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"},
    )

    print(f"Vector store created and saved to {persist_directory}")
    return vectorstore


def run_complete_ingestion_pipeline(
    pdf_path: str,
    persist_directory: str = "dbv2/chroma_db",
    export_json_path: str | None = "chunks_export.json",
) -> Chroma:
    """Run the full multimodal ingestion pipeline: partition -> chunk -> summarize -> store."""
    print("Starting Multi-Modal RAG Ingestion Pipeline")
    print("=" * 50)

    elements = partition_document(pdf_path)
    inspect_elements(elements)

    chunks = create_chunks_by_title(elements)
    summarised_chunks = summarise_chunks(chunks)

    if export_json_path:
        export_chunks_to_json(summarised_chunks, export_json_path)

    db = create_vector_store(summarised_chunks, persist_directory=persist_directory)
    print("Pipeline completed successfully!")
    return db


# ──────────────────────────────────────────────────────────────────
# Step 5: Retrieve & Generate a Multimodal Final Answer
# ──────────────────────────────────────────────────────────────────


def generate_final_answer(chunks: List[Document], query: str) -> str:
    """Send retrieved raw text, HTML tables, and base64 images to GPT-4o to answer a query."""
    try:
        llm = ChatOpenAI(model="gpt-4o", temperature=0)

        prompt_text = (
            f"Based on the following documents, please answer this question: {query}\n\n"
            "CONTENT TO ANALYZE:\n"
        )

        for i, chunk in enumerate(chunks, 1):
            prompt_text += f"--- Document {i} ---\n"
            if "original_content" in chunk.metadata:
                original_data = json.loads(chunk.metadata["original_content"])

                raw_text = original_data.get("raw_text", "")
                if raw_text:
                    prompt_text += f"TEXT:\n{raw_text}\n\n"

                tables_html = original_data.get("tables_html", [])
                if tables_html:
                    prompt_text += "TABLES:\n"
                    for j, table in enumerate(tables_html, 1):
                        prompt_text += f"Table {j}:\n{table}\n\n"

            prompt_text += "\n"

        prompt_text += (
            "Please provide a clear, comprehensive answer using the text, tables, and images above. "
            'If the documents don\'t contain sufficient information to answer the question, say '
            '"I don\'t have enough information to answer that question based on the provided documents."\n\n'
            "ANSWER:"
        )

        message_content = [{"type": "text", "text": prompt_text}]

        for chunk in chunks:
            if "original_content" in chunk.metadata:
                original_data = json.loads(chunk.metadata["original_content"])
                for image_base64 in original_data.get("images_base64", []):
                    message_content.append(
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_base64}"
                            },
                        }
                    )

        response = llm.invoke([HumanMessage(content=message_content)])
        return response.content

    except Exception as e:
        print(f"Answer generation failed: {e}")
        return "Sorry, I encountered an error while generating the answer."


# ──────────────────────────────────────────────────────────────────
# MAIN EXECUTION
# ──────────────────────────────────────────────────────────────────


def main() -> None:
    pdf_path = "./docs/attention-is-all-you-need.pdf"
    db = run_complete_ingestion_pipeline(pdf_path)

    query = (
        "How many attention heads does the Transformer use, "
        "and what is the dimension of each head?"
    )
    retriever = db.as_retriever(search_kwargs={"k": 3})
    retrieved_chunks = retriever.invoke(query)
    export_chunks_to_json(retrieved_chunks, "rag_results.json")

    print("\n" + "=" * 50)
    print(f"Query: {query}\n")
    final_answer = generate_final_answer(retrieved_chunks, query)
    print(final_answer)


if __name__ == "__main__":
    main()
