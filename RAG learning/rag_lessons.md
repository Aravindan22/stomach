# RAG for Beginners — Complete Course Lessons (Lessons 1–13)

This guide covers all 13 scripts in the `rag-for-beginners` repository in learning order—from basic ingestion and retrieval through chunking strategies, multimodal PDFs, multi-query fusion, hybrid search, and reranking.

## Setup & Prerequisites

Before running the scripts from the repository root, configure your environment:

1. **API keys in `.env`**:
   - `OPENAI_API_KEY` (required for all scripts except Lesson 5)
   - `COHERE_API_KEY` (required for Lesson 13)
2. **Python packages**: install from `requirements.txt`. Note that Lesson 6 (`6_semantic_chunking.py`) also requires `langchain-experimental` (`pip install langchain-experimental`), which is not listed in `requirements.txt`.
3. **System binaries (only for Lesson 8)**:
   - **Poppler (`poppler-utils`)**: extracts text, images, and layout metadata from PDFs.
   - **Tesseract (`tesseract-ocr`)**: performs OCR on scanned pages or embedded images.
   - **libmagic (`libmagic-dev` / `libmagic`)**: detects file MIME types by content rather than file extension.
4. **Python version**: Lesson 4 (`4_history_aware_generation.py`) uses a backslash (`"\n"`) inside an f-string expression, which requires **Python 3.12+**.

## Part 1: Core RAG Foundations (Lessons 1–4)

### Lesson 1: Document Ingestion Pipeline (`1_ingestion_pipeline.py`)

#### What It Builds
Before you can ask questions over private documents, you must convert raw files into searchable vectors. This script loads the five company text files in `docs/` (`Google.txt`, `Microsoft.txt`, `Nvidia.txt`, `SpaceX.txt`, `Tesla.txt`), splits them into chunks, embeds them with OpenAI, and persists them to `db/chroma_db`.

#### Pipeline Stages

| Stage | Function | Key Component & Settings |
| :--- | :--- | :--- |
| 1. Load | `load_documents()` | `DirectoryLoader(path="docs", glob="*.txt", loader_cls=TextLoader)` |
| 2. Split | `split_documents()` | `CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)` |
| 3. Embed & Persist | `create_vector_store()` | `OpenAIEmbeddings(model="text-embedding-3-small")` + `Chroma.from_documents(..., collection_metadata={"hnsw:space": "cosine"})` |
| 4. Idempotency Guard | `main()` | Checks `os.path.exists("db/chroma_db")` so re-running loads the existing store instead of re-embedding and paying twice |

#### Key Concept: Distance Metric Lock-In
Setting `collection_metadata={"hnsw:space": "cosine"}` configures ChromaDB's HNSW index to use cosine similarity instead of its default L2 (Euclidean) distance. All downstream scripts (Lessons 2, 3, 9, 10, 11) query this same `db/chroma_db` directory, so you must run Lesson 1 first.

#### Hands-On Exercises
1. **Run ingestion**: Execute `python 1_ingestion_pipeline.py` and verify that `db/chroma_db` is created and populated.
2. **Experiment with overlap**: Delete `db/chroma_db`, change `chunk_overlap=0` to `chunk_overlap=200`, re-run, and inspect how boundary sentences are preserved across adjacent chunks.
3. **Add a document**: Drop a new `.txt` file into `docs/`, delete `db/chroma_db`, and re-run to see the document count increase.

### Lesson 2: Basic Retrieval Pipeline (`2_retrieval_pipeline.py`)

#### What It Builds
This script connects to the persisted `db/chroma_db` created in Lesson 1 and performs pure vector similarity search without an LLM—letting you debug retrieval quality in isolation before adding generation.

#### Key Parameters
- `db.as_retriever(search_kwargs={"k": 5})`: returns the top 5 nearest chunks by cosine similarity.
- Commented-out alternative: `search_type="similarity_score_threshold"` with `score_threshold=0.3`, which filters out low-similarity chunks rather than forcing 5 results even for unrelated queries.

#### Key Concept: Debug Retrieval Before Generation
Most RAG failures are retrieval failures, not LLM failures. The bottom of `2_retrieval_pipeline.py` includes 8 synthetic benchmark questions (e.g., NVIDIA's first graphics accelerator, Microsoft's GitHub acquisition price, SpaceX's drone ship name) so you can verify whether the exact answer appears in the retrieved chunks before involving `gpt-4o`.

#### Hands-On Exercises
1. **Run the benchmark set**: Swap `query` through the 8 synthetic questions in the comments and check whether the answer appears in the top 5 chunks for each.
2. **Test an out-of-domain query**: Query `"How do you bake sourdough bread?"` with default similarity search vs. `similarity_score_threshold` (`0.3`) and observe how default search still forces 5 irrelevant chunks.

### Lesson 3: Grounded Answer Generation (`3_answer_generation.py`)

#### What It Builds
This completes the minimal end-to-end RAG loop: retrieve top-`k` chunks from `db/chroma_db`, inject them into a prompt alongside the user's question, and call `ChatOpenAI(model="gpt-4o")`.

#### Key Concept: Prompt Grounding & Refusal Guardrail
Look closely at the prompt template:
- It instructs the model to answer **using only the information from these documents**.
- It defines an explicit fallback: `"I don't have enough information to answer that question based on the provided documents."`
Without this guardrail, `gpt-4o` will silently fall back to its parametric pretraining memory when retrieval misses, masking retrieval bugs.

#### Hands-On Exercises
1. **Test refusal behavior**: Ask a well-known fact *not* in `docs/` (e.g., `"Who won the 2022 FIFA World Cup?"`) and verify the model triggers the fallback message.
2. **Lower `k`**: Change `k=5` to `k=1` and test whether complex questions lose needed context.
3. **Add citations**: Modify the prompt to include `doc.metadata["source"]` next to each chunk and ask the model to cite the filename in its answer.

### Lesson 4: History-Aware Conversational RAG (`4_history_aware_generation.py`)

#### What It Builds
An interactive CLI chat loop (`start_chat()`) that handles follow-up questions with pronouns or implicit context (e.g., `"How much did Microsoft pay for GitHub?"` followed by `"When did that happen?"`).

#### Two-Stage Conversational Flow
1. **Query Rewriting (Condense Step)**: If `chat_history` is non-empty, `gpt-4o` rewrites the follow-up into a standalone, searchable query (`"When did Microsoft acquire GitHub?"`) before hitting ChromaDB.
2. **History-Aware Generation**: `db.as_retriever(search_kwargs={"k": 3})` retrieves chunks using the rewritten query, then `gpt-4o` answers using the retrieved documents plus `chat_history`, and appends both `HumanMessage` and `AIMessage` to `chat_history`.

#### Gotcha in the Script
Line 54 embeds `"\n".join(...)` inside an f-string. On Python 3.11 or earlier this raises `SyntaxError: f-string expression part cannot include a backslash`; either run on Python 3.12+ or precompute the joined string into a variable before the f-string.

#### Hands-On Exercises
1. **Watch query rewriting in action**: Run `python 4_history_aware_generation.py`, ask `"Who founded Tesla?"`, then ask `"Where is it headquartered?"` and check the printed `Searching for:` line.
2. **Add a memory window**: Cap `chat_history` to the last 6 messages (`chat_history[-6:]`) to prevent unbounded token growth in long sessions.

## Part 2: Chunking Strategies (Lessons 5–8)

### Lesson 5: Recursive Character Splitting (`5_recursive_character_text_spliiter.py`)

#### Why Basic `CharacterTextSplitter` Breaks
`CharacterTextSplitter` splits on a **single** separator (default `"\n\n"`). If a paragraph is longer than `chunk_size` and has no double newline inside it, `CharacterTextSplitter` cannot split it cleanly and emits an oversized chunk.

#### How `RecursiveCharacterTextSplitter` Fixes It
`RecursiveCharacterTextSplitter` tries an ordered list of separators:
```python
separators=["\n\n", "\n", ". ", " ", ""]
```
It first splits on paragraphs (`\n\n`). Only if a piece still exceeds `chunk_size=100` does it fall back to single newlines (`\n`), then sentences (`. `), then words (` `), and finally individual characters (`""`). This keeps paragraphs and sentences intact whenever possible while still respecting the size budget.

#### Note on Filename
The script filename in the repository has a typo (`5_recursive_character_text_spliiter.py` with two `i`s).

#### Hands-On Exercises
1. **Compare both splitters**: Uncomment `splitter1` (`CharacterTextSplitter`) and run the script to see how the final long paragraph behaves compared to `RecursiveCharacterTextSplitter`.
2. **Add overlap**: Change `chunk_overlap=0` to `chunk_overlap=20` and inspect how context bridges across split boundaries.

### Lesson 6: Semantic Chunking (`6_semantic_chunking.py`)

#### What It Builds
Instead of cutting text by character count, `SemanticChunker` splits text into sentences, embeds consecutive sentence groups with `OpenAIEmbeddings()`, measures cosine distance between adjacent groups, and places chunk boundaries where the semantic distance spikes—indicating a topic shift.

#### Key Parameters

| Parameter | Value in Script | What It Controls |
| :--- | :--- | :--- |
| `embeddings` | `OpenAIEmbeddings()` | Vector model used to measure sentence-to-sentence similarity |
| `breakpoint_threshold_type` | `"percentile"` | Statistical rule for detecting topic shifts (alternatives: `"standard_deviation"`, `"interquartile"`) |
| `breakpoint_threshold_amount` | `70` | Splits whenever distance exceeds the 70th percentile of all adjacent distances |

#### Trade-Offs
- **Pros**: Groups sentences by meaning (`Q3 Results`, `Model Y Performance`, `Production Challenges`) without needing explicit headers.
- **Cons**: Requires embedding API calls during chunking (slower and more expensive than recursive splitting), and chunk sizes can vary widely.

#### Hands-On Exercises
1. **Install dependency**: Run `pip install langchain-experimental` if not already installed, then run `python 6_semantic_chunking.py`.
2. **Tune sensitivity**: Compare `breakpoint_threshold_amount=50` (more, smaller chunks) vs. `90` (fewer, larger chunks) and try `breakpoint_threshold_type="standard_deviation"`.

### Lesson 7: Agentic / LLM-Guided Chunking (`7_agentic_chunking.py`)

#### What It Builds
Uses an LLM (`ChatOpenAI(model="gpt-3.5-turbo", temperature=0)`) to read the raw text and insert a custom delimiter (`<<<SPLIT>>>`) wherever a human editor would divide topics, while respecting a soft length guideline (~200 characters). Python then splits on `<<<SPLIT>>>` and strips empty strings.

#### Trade-Offs vs. Other Chunkers

| Strategy | Speed & Cost | Topic Awareness | Determinism |
| :--- | :--- | :--- | :--- |
| Recursive Character (Lesson 5) | Instant, free | Structure only | 100% deterministic |
| Semantic (Lesson 6) | Moderate (embedding calls) | Good | Deterministic for fixed model |
| Agentic / LLM (Lesson 7) | Slowest & priciest (LLM tokens) | Highest | Risk of LLM editing/dropping text |

#### Hands-On Exercises
1. **Check text fidelity**: Verify programmatically that `"".join(clean_chunks)` matches the original characters of `tesla_text` (LLMs occasionally rephrase or drop punctuation).
2. **Upgrade the model**: Swap `gpt-3.5-turbo` for `gpt-4o-mini` and test on a messier document with mixed headings, bullet lists, and side notes.

### Lesson 8: Multi-Modal RAG (`8_multi_modal_rag.py`)

#### Why Standard RAG Fails on Rich PDFs
Standard text splitters strip images and scramble multi-column layouts or tables into unreadable flat text. Multi-Modal RAG solves this by preserving the original structure of text, tables, and images while still making everything searchable in a standard vector database.

#### Pipeline Architecture (5 Stages)

| Stage | Function | What Happens |
| :--- | :--- | :--- |
| 1. Partition | `partition_document()` | Uses `unstructured.partition.pdf.partition_pdf` with `strategy="hi_res"`, `infer_table_structure=True` (HTML tables), and `extract_image_block_to_payload=True` (base64 images). |
| 2. Structure-Aware Chunking | `create_chunks_by_title()` | Groups elements by section headings (`max_characters=3000`, `new_after_n_chars=2400`, `combine_text_under_n_chars=500`) instead of blind fixed-width cuts. |
| 3. AI Search Summaries | `summarise_chunks()` + `create_ai_enhanced_summary()` | Text-only chunks stay as raw text; chunks with tables or images are sent to `gpt-4o` to produce a dense, searchable description. |
| 4. Dual-Payload Indexing | `create_vector_store()` | Embeds the searchable summary into ChromaDB (`page_content`), while storing the untouched `raw_text`, `tables_html`, and `images_base64` inside `metadata["original_content"]`. |
| 5. Multimodal Generation | `generate_final_answer()` | Retrieves top-`k` chunks by summary similarity, unpacks the original text, HTML tables, and base64 images from metadata, and passes all of them to `gpt-4o` for the final answer. |

#### Key Concept: "Embed the Summary, Answer with the Original"
You do not need multimodal embeddings to build effective Multi-Modal RAG. Summarizing images and tables into rich text makes them discoverable via standard text embeddings (`text-embedding-3-small`), while passing the original base64 images and HTML tables at generation time prevents information loss from lossy summaries.

#### Bug Fixed During Notebook Conversion
In the original notebook (`Cell 13`), the `"YOUR TASK: ..."` instructions inside `create_ai_enhanced_summary()` were accidentally indented inside `if tables:`. As a result, chunks containing **images without tables** never received the summarization instructions. The converted `8_multi_modal_rag.py` fixes this indentation and removes the duplicate ingestion run from the notebook.

#### Hands-On Exercises
1. **Inspect what Unstructured extracts**: Run `8_multi_modal_rag.py` on `./docs/attention-is-all-you-need.pdf` and inspect `chunks_export.json` to compare `enhanced_content` vs. `metadata.original_content`.
2. **Test a visual question**: Change `query` in `main()` to ask about the Transformer encoder–decoder diagram (Figure 1) and verify that the retrieved chunk includes `images_base64`.
3. **Cost optimization**: Switch `create_ai_enhanced_summary()` to a cheaper vision model (e.g., `gpt-4o-mini`) while keeping `gpt-4o` for `generate_final_answer()`, and compare retrieval quality.

## Part 3: Advanced Retrieval & Ranking (Lessons 9–13)

### Lesson 9: Retrieval Methods (`9_retrieval_methods.py`)

#### Comparing Three ChromaDB Search Modes
This script queries `db/chroma_db` to contrast three built-in LangChain retriever strategies (Methods 2 and 3 are commented out so you can toggle them one at a time):

| Method | `search_type` | Key Parameters | Best Used When |
| :--- | :--- | :--- | :--- |
| 1. Basic Similarity | `"similarity"` (default) | `k=3` | Fast baseline when you always want the top `k` nearest chunks |
| 2. Score Threshold | `"similarity_score_threshold"` | `k=3`, `score_threshold=0.3` | Preventing irrelevant chunks from entering the prompt on off-topic queries |
| 3. Maximum Marginal Relevance (MMR) | `"mmr"` | `k=3`, `fetch_k=10`, `lambda_mult=0.5` | Broad questions where top similarity results repeat the same information |

#### Key Concept: Balancing Relevance vs. Diversity (`lambda_mult`)
MMR first fetches a wider pool (`fetch_k=10`), picks the single most relevant chunk, and iteratively selects subsequent chunks that are both relevant to the query **and** dissimilar to already-selected chunks. `lambda_mult=1.0` behaves like pure similarity; `lambda_mult=0.0` maximizes diversity.

#### Hands-On Exercises
1. **Uncomment Methods 2 & 3**: Run the script with `"How do you plant tomatoes in a garden?"` to see Method 2 return 0 documents while Method 1 still returns 3 irrelevant company chunks.
2. **Sweep `lambda_mult`**: On a broad query like `"What does Tesla build?"`, compare `lambda_mult=0.2` vs. `0.8` to see how chunk variety changes.

### Lesson 10: Multi-Query Retrieval (`10_multi_query_retrieval.py`)

#### Why Single-Query Retrieval Misses Relevant Chunks
A user's phrasing (`"How does Tesla make money?"`) might not match the exact wording in your corpus (e.g., `"automotive revenue"`, `"energy storage business"`, `"vehicle deliveries"`). A single embedding vector looks in only one region of vector space.

#### How Multi-Query Retrieval Works
1. **Structured Query Expansion**: Defines a Pydantic schema `QueryVariations(queries: List[str])` and calls `llm.with_structured_output(QueryVariations)` with `gpt-4o` (`temperature=0`) to generate 3 alternative angles on the original query.
2. **Fan-Out Retrieval**: Loops through each generated query, retrieves `k=5` chunks from `db/chroma_db`, and collects all result lists into `all_retrieval_results`.

#### What's Missing Here (Bridge to Lesson 11)
Running 3 queries with `k=5` produces 15 documents across 3 separate lists—often with duplicates and no unified ranking. Lesson 11 solves this with Reciprocal Rank Fusion.

#### Hands-On Exercises
1. **Inspect overlap**: Run `python 10_multi_query_retrieval.py` and count how many unique chunks appear across the 3 query lists versus duplicates.
2. **Test vague queries**: Replace `original_query` with an ambiguous question like `"Big tech acquisitions"` and examine how the generated variations broaden recall.

### Lesson 11: Reciprocal Rank Fusion (`11_reciprocal_rank_fusion.py`)

#### What It Builds
Extends Lesson 10 by implementing `reciprocal_rank_fusion(chunk_lists, k=60)` from scratch to deduplicate and merge the ranked lists returned by Multi-Query Retrieval into a single unified ranking.

#### The RRF Formula
For each unique chunk $d$, its fused score sums its reciprocal rank across every query list in which it appears:

$$\text{RRF}(d) = \sum_{i} \frac{1}{k + \text{rank}_i(d)}$$

- `position` (`rank`) is 1-indexed (`1` for the top result in a query list).
- `k=60` is the standard smoothing constant: it prevents a single #1 ranking from completely drowning out a document that consistently ranks #2 or #3 across multiple query variations.
- Notice that RRF uses **rank positions only**, never raw similarity scores—which is also why it works when fusing completely different retrieval engines (like vector search + BM25 in Lesson 12).

#### Hands-On Exercises
1. **Trace the math**: Read the verbose output of `reciprocal_rank_fusion()` and verify how a chunk appearing in 2 or 3 query lists overtakes a chunk that appeared at position 1 in only 1 list.
2. **Experiment with `k`**: Compare `k=1` (heavily favors #1 positions) vs. `k=60` (smoother consensus weighting) on the final top 5 ranking.
3. **Complete the RAG loop**: Pass the top 5 chunks from `fused_results` into a `gpt-4o` prompt (as in Lesson 3) to generate a final answer for `"How does Tesla make money?"`.

### Lesson 12: Hybrid Search (`12_hybrid_search.py`)

#### Why Neither Vector Search Nor Keyword Search Alone Is Enough

| Retrieval Method | How It Works | Strong At | Weak At |
| :--- | :--- | :--- | :--- |
| **Dense (Vector / Semantic)** | Embeds query and chunks into cosine-similarity space (`OpenAIEmbeddings` + `Chroma`) | Paraphrases, synonyms, conceptual queries (e.g., `"space exploration company"` -> SpaceX) | Exact identifiers, product codes, numbers, or rare terms (e.g., `"7.5 billion"`, `"Cybertruck"`) |
| **Sparse (BM25 / Keyword)** | Scores exact term frequency & inverse document frequency (`BM25Retriever`) | Exact names, SKUs, numbers, acronyms | Zero-overlap paraphrases (e.g., `"space exploration company"` fails if those words are absent) |
| **Hybrid (`EnsembleRetriever`)** | Runs both retrievers and fuses their ranked lists with weighted Reciprocal Rank Fusion (RRF) | Mixed queries combining conceptual intent + exact entities | Slightly higher setup complexity; requires tuning `weights` |

#### How `EnsembleRetriever` Works in `12_hybrid_search.py`
```python
hybrid_retriever = EnsembleRetriever(
    retrievers=[vector_retriever, bm25_retriever],
    weights=[0.7, 0.3],
)
```
- `weights=[0.7, 0.3]` prioritizes semantic understanding (70%) while still boosting exact keyword matches (30%).
- Under the hood, LangChain's `EnsembleRetriever` combines rankings using weighted Reciprocal Rank Fusion rather than raw scores (since cosine similarity and BM25 scores live on completely different scales).
- Notice the disambiguation chunks in `CHUNKS` (Apple the company vs. apple orchard, Python the language vs. python snake, Java coffee vs. Java programming): semantic search disambiguates meaning, while BM25 anchors exact entity names.

#### Note Fixed During Notebook Conversion
The original notebook commented `weights=[0.7, 0.3]` as `"Equal weight to vector and keyword search"`. In `12_hybrid_search.py`, the comment is corrected to reflect the actual 70/30 split.

#### Hands-On Exercises
1. **Tune the weights**: Test `weights=[0.5, 0.5]` and `weights=[0.2, 0.8]` on `"purchase cost 7.5 billion"` and `"space exploration company"` to see how ranking shifts.
2. **Test polysemy**: Query `"snake length"` vs. `"AI coding language"` and observe how the hybrid retriever separates `"python snake"` from `"Python programming language"`.
3. **Check keyword stuffing**: Notice chunk 8 (`"Tesla Tesla Tesla financial quarterly results..."`). Inspect how BM25 vs. vector search ranks that noisy chunk when querying `"company performance Tesla"`.

### Lesson 13: Two-Stage Retrieval with Reranking (`13_reranker.py`)

#### The Core Problem: Bi-Encoders vs. Cross-Encoders
First-stage retrievers (vector search and BM25) are fast because they score documents independently or via precomputed embeddings (**bi-encoder** architecture). Because the query and document never attend to each other token-by-token, noisy near-matches—like `"The Tesla coil was invented by Nikola Tesla in 1891"`—can sneak into the top results when you ask about `"Tesla financial performance"`.

A **reranker** (`CohereRerank` with `rerank-english-v3.0`) is a **cross-encoder**: it reads the `(query, document)` pair jointly and assigns a much more accurate relevance score. It is too slow to run over millions of documents, so you combine both into a **two-stage retrieval pipeline**:

1. **Stage 1 — High-Recall Retrieval**: Pull a wide candidate pool (`k=15` from vector + `k=15` from BM25 via `EnsembleRetriever`) so the right chunks are almost certainly included somewhere in the candidate list.
2. **Stage 2 — High-Precision Reranking**: Pass those candidates into `CohereRerank(model="rerank-english-v3.0", top_n=10)` to push the truly relevant chunks to the very top.
3. **Stage 3 — Focused Generation**: Feed only the top 5 reranked chunks (`reranked_docs[:5]`) to `gpt-4o`, reducing prompt noise, token cost, and hallucination risk.

#### Bug Fixed During Notebook Conversion
In the original notebook (`Cell 15`), the code sliced `retrieved_docs[:5]` and `reranked_docs[:5]` but printed `"BEFORE (Hybrid Top 3):"` and `"AFTER (Reranked Top 3):"`. The converted `13_reranker.py` fixes the headers to `Top 5`.

#### Hands-On Exercises
1. **Inspect relevance scores**: Print `doc.metadata.get("relevance_score")` for each document in `reranked_docs` to see the exact confidence gap between Tesla financial chunks and noisy chunks like the Nikola Tesla coil sentence.
2. **Vary recall depth (`k`)**: Change `build_hybrid_retriever(documents, k=15)` to `k=5` vs. `k=25` and measure whether important facts are missed at low `k`.
3. **Combine Lessons 8, 12, and 13**: Replace the synthetic `CHUNKS` list with persisted ChromaDB chunks from `8_multi_modal_rag.py` to build a production-grade **Multi-Modal + Hybrid + Reranked** RAG pipeline.
