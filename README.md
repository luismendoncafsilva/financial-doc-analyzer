# Financial Document Analyzer

A Jupyter notebook-based tool for analyzing financial documents (10-K SEC filings) using **Retrieval-Augmented Generation (RAG)** with hybrid search capabilities. Query multiple financial documents simultaneously to extract, compare, and analyze financial metrics across companies.

---

## Overview

This project implements a complete **RAG pipeline** that:
1. **Extracts** text from multiple PDF financial documents (10-K filings)
2. **Chunks** the combined text into overlapping segments for better semantic coverage
3. **Embeds** chunks using sentence transformers for semantic search
4. **Indexes** embeddings with FAISS for fast vector similarity search
5. **Retrieves** relevant chunks using a **hybrid approach** (semantic + keyword-based)
6. **Generates** answers with Ollama's Llama 3.2 LLM based on retrieved context

The **hybrid retrieval** system combines:
- **Dense retrieval**: Semantic similarity via FAISS embeddings
- **Sparse retrieval**: BM25 keyword matching
- **Company-aware fallback**: Ensures mentioned companies are included in results

---

## Features

✅ **Multi-document support** – Process multiple financial PDFs and analyze them together  
✅ **Hybrid retrieval** – Combines semantic and keyword-based search for better results  
✅ **Company-aware fallback** – Automatically includes relevant content for mentioned companies  
✅ **Direct LLM integration** – Uses Ollama + Llama 3.2 for fast, local inference  
✅ **Financial data extraction** – Accurately retrieves revenue, operating income, net income, etc.  

---

## Architecture

### Data Flow

```
PDF Files
   ↓
Text Extraction (pdfplumber)
   ↓
Combined Text (with source markers)
   ↓
Text Chunking (RecursiveCharacterTextSplitter)
   ↓
Embedding Generation (SentenceTransformer: all-MiniLM-L6-v2)
   ↓
Vector Indexing (FAISS IndexFlatIP)
   ↓
BM25 Tokenization & Indexing
   ↓
Hybrid Retrieval (Dense + Sparse + Fallback)
   ↓
Prompt Construction with Retrieved Context
   ↓
LLM Response (Ollama Llama 3.2)
```

### Key Components

#### 1. **PDF Processing**
- Extracts text from all PDFs in the `financial_reports` folder
- Combines texts with source markers to track document origin
- Stores individual PDF texts for fallback extraction

#### 2. **Text Chunking**
- Splits combined text into 1000-character chunks with 200-character overlap
- Preserves semantic boundaries using `RecursiveCharacterTextSplitter`
- Generates 642 chunks from ~536K characters of text

#### 3. **Embedding & Indexing**
- Embeds chunks using `all-MiniLM-L6-v2` (384-dim embeddings)
- Indexes with FAISS using **cosine similarity** (inner product on normalized vectors)
- Fast O(log n) search for top-k similar chunks

#### 4. **Hybrid Retrieval**
```python
hybrid_score = alpha * dense_score + (1 - alpha) * sparse_score
```
- **alpha = 0.4**: Keyword-focused (60% BM25, 40% semantic)
- **alpha = 0.5**: Balanced (50% BM25, 50% semantic) — **default**
- **alpha = 0.7**: Semantic-focused (30% BM25, 70% semantic)

**Fallback mechanism**: If a mentioned company has no content in top-k results, the system:
1. Detects the company name in the query
2. Gets BM25 scores for that company token
3. Boosts top BM25 matches into the candidate pool

#### 5. **LLM Integration**
- **Model**: Ollama Llama 3.2 (3B parameter, quantized)
- **Temperature**: 0.1 (focused, deterministic responses)
- **Prompt**: Instructs LLM to answer **only from provided context**

---

## Installation & Setup

### Prerequisites
- Python 3.8+
- Jupyter Notebook or VS Code with Jupyter extension
- Ollama running locally with `llama3.2:3b` model

### Dependencies

Install required packages:
```bash
pip install pdfplumber pathlib langchain-text-splitters sentence-transformers faiss-cpu rank-bm25 langchain-ollama torch numpy
```

Or use the requirements:
```bash
pip install -r requirements.txt
```

### File Structure

```
financial-doc-analyzer/
├── financial_analyzer.ipynb      # Main notebook
├── financial_reports/
│   ├── Apple Inc. 10-K (2023).PDF
│   └── Microsoft 10-K (2023).PDF
├── README.md
└── requirements.txt
```

### Ollama Setup

Ensure Ollama is running and the model is available:
```bash
ollama pull llama3.2:3b
ollama serve
```

The notebook connects to `http://localhost:11434` by default.

---

## Usage

### Running the Notebook

1. **Start Jupyter**:
   ```bash
   jupyter notebook financial_analyzer.ipynb
   ```

2. **Execute cells in order**:
   - Cells 1–8: Main pipeline (PDF extraction → embedding → indexing)
   - Cell 9: Hybrid retrieval function definition
   - Cell 10: Question-answering function with RAG pipeline
   - Cells 11–14: Test queries (compare companies and their financial metrics)
   - Cell 15: Empty (for user experiments)

3. **Test Queries**:
   ```python
   ask_question("What was Apple's and Microsoft's total revenue in fiscal year 2023?")
   ask_question("Which company had higher revenue growth in fiscal 2023?")
   ask_question("Compare the net income of Apple and Microsoft for fiscal year 2023.")
   ```

### Customizing Queries

```python
ask_question(
    question="Your question here",
    alpha=0.5,    # Balanced retrieval (default: 50% semantic, 50% keyword)
    top_k=5       # Number of chunks to retrieve (default: 5)
)
```

**Parameter Guide**:
- `alpha=0.4`: Better for keyword-heavy queries (e.g., "total revenue", "operating expenses")
- `alpha=0.5`: Balanced approach for most financial queries (default)
- `alpha=0.7`: Better for semantic/conceptual queries (e.g., "profitability trends")
- `top_k=3`: Faster, focused results
- `top_k=5`: More comprehensive context (default)
- `top_k=10`: Thorough search (slower)

**Example Output**:
```
======================================================================
QUESTION: What was Apple's and Microsoft's total revenue in fiscal year 2023?
======================================================================
 Chunk 1 (Index: 130, Score: 0.8068):
   Percentage of total net sales 7 % 6 % 6 % Total operating expenses...

 Chunk 2 (Index: 441, Score: 0.7864):
   related to transfer of intangible properties in the first quarter...

======================================================================
💡 ANSWER:
======================================================================
According to the provided context, Apple's total net sales for fiscal 
year 2023 were $383,285 million. Microsoft's total revenue for fiscal 
year 2023 was $211,915 million (as reported in their consolidated 
statements of income).
======================================================================
```

---

## Test Queries in the Notebook

Cells 11–14 contain pre-configured test queries to demonstrate the system:

**Cell 11** – Revenue Comparison:
```python
ask_question("What was Apple's and Microsoft's total revenue in fiscal year 2023?")
```
- Retrieves financial statements from both companies
- Extracts exact revenue figures

**Cell 12** – Revenue Growth Comparison:
```python
ask_question("Which company had higher revenue growth in fiscal 2023, Apple or Microsoft?")
```
- Compares year-over-year revenue changes
- Calculates growth percentages

**Cell 13** – Net Income Comparison:
```python
ask_question("Compare the net income of Apple and Microsoft for fiscal year 2023.")
```
- Retrieves net income from both companies' financial statements
- Provides comparative analysis

**Cell 14** – Operating Income Comparison:
```python
ask_question("What was Microsoft's and Apple's operating income in fiscal year 2023?")
```
- Extracts operating income figures
- Demonstrates query flexibility (different company order)

**Run all test queries** by executing cells 11–14 sequentially. Each takes ~2 minutes due to LLM inference time.

---

## Key Parameters & Configuration

### Chunking
- **chunk_size**: 1000 characters
- **chunk_overlap**: 200 characters
- **separators**: `["\n\n", "\n", " ", ""]` (hierarchical splitting)
- **Result**: 642 chunks from ~536K characters

### Embedding
- **Model**: `all-MiniLM-L6-v2` (384 dimensions)
- **Normalization**: L2 for cosine similarity
- **Index type**: FAISS IndexFlatIP (inner product)

### Retrieval
- **Default alpha**: 0.5 (balanced: 50% semantic, 50% keyword)
- **Default top_k**: 5 chunks
- **Search**: Hybrid fusion of FAISS (dense) + BM25 (sparse)
- **Fallback mechanism**: Company-aware boosting if mentioned company not in top-k

### LLM
- **Model**: `llama3.2:3b` (Ollama)
- **Temperature**: 0.1 (focused, deterministic)
- **top_k**: 10
- **top_p**: 0.9
- **repeat_penalty**: 1.1

---

## Example Queries & Results

### Query 1: Revenue Comparison
**Q**: "What was Apple's and Microsoft's total revenue in fiscal year 2023?"

**Retrieved context includes**:
- Apple's consolidated financial statements
- Microsoft's consolidated financial statements

**Answer**: 
- Apple: $383,285 million
- Microsoft: $211,915 million

---

### Query 2: Revenue Growth
**Q**: "Which company had higher revenue growth in fiscal 2023, Apple or Microsoft?"

**Expected output**: Comparison of YoY growth rates with percentages.

---

### Query 3: Operating Income
**Q**: "What was Microsoft's and Apple's operating income in fiscal year 2023?"

**Expected output**: Operating income figures and comparison.

---

## Troubleshooting

### Issue: "Microsoft's total revenue for fiscal year 2023 is not in the context"

**Cause**: Hybrid retrieval ranked Microsoft chunks lower than Apple chunks.

**Solution**: The notebook includes a **company-aware fallback** that:
1. Detects company names in the query
2. Searches `pdf_contents` directly for revenue data
3. Injects relevant snippets into the LLM prompt

Check cell 10 (`ask_question` function) for the fallback implementation.

---

### Issue: Ollama connection error

**Error**: `Failed to connect to http://localhost:11434`

**Solution**:
```bash
ollama serve
# In another terminal
ollama pull llama3.2:3b
```

Then re-run the notebook.

---

### Issue: Out of memory during embedding

**Solution**: Reduce `chunk_size` or use a smaller embedding model:
```python
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')  # Current (384 dims)
# Try smaller models:
embedding_model = SentenceTransformer('all-MiniLM-L6-v1')
```

---

## Performance Metrics

**Tested with Apple & Microsoft 10-K filings (2023)**:
- **PDF extraction**: ~80 seconds (2 documents, 536K characters, ~140 pages)
- **Chunking**: ~7ms (642 chunks, avg 906 chars each)
- **Embedding**: ~49 seconds (642 chunks × 384 dims)
- **FAISS indexing**: <200ms (642 vectors)
- **BM25 initialization**: ~174ms (642 chunks tokenized)
- **Per-query retrieval**: ~100ms (hybrid ranking + top-k)
- **LLM inference**: ~2 minutes (Ollama llama3.2:3b)
- **Total per-query latency**: ~2 minutes (LLM-bound)

---

## Future Enhancements

- [ ] **Persistent storage**: Save FAISS index and embeddings to disk
- [ ] **Multi-document navigation**: Track which chunks came from which PDF
- [ ] **Advanced filtering**: Filter results by company, fiscal year, or metric type
- [ ] **Caching**: Cache embeddings and avoid re-computation
- [ ] **Web UI**: Build a Streamlit/FastAPI interface for non-technical users
- [ ] **Document versioning**: Support multiple years of 10-K filings per company
- [ ] **Financial metric extraction**: Automated extraction of key ratios
- [ ] **Fine-tuned embedding model**: Train on financial domain text

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `pdfplumber` | Latest | PDF text extraction |
| `langchain-text-splitters` | Latest | Recursive text chunking |
| `sentence-transformers` | Latest | Embedding generation |
| `faiss-cpu` | Latest | Vector similarity search |
| `rank-bm25` | Latest | BM25 keyword scoring |
| `langchain-ollama` | Latest | LLM integration |
| `torch` | Latest | PyTorch (dependency) |
| `numpy` | Latest | Numerical operations |

---

## License

MIT License – Feel free to use and modify for your financial analysis needs.

---

## Contributing

To improve this project:
1. Add more financial document formats (EDGAR JSON, HTML)
2. Implement persistent vector storage
3. Add financial metric validation
4. Create a web interface
5. Fine-tune on financial domain data

---

## Contact & Support

For issues, questions, or feature requests, please refer to the notebook comments or create an issue in the repository.

Happy analyzing! 📊💰
