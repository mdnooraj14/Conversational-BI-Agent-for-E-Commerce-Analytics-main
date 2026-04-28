# Conversational BI Agent for E-Commerce Analytics

A powerful, conversational Business Intelligence (BI) agent built with **Streamlit**, **DuckDB**, and **Groq**. This application allows users to ask plain English questions about the **Instacart Market Basket dataset** (containing over 3.4M orders) and instantly receive SQL queries, data tables, and dynamic charts.

## Features

- **Conversational Interface:** Ask questions in plain English (e.g., *"Top 10 departments by order volume"* or *"Which aisles have the highest reorder rate?"*).
- **Text-to-SQL with LLM:** Uses the **Llama 3.1 8B Instant** model via the **Groq API** to translate natural language into optimized SQL queries.
- **Custom In-Memory RAG Pipeline:** Features a lightweight, zero-dependency Retrieval-Augmented Generation (RAG) system using TF-IDF and Cosine Similarity. It intelligently chunks the database schema, enriches metadata (like row counts and tags), and indexes previous Q&A turns to provide highly focused context to the LLM.
- **Self-Correcting Queries:** Automatically attempts to fix and retry failed SQL queries up to 3 times by providing the error context back to the LLM.
- **Dynamic Visualizations:** Automatically selects and renders the most appropriate chart type (bar, line, pie, scatter, histogram, or table) using **Plotly**.
- **Fast Local Analytics:** Powered by **DuckDB** for blazing fast, in-memory analytical processing on local CSV files.

## Tech Stack

- **Frontend:** Streamlit
- **Database Engine:** DuckDB
- **LLM Provider:** Groq (`llama-3.1-8b-instant`)
- **Visualizations:** Plotly Express & Graph Objects
- **Data Manipulation:** Pandas
- **RAG Layer:** Custom built with pure Python (TF-IDF vectorizer, semantic chunker)

## Project Structure

```text
├── app.py               # Main Streamlit application
├── requirements.txt     # Python dependencies
└── utils/               # Utility modules
    ├── charts.py        # Plotly chart rendering logic
    ├── db.py            # DuckDB initialization and query execution
    ├── rag.py           # Custom RAG pipeline (Chunker, TF-IDF Embedder, VectorStore)
    └── schema.py        # Schema definitions and context extraction
```

## Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone <repository_url>
   cd Conversational-BI-Agent-for-E-Commerce-Analytics-main
   ```

2. **Install dependencies:**
   Make sure you have Python installed, then run:
   ```bash
   pip install -r requirements.txt
   ```

3. **Get a Groq API Key:**
   Sign up at [console.groq.com](https://console.groq.com) and generate a free API key.

4. **Prepare the Data:**
   Download the Instacart Market Basket dataset CSV files and place them in a folder (e.g., `./data`). The required files are:
   - `orders.csv`
   - `products.csv`
   - `aisles.csv`
   - `departments.csv`
   - `order_products__prior.csv`
   - `order_products__train.csv`

## Running the Application

Start the Streamlit server:

```bash
streamlit run app.py
```

Once the app opens in your browser:
1. Enter your **Groq API Key** in the sidebar.
2. Specify the path to your **Data Directory** containing the CSVs.
3. Click **Load Dataset** to initialize DuckDB and build the RAG index.
4. Start asking questions in the chat!
