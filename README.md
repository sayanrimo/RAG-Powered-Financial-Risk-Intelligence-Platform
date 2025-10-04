💹 RAG-Powered Financial Risk Intelligence Platform
This project implements a sophisticated financial dashboard using a modular, agent-based architecture, combining cutting-edge LLM (Large Language Model) and RAG (Retrieval-Augmented Generation) techniques with traditional quantitative risk analytics.

✨ Key Features
RAG (Retrieval-Augmented Generation): Utilizes Ollama (Mistral) and FAISS vector indexing to allow users to chat with uploaded internal documents (PDFs, TXT) for context-aware financial research.

Advanced Sentiment Agent: A dedicated agent that fetches real-time news and scores the sentiment using the financial-specific FinBERT transformer model.

Sentiment-Adjusted Risk: Calculates the Sentiment-Adjusted Value-at-Risk (VaR), integrating market sentiment into core portfolio risk metrics.

Comprehensive Risk Analytics: Features rolling volatility, correlation heatmaps, portfolio VaR, and Expected Shortfall (ES).

Modular Architecture: Built with Python and Streamlit, separated into logical modules (agents.py, nlp_tools.py, risk_tools.py, rag_pipeline.py) for scalability and maintenance.

⚙️ Setup and Installation
Prerequisites
Ollama: Ensure you have Ollama installed and running locally, with the mistral model pulled:

ollama pull mistral

NLTK Data: Download the necessary NLTK lexicon:

python -m nltk.downloader vader_lexicon

Installation Steps
Clone the repository:

git clone [https://github.com/sayanrimo/RAG-Powered-Financial-Risk-Intelligence-Platform](https://github.com/sayanrimo/RAG-Powered-Financial-Risk-Intelligence-Platform) FINANCIAL_BOT
cd FINANCIAL_BOT

Create and activate a virtual environment:

python -m venv venv
source venv/bin/activate  # macOS/Linux
.\venv\Scripts\activate   # Windows

Install dependencies:

pip install -r requirements.txt

🚀 How to Run the Application
Run the Streamlit application from the root directory:

streamlit run app.py

Access the dashboard in your browser (usually http://localhost:8501).

📁 Project Structure
FINANCIAL BOT/
│
├── agents.py           # Core agent logic (News Fetching, Sentiment Scoring, RAG Chain)
├── app.py              # Main Streamlit dashboard UI and orchestration
├── nlp_tools.py        # FinBERT/VADER sentiment functions and plotting utilities
├── rag_pipeline.py     # Document loading, splitting, and FAISS vector store management
├── risk_tools.py       # All quantitative risk metrics (VaR, Volatility, Sentiment-Adjusted VaR)
├── requirements.txt    # Python dependencies
├── README.md           # Project documentation
│
├── data/               # Stores raw data (e.g., placeholder news, price data cache)
│   └── docs/           # Place for user-uploaded PDFs/TXTs for RAG
└── vectorstore/        # Stores FAISS index files for RAG
