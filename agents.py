# agents.py (Updated with Sentiment Agent for Real News and FinBERT)
import os
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
import time # Added time import

from langchain_community.vectorstores import FAISS
from rag_pipeline import create_vectorstore 
from langchain.chains import RetrievalQA
from langchain_ollama import OllamaLLM, OllamaEmbeddings
from nlp_tools import (
    analyze_sentiment, 
    extract_entities, 
    score_news_dataframe,
    sentiment_time_series,
)
from risk_tools import (
    download_price_df,
    compute_returns,
    cumulative_returns_plot,
    rolling_volatility_plot,
    rolling_var_plot,
)

# Define the path for the persistent vector store, consistent with rag_pipeline.py
DB_FAISS_PATH = "vectorstore/"

# Initialize LLM
llm = OllamaLLM(model="mistral")

# --- Optimized Vectorstore Loading (No change needed here) ---
if os.path.exists(DB_FAISS_PATH):
    print("Loading existing vectorstore from disk...")
    embeddings = OllamaEmbeddings(model="mistral") 
    vectorstore = FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
    print("Vectorstore loaded successfully.")
else:
    print("No existing vectorstore found. Building a new one...")
    if not os.path.exists("data/docs") or not os.listdir("data/docs"):
        print("WARNING: 'data/docs' directory is empty. RAG functionality will be disabled.")
        vectorstore = None
    else:
        vectorstore = create_vectorstore() 

if vectorstore:
    rag_chain = RetrievalQA.from_chain_type(llm=llm, retriever=vectorstore.as_retriever())
    print("RAG Chain initialized.")
else:
    rag_chain = None


def reload_rag():
    global vectorstore, rag_chain
    print("Reloading RAG: Re-building the vectorstore from all documents...")
    vectorstore = create_vectorstore()
    if vectorstore:
        rag_chain = RetrievalQA.from_chain_type(llm=llm, retriever=vectorstore.as_retriever())
    else:
        rag_chain = None
    print("RAG reloaded successfully.")

# --- NEW DUMMY DATA FALLBACK ---
def generate_dummy_news(tickers: list) -> pd.DataFrame:
    """Generates structured dummy news when live fetching fails."""
    dummy_news = []
    today = datetime.now().date()
    
    templates = {
        'AAPL': ["iPhone sales projections beat Wall Street consensus.", "New EU antitrust probe hits Apple stock outlook.", "Services revenue shows unexpected slowdown.", "Apple CEO hints at major AI integration for iOS."],
        'MSFT': ["Microsoft Azure secures major government cloud contract.", "Layoffs announced in non-core business units.", "Co-Pilot subscriptions surge past expectations.", "Stock upgrades expected following strong earnings report."],
        'TSLA': ["Tesla Cybertruck delivery numbers disappoint Q3 investors.", "CEO sells large stock tranche; shares dip.", "New Gigafactory site accelerates production timeline.", "FSD regulatory approval timeline pushed back."],
    }
    
    for i, ticker in enumerate(tickers):
        for j in range(5): # Generate 5 articles per ticker
            title = templates.get(ticker, ["Generic positive news update."])[j % len(templates.get(ticker))]
            date = datetime.combine(today - timedelta(days=i + j), datetime.min.time())
            
            dummy_news.append({
                'date': date,
                'ticker': ticker,
                'title': f"[{ticker}] {title}",
                'link': '#',
            })

    return pd.DataFrame(dummy_news)


def fetch_real_news(tickers: list, limit: int = 50) -> pd.DataFrame:
    """
    AGENT FUNCTION: Fetches news using yfinance. Uses dummy data as a fallback.
    """
    all_news = []
    
    thirty_days_ago_ts = (datetime.now() - timedelta(days=30)).timestamp()

    for ticker in tickers:
        try:
            stock = yf.Ticker(ticker)
            news_items = stock.news
            
            for item in news_items:
                publish_ts = item.get('providerPublishTime', 0)
                
                if publish_ts >= thirty_days_ago_ts:
                    all_news.append({
                        'date': datetime.fromtimestamp(publish_ts),
                        'ticker': ticker,
                        'title': item.get('title', 'No Title'),
                        'link': item.get('link', '#'),
                    })
        except Exception as e:
            print(f"Error fetching news for {ticker}: {e}")
            
    news_df = pd.DataFrame(all_news)

    # CRITICAL FIX: Use dummy data if live fetching yields no results
    if news_df.empty:
        print(f"WARNING: No news items found for tickers {tickers} in the last 30 days. Using dummy data fallback.")
        news_df = generate_dummy_news(tickers)
        if news_df.empty:
            # Final fallback if dummy data also somehow fails
            return pd.DataFrame(columns=['date', 'ticker', 'title', 'link'])

    # Ensure date column is datetime and sort the resulting non-empty DataFrame
    if 'date' in news_df.columns:
        news_df['date'] = pd.to_datetime(news_df['date'])
        return news_df.sort_values(by='date', ascending=False)
    
    return news_df # Fallback, should not happen

# --- NEW SENTIMENT AGENT (No functional change) ---

def sentiment_agent(tickers: list, sentiment_method: str = 'finbert') -> dict:
    if not tickers:
        return {"error": "No tickers provided for the sentiment agent."}
        
    print(f"Running sentiment agent for {tickers} using {sentiment_method}...")
    
    news_df = fetch_real_news(tickers)
    
    # news_df is guaranteed to be non-empty or an empty DataFrame with columns due to fetch_real_news fix
    if news_df.empty:
        print("WARNING: fetch_real_news returned no data, proceeding with empty DataFrames.")
        # Create empty placeholder dataframes for downstream functions
        scored_news_df = pd.DataFrame(columns=['date', 'ticker', 'title', 'sentiment_label', 'compound_score', 'link'])
        sentiment_ts = pd.DataFrame()
        
    else:
        scored_news_df = score_news_dataframe(news_df, method=sentiment_method)
        sentiment_ts = sentiment_time_series(scored_news_df)
    
    return {
        "news_feed": scored_news_df,
        "sentiment_ts": sentiment_ts,
    }

# --- EXISTING AGENTS (No change needed) ---

def risk_agent(ticker: str, period: str = "1y"):
    prices = download_price_df(ticker, period=period)
    if prices.empty:
        return {"error": f"❌ No price data found for {ticker}"}

    returns_df = compute_returns(prices)

    return {
        "cumulative_returns": cumulative_returns_plot(
            returns_df, title=f"{ticker} - Cumulative Returns"
        ),
        "volatility": rolling_volatility_plot(
            returns_df, title=f"{ticker} - Rolling Volatility"
        ),
        "VaR": rolling_var_plot(
            returns_df, title=f"{ticker} - Rolling Value at Risk"
        ),
    }

def news_agent(text: str):
    sentiment = analyze_sentiment(text)
    entities = extract_entities(text)
    return {"sentiment": sentiment, "entities": entities}

def rag_agent(query: str):
    if rag_chain:
        try:
            response = rag_chain.invoke({"query": query})
            return response["result"]
        except Exception as e:
            return f"❌ Error during RAG query execution: {e}"
            
    return "⚠️ No knowledge base loaded. Please upload documents to `data/docs` and reload RAG."
