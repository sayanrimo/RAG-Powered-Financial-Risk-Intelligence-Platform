import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from transformers import pipeline

# --- NLTK Resource Fix ---
# Check and download the required NLTK resource to prevent LookupError
try:
    # Attempt to find the resource without downloading
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    print("Downloading NLTK 'vader_lexicon' resource...")
    nltk.download('vader_lexicon')
    
# --- Initialization ---
# Initialize VADER sentiment analyzer
VADER_SIA = SentimentIntensityAnalyzer()

# Initialize FinBERT pipeline (this requires 'transformers' and 'torch' installed)
try:
    # Load the finbert-tone model
    FINBERT_PIPELINE = pipeline("sentiment-analysis", model="yiyanghkust/finbert-tone")
    print("FinBERT model loaded successfully.")
except Exception as e:
    FINBERT_PIPELINE = None
    print(f"WARNING: FinBERT model failed to load. Ensure torch/transformers are installed. Error: {e}")

# --- Utility Functions (Assuming these were previously defined) ---

def vader_sentiment(text: str) -> float:
    """Returns VADER compound score (-1.0 to 1.0) for a single text."""
    return VADER_SIA.polarity_scores(text)['compound']

def finbert_sentiment(text: str) -> str:
    """Returns FinBERT label ('Positive', 'Negative', 'Neutral') for a single text."""
    if not FINBERT_PIPELINE:
        return "N/A"
    return FINBERT_PIPELINE(text)[0]['label']

def score_news_dataframe(news_df: pd.DataFrame, text_column: str = 'title', method: str = 'finbert') -> pd.DataFrame:
    """
    Scores a DataFrame of news titles using the specified sentiment method.
    Adds 'sentiment_label' and 'compound_score'.
    """
    if news_df.empty:
        return news_df

    if method == 'finbert' and FINBERT_PIPELINE:
        texts = news_df[text_column].tolist()
        results = FINBERT_PIPELINE(texts)
        scores = {'Positive': 1.0, 'Negative': -1.0, 'Neutral': 0.0}
        news_df['sentiment_label'] = [res['label'] for res in results]
        news_df['compound_score'] = news_df['sentiment_label'].map(scores)
        
    elif method == 'vader':
        news_df['compound_score'] = news_df[text_column].apply(vader_sentiment)
        news_df['sentiment_label'] = news_df['compound_score'].apply(
            lambda x: 'Positive' if x > 0.05 else ('Negative' if x < -0.05 else 'Neutral')
        )
    else:
        news_df['sentiment_label'] = 'N/A'
        news_df['compound_score'] = 0.0
        
    return news_df

def aggregate_sentiment(news_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregates news scores by ticker."""
    if 'compound_score' not in news_df.columns:
        return pd.DataFrame()
        
    summary = news_df.groupby('ticker')['compound_score'].mean().reset_index()
    summary.rename(columns={'compound_score': 'average_compound'}, inplace=True)
    counts = news_df.groupby('ticker').size().reset_index(name='article_count')
    summary = summary.merge(counts, on='ticker')
    
    return summary

def sentiment_time_series(news_df: pd.DataFrame, freq: str = 'D') -> pd.DataFrame:
    """Calculates the rolling average sentiment score over time for each ticker."""
    if 'date' not in news_df.columns or 'compound_score' not in news_df.columns:
        return pd.DataFrame()
        
    df = news_df[['date', 'ticker', 'compound_score']].copy()
    df['date'] = pd.to_datetime(df['date'])
    df = df.set_index('date')
    
    sentiment_ts = df.groupby('ticker')['compound_score'].resample(freq).mean().unstack(level=0)
    sentiment_ts = sentiment_ts.rolling(window=7, min_periods=1).mean().dropna(how='all')
    
    return sentiment_ts

def sentiment_trend_plot(sentiment_ts: pd.DataFrame, title: str) -> go.Figure:
    """Plots the time series of sentiment trends."""
    if sentiment_ts.empty:
        return go.Figure().update_layout(title="No Sentiment Trend Data")
        
    fig = px.line(sentiment_ts, 
                  x=sentiment_ts.index, 
                  y=sentiment_ts.columns, 
                  title=title, 
                  labels={'value': 'Avg Sentiment Score', 'date': 'Date'})
    
    fig.update_layout(yaxis_range=[-1.0, 1.0], yaxis_zeroline=True, legend_title_text="Ticker")
    return fig

def sentiment_heatmap_plot(news_df: pd.DataFrame, title: str) -> go.Figure:
    """Plots a heatmap showing the daily distribution of sentiment labels by ticker."""
    if news_df.empty:
        return go.Figure().update_layout(title="No Sentiment Heatmap Data")
    
    df = news_df.copy()
    df['date'] = pd.to_datetime(df['date']).dt.date
    
    pivot_table = df.groupby(['date', 'ticker', 'sentiment_label']).size().unstack(fill_value=0)
    pivot_table['Sentiment_Intensity'] = pivot_table.get('Positive', 0) - pivot_table.get('Negative', 0)
    heatmap_data = pivot_table['Sentiment_Intensity'].unstack(level='ticker').fillna(0)
    
    fig = px.imshow(heatmap_data.T, 
                    aspect="auto", 
                    color_continuous_scale='RdYlGn', 
                    zmin=-10, zmax=10, 
                    title=title,
                    labels={'x': 'Date', 'y': 'Ticker', 'color': 'Sentiment Intensity (P-N)'})
    
    fig.update_xaxes(tickangle=45)
    return fig
    
# --- Placeholder/Existing Simple NLP Functions used by news_agent in agents.py ---

# NOTE: These names are used by agents.py for the single text analysis tab (Chat / RAG / NLP). 
# They must be defined to avoid import errors.

def analyze_sentiment(text: str) -> float:
    """Wrapper to return the compound score for the single-text analysis tab."""
    return vader_sentiment(text)

def extract_entities(text: str) -> list[dict]:
    """Placeholder for Named Entity Recognition (NER)."""
    # This assumes a simple NER function or placeholder was previously defined.
    # We return a mock list to prevent errors in the app.py UI.
    return [{"Entity": "N/A", "Label": "NER analysis requires separate model."}]
