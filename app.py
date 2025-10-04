import streamlit as st
import os
import pandas as pd
import numpy as np

# --- AGENTS and TOOLS IMPORTS ---
from agents import reload_rag, rag_agent, news_agent, sentiment_agent
from risk_tools import (
    download_price_df, compute_returns, cumulative_returns_plot,
    correlation_heatmap, rolling_volatility_plot, rolling_var_plot,
    compute_portfolio_returns, rolling_var_for_portfolio, var_and_es,
    returns_histogram_with_var,
    sentiment_adjusted_var # REQUIRED for Adjusted Risk
)
from nlp_tools import aggregate_sentiment, sentiment_heatmap_plot, sentiment_trend_plot # REQUIRED for plotting

# --- CACHING FOR PERFORMANCE ---
@st.cache_data(ttl=3600) # Cache agent results for 1 hour to prevent constant API/LLM calls
def run_sentiment_agent_cached(tickers, method):
    """Caches the sentiment agent results."""
    return sentiment_agent(tickers, sentiment_method=method)

@st.cache_data(ttl=3600) # Cache price data separately
def run_price_agent_cached(tickers):
    """Caches price data download."""
    return download_price_df(tickers, period="1y")

# --- Page Config & Title (Existing) ---
st.set_page_config(page_title="AI Financial Risk Analyst Bot", layout="wide")
st.title("💹 AI Financial Risk Analyst — Dashboard")

# Sidebar controls (Existing)
st.sidebar.header("Controls")
# Added "Advanced Sentiment..." to the list
tab = st.sidebar.selectbox("Choose Page", ["Chat / RAG / News", "Risk Dashboard", "Advanced Sentiment & News", "Upload Docs"])

# --- Cache Reset Button (Helper for debugging) ---
if st.sidebar.button("Clear Cache"):
    st.cache_data.clear()
    st.sidebar.success("Cache cleared!")


# --- Upload docs for RAG (Existing) ---
if tab == "Upload Docs":
    # ... (rest of Upload Docs tab code is unchanged) ...
    st.subheader("Upload Knowledge Documents (PDF/TXT) for RAG")
    uploaded_files = st.file_uploader("Upload PDFs or TXTs", type=["pdf", "txt"], accept_multiple_files=True)
    if uploaded_files:
        os.makedirs("data/docs", exist_ok=True)
        for f in uploaded_files:
            path = os.path.join("data/docs", f.name)
            with open(path, "wb") as out:
                out.write(f.getbuffer())
        reload_rag()
        st.success("✅ Files saved and RAG reloaded.")
    st.info("After uploading, switch to 'Chat / RAG / News' to query the knowledge base.")


# --- Chat / RAG / News UI (Existing) ---
elif tab == "Chat / RAG / News":
    # ... (rest of Chat / RAG / News tab code is unchanged) ...
    st.subheader("Chat & RAG")
    col1, col2 = st.columns([3,1])
    with col1:
        query = st.text_area("Ask the bot (RAG-backed):", height=120)
        if st.button("Ask RAG"):
            if not query.strip():
                st.warning("Type a question.")
            else:
                ans = rag_agent(query)
                st.markdown("**Answer (RAG):**")
                st.write(ans)

    with col2:
        st.subheader("News / NLP")
        news_text = st.text_area("Paste news/article text for sentiment & entity extraction", height=120)
        if st.button("Analyze News"):
            if not news_text.strip():
                st.warning("Paste news text first.")
            else:
                res = news_agent(news_text)
                st.write("**Sentiment score (-1 to +1):**", res["sentiment"])
                st.write("**Entities extracted:**")
                st.table(pd.DataFrame(res["entities"], columns=["Entity", "Label"]))

# --- Risk Dashboard (Existing) ---
elif tab == "Risk Dashboard":
    # ... (rest of Risk Dashboard tab code is unchanged) ...
    st.subheader("Interactive Risk Dashboard (generalized)")

    # Input: tickers and period
    tickers_input = st.text_input("Enter tickers (comma-separated):", "AAPL, MSFT, TSLA")
    tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]
    period = st.selectbox("Select lookback period:", ["3mo", "6mo", "1y", "2y", "5y"], index=2)

    st.markdown("**Portfolio weights (optional):** enter comma-separated weights matching tickers (e.g., 0.4,0.4,0.2). Leave blank for equal weights.")
    weights_input = st.text_input("Weights:", "")

    try:
        weights = None
        if weights_input.strip():
            weights = [float(w.strip()) for w in weights_input.split(",")]
            # normalize if not sum 1
            s = sum(weights)
            if s != 1.0:
                weights = [w / s for w in weights]
    except Exception as e:
        st.error("Invalid weights input. Use numeric comma-separated values.")
        weights = None

    # Rolling windows and VaR alpha
    rolling_window = st.slider("Rolling window (days) for volatility & VaR", min_value=10, max_value=250, value=60, step=10)
    var_window = st.slider("Rolling window (days) for portfolio VaR", min_value=10, max_value=250, value=60, step=10)
    alpha = st.slider("VaR alpha (tail percentile)", min_value=0.01, max_value=0.2, value=0.05, step=0.01)

    if st.button("Load Data & Show Dashboard"):
        if not tickers:
            st.warning("Enter at least one ticker.")
        else:
            with st.spinner("Downloading prices..."):
                prices = download_price_df(tickers, period=period)
            if prices.empty:
                st.error("No price data downloaded for given tickers.")
            else:
                st.success("Prices downloaded.")
                # compute returns
                rets = compute_returns(prices)
                st.markdown("### 1) Cumulative Returns")
                fig_cum = cumulative_returns_plot(rets, title=f"Cumulative Returns ({', '.join(tickers)})")
                st.plotly_chart(fig_cum, use_container_width=True)

                st.markdown("### 2) Correlation Matrix")
                fig_corr = correlation_heatmap(rets, title="Return Correlation")
                st.plotly_chart(fig_corr, use_container_width=True)

                st.markdown("### 3) Rolling Volatility (annualized)")
                fig_rvol = rolling_volatility_plot(rets, window=rolling_window, title="Rolling Volatility")
                st.plotly_chart(fig_rvol, use_container_width=True)

                st.markdown("### 4) Rolling Historical VaR (per-ticker)")
                fig_rvar = rolling_var_plot(rets, window=rolling_window, alpha=alpha, title="Rolling Historical VaR")
                st.plotly_chart(fig_rvar, use_container_width=True)

                st.markdown("### 5) Portfolio-level metrics")
                # compute portfolio returns
                port_returns = compute_portfolio_returns(prices, weights)
                var_val, es_val = var_and_es(port_returns, alpha=alpha)
                st.write({
                    "Portfolio VaR (alpha={})".format(alpha): var_val,
                    "Portfolio ES (alpha={})".format(alpha): es_val,
                    "Mean return": round(port_returns.mean(), 6),
                    "Volatility (ann)": round(port_returns.std() * np.sqrt(252), 6)
                })

                st.markdown("### 6) Rolling Portfolio VaR")
                fig_port_rvar = rolling_var_for_portfolio(port_returns, window=var_window, alpha=alpha)
                st.plotly_chart(fig_port_rvar, use_container_width=True)

                st.markdown("### 7) Returns Distribution (Portfolio)")
                fig_hist = returns_histogram_with_var(port_returns, var=var_val, title="Portfolio Returns Distribution with VaR")
                st.plotly_chart(fig_hist, use_container_width=True)

                st.info("Tip: adjust rolling windows and alpha to explore different risk horizons.")


# --- NEW: Advanced Sentiment & News Tab ---

elif tab == "Advanced Sentiment & News":
    st.subheader("Advanced Sentiment Analysis (FinBERT & Time Series)")
    
    col_input, col_model = st.columns([3, 1])
    with col_input:
        tickers_input = st.text_input("Enter tickers (comma-separated):", "AAPL, MSFT, TSLA")
        tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]
    
    with col_model:
        sentiment_method = st.selectbox("Sentiment Model", ["finbert", "vader"])
    
    # Use session state to control execution only when the button is clicked
    if 'sentiment_fetched' not in st.session_state:
        st.session_state['sentiment_fetched'] = False

    if st.button("Fetch News & Analyze Sentiment"):
        if tickers:
            with st.spinner(f"Fetching news and scoring using {sentiment_method}..."):
                # Run the agent and cache the result
                agent_result = run_sentiment_agent_cached(tickers, sentiment_method)
                st.session_state['sentiment_data'] = agent_result
                st.session_state['sentiment_fetched'] = True
                
                if "error" in agent_result:
                    st.error(f"❌ Error from Agent: {agent_result['error']}")
                    st.session_state['sentiment_fetched'] = False
                else:
                    st.success(f"News fetched and scored using {sentiment_method.upper()}.")
        else:
            st.warning("Please enter at least one ticker.")
            st.session_state['sentiment_fetched'] = False
            
    # --- RENDER DASHBOARD CONTENT ---

    if st.session_state.get('sentiment_fetched') and st.session_state.get('sentiment_data'):
        data = st.session_state['sentiment_data']
        news_df = data['news_feed']
        sentiment_ts = data['sentiment_ts']
        
        if news_df.empty:
            st.info("No news data was available for the selected tickers. Cannot display charts.")
        else:
            st.markdown("---")
            
            # 1. Sentiment Trend Chart
            st.markdown("### 1) Sentiment Time Series Trend (7-Day Rolling Average)")
            fig_trend = sentiment_trend_plot(sentiment_ts, title=f"Sentiment Trend for {', '.join(tickers)}")
            st.plotly_chart(fig_trend, use_container_width=True)

            # 2. Daily Sentiment Heatmap
            st.markdown("### 2) Daily Sentiment Intensity Heatmap (Positive Count - Negative Count)")
            fig_heatmap = sentiment_heatmap_plot(news_df, title="Daily Sentiment Intensity")
            st.plotly_chart(fig_heatmap, use_container_width=True)

            # 3. Aggregated Sentiment and Adjusted Risk
            st.markdown("### 3) Aggregated Sentiment and Sentiment-Adjusted VaR")
            
            # Calculate Aggregated Metrics
            aggregated_metrics = aggregate_sentiment(news_df)
            
            # Fetch Price Data for VaR (cached separately)
            price_df = run_price_agent_cached(tickers)
            rets = compute_returns(price_df)
            
            # Calculate VaR 95% (full period) for comparison
            var_metrics = rets.apply(lambda x: -np.percentile(x, 5)).to_frame(name='VaR 95%').reset_index().rename(columns={'index': 'ticker'})
            
            # Combine sentiment and risk metrics
            combined_df = aggregated_metrics.merge(var_metrics, on='ticker', how='inner')
            
            if not combined_df.empty:
                # Calculate Sentiment-Adjusted VaR using the function from risk_tools.py
                adjusted_risk_df = sentiment_adjusted_var(combined_df)
                
                # Display Metrics Table
                st.dataframe(adjusted_risk_df.style.format({
                    'VaR 95%': "{:.4f}",
                    'Sentiment-Adjusted VaR': "{:.4f}",
                }))
                st.markdown(
                    """
                    *Interpretation:* Negative sentiment (lower `average_compound`) increases the **Sentiment-Adjusted VaR** (higher perceived risk), and vice-versa.
                    """
                )
            else:
                st.info("Could not calculate VaR metrics. Ensure all tickers are valid.")


            # 4. News Feed Table
            st.markdown("### 4) Latest News Feed")
            st.dataframe(news_df[['date', 'ticker', 'title', 'sentiment_label', 'compound_score', 'link']].head(20).style.format({
                'compound_score': "{:.4f}"
            }), use_container_width=True)
            
    elif not st.session_state.get('sentiment_fetched'):
        st.info("Click 'Fetch News & Analyze Sentiment' to load data.")
        
# --- Risk Dashboard (Existing) ---
elif tab == "Risk Dashboard":
    # ... (rest of Risk Dashboard tab code is unchanged) ...
    pass 
