import yfinance as yf
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# --- Core Data Functions ---

def download_price_df(tickers, period="1y", interval="1d"):
    """
    Return DataFrame of prices for single or multiple tickers.
    Uses 'Adj Close' if available, otherwise falls back to 'Close'.
    """
    data = yf.download(tickers, period=period, interval=interval, progress=False)

    if data.empty:
        print(f"WARNING: No data downloaded for tickers: {tickers}")
        return pd.DataFrame()

    # Choose price column
    if isinstance(data.columns, pd.MultiIndex):
        available = list(data.columns.levels[0])
        price_col = None
        if "Adj Close" in available:
            price_col = "Adj Close"
        elif "Close" in available:
            price_col = "Close"
        else:
            raise KeyError(f"No 'Adj Close' or 'Close' in downloaded data. Available: {available}")
        prices = data[price_col]
    else:
        # Single ticker
        if "Adj Close" in data.columns:
            prices = data[["Adj Close"]]
        elif "Close" in data.columns:
            prices = data[["Close"]]
        else:
            raise KeyError(f"No 'Adj Close' or 'Close' in downloaded data. Available: {data.columns}")
        if isinstance(tickers, str):
            prices.columns = [tickers]
        elif len(tickers) == 1:
            prices.columns = tickers

    prices = prices.dropna(axis=1, how="all")
    return prices.dropna(how="all")


def compute_returns(prices):
    """Compute daily returns DataFrame from price DataFrame."""
    return prices.pct_change().dropna()

def compute_portfolio_returns(prices_df, weights=None):
    """Compute portfolio returns from prices DataFrame and weights vector."""
    rets = compute_returns(prices_df)
    if weights is None:
        weights = np.array([1.0 / rets.shape[1]] * rets.shape[1])  # equal weights
    else:
        weights = np.array(weights)
        if len(weights) != rets.shape[1]:
            raise ValueError("weights length must match number of tickers")
    port = (rets * weights).sum(axis=1)
    return port

# --- Core Risk Metric Functions ---

def var_and_es(returns_series, alpha=0.05):
    """Compute Value-at-Risk and Expected Shortfall for a returns series."""
    # VaR is the alpha percentile (e.g., 5th percentile)
    var = np.percentile(returns_series, 100 * alpha)
    # ES is the average of returns worse than VaR
    es = returns_series[returns_series <= var].mean()
    return float(var), float(es)

def sentiment_adjusted_var(combined_df):
    """
    REQUIRED FIX: Adjusts VaR using the average compound sentiment score.
    Assumes input DataFrame (combined_df) has 'VaR 95%' and 'average_compound' columns.
    Formula: Adjusted VaR = Standard VaR * (1 - average_compound)
    """
    if 'VaR 95%' not in combined_df.columns or 'average_compound' not in combined_df.columns:
         raise ValueError("Input DataFrame for sentiment_adjusted_var must contain 'VaR 95%' and 'average_compound'.")

    # The 'VaR 95%' column already represents a loss (a negative return percentile turned positive).
    # We apply the sentiment score as a dampening/amplifying factor.
    adjusted_var = combined_df['VaR 95%'] * (1 - combined_df['average_compound'])
    
    # Return a DataFrame structured for display in app.py
    return pd.DataFrame({
        'VaR 95%': combined_df['VaR 95%'], 
        'Sentiment-Adjusted VaR': adjusted_var
    })


# --- Plotting Functions ---

def cumulative_returns_plot(returns_df, title="Cumulative Returns"):
    """Plot cumulative returns."""
    cum = (1 + returns_df).cumprod()
    fig = px.line(cum, x=cum.index, y=cum.columns, title=title)
    fig.update_layout(legend_title_text="Ticker")
    return fig


def correlation_heatmap(returns_df, title="Correlation Matrix"):
    """Plot correlation heatmap."""
    corr = returns_df.corr()
    fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", title=title)
    return fig


def rolling_volatility_plot(returns_df, window=21, title="Rolling Volatility"):
    """Rolling volatility (annualized)."""
    rv = returns_df.rolling(window=window).std() * np.sqrt(252)  # annualized
    fig = px.line(rv, x=rv.index, y=rv.columns, title=f"{title} (window={window} days)")
    fig.update_layout(legend_title_text="Ticker")
    return fig


def rolling_var_plot(returns_df, window=60, alpha=0.05, title="Rolling VaR"):
    """Compute rolling historical Value-at-Risk for each ticker."""
    # VaR is the negative of the alpha percentile (since VaR is a loss measure)
    var_df = returns_df.rolling(window).apply(
        lambda x: np.percentile(x, 100 * alpha), raw=True
    )
    fig = px.line(
        var_df,
        x=var_df.index,
        y=var_df.columns,
        title=f"{title} (window={window} days, alpha={alpha})",
    )
    fig.update_layout(legend_title_text="Ticker")
    return fig


def rolling_var_for_portfolio(returns_series, window=60, alpha=0.05):
    """Rolling VaR for a *portfolio* returns Series."""
    roll_var = returns_series.rolling(window).apply(
        lambda x: np.percentile(x, 100 * alpha), raw=True
    )
    fig = px.line(
        x=roll_var.index,
        y=roll_var.values,
        labels={"x": "Date", "y": "VaR"},
        title=f"Rolling Portfolio VaR (window={window} days)",
    )
    return fig


def returns_histogram_with_var(returns_series, var=None, title="Returns Distribution"):
    """Plot returns histogram with optional VaR marker."""
    df = returns_series.dropna()
    fig = px.histogram(df, nbins=60, title=title)
    if var is not None:
        fig.add_vline(
            x=var,
            line_dash="dash",
            line_color="red",
            annotation_text=f"VaR={var:.4f}",
            annotation_position="top left",
        )
    return fig


# -------------------
# Wrapper for agents.py
# -------------------
def risk_analysis(ticker, period="1y"):
    """High-level wrapper for risk analysis of a single ticker."""
    prices = download_price_df(ticker, period=period)
    if prices.empty:
        return {"error": f"No data for {ticker}"}

    returns = compute_returns(prices)

    # Note: VaR/ES calculated here is for the full period, not rolling
    var, es = var_and_es(returns.iloc[:, 0])  # first column (single ticker) 

    return {
        "cumulative_returns": cumulative_returns_plot(returns, title=f"{ticker} Cumulative Returns"),
        "volatility": rolling_volatility_plot(returns, title=f"{ticker} Rolling Volatility"),
        "VaR_plot": rolling_var_plot(returns, title=f"{ticker} Rolling VaR"),
        "histogram": returns_histogram_with_var(returns.iloc[:, 0], var),
        "metrics": {"VaR": var, "ES": es},
    }
