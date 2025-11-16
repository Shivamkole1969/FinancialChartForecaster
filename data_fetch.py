import yfinance as yf
import matplotlib.pyplot as plt
import pandas as pd
import os
import json
from datetime import datetime, timedelta

def fetch_stock_data(ticker='RELIANCE.NS', period='1y'):
    data = yf.download(ticker, period=period, progress=False)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.droplevel(1)  # Flatten MultiIndex
    data['Returns'] = data['Close'].pct_change()
    data.dropna(inplace=True)
    return data

def generate_chart(data, ticker, save_path='chart.png', trend_factor=1.0, future_days=7, currency='INR'):
    if len(data) < 2:
        raise ValueError("Insufficient data for chart")
    
    fig, ax = plt.subplots(figsize=(12, 7))
    dates = data.index
    closes = data['Close']
    
    # Main line plot
    ax.plot(dates, closes, label='Historical Close', color='blue', linewidth=2)
    
    # Annotate current price
    last_close = closes.iloc[-1]
    if isinstance(last_close, pd.Series):
        current_price = float(last_close.iloc[0]) if pd.notna(last_close.iloc[0]) else 0.0
    else:
        current_price = float(last_close) if pd.notna(last_close) else 0.0
    ax.annotate(f"Current: {current_price:.2f} {currency}", xy=(dates[-1], current_price), xytext=(10, 10), 
                textcoords='offset points', fontsize=12, fontweight='bold', color='red',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                ha='left', va='bottom')
    
    # Dotted future trend (7 days default)
    last_date = dates[-1]
    last_close = current_price
    prev_close = float(closes.iloc[-2]) if len(closes) > 1 else last_close
    if isinstance(prev_close, pd.Series):
        prev_close = float(prev_close.iloc[0])
    slope = last_close - prev_close if pd.notna(prev_close) else 0.0
    future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=future_days)
    future_closes = [last_close + i * slope * trend_factor for i in range(1, future_days + 1)]
    
    color = 'green' if trend_factor > 1 else 'red' if trend_factor < 1 else 'gray'
    ax.plot(future_dates, future_closes, label=f'Expected Trend (Next {future_days} Days)', 
            color=color, linestyle='--', linewidth=2, alpha=0.7)
    
    ax.set_title(f"{ticker} Price Chart ({currency})")
    ax.set_xlabel('Date')
    ax.set_ylabel(f'Price ({currency})')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Chart saved: {os.path.abspath(save_path)} (Current: {current_price:.2f} {currency}, Factor: {trend_factor})")
    return save_path

if __name__ == "__main__":
    ticker = 'RELIANCE.NS'
    data = fetch_stock_data(ticker)
    print("Data tail:\n", data.tail())
    chart_path = generate_chart(data, ticker, trend_factor=1.0, currency='INR')
    data.to_csv('stock_data.csv')
    print(f"CSV saved: {os.path.abspath('stock_data.csv')}")