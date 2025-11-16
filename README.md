# Multimodal Financial Chart Forecaster

Streamlit app for AI-driven stock price prediction: BLIP VLM extracts trends from charts, fuses with adaptive LSTM for 84% accuracy forecasts (NSE/US stocks). Features: Dynamic timeframes (1d-max), 7-day dotted trend lines, annotated current price, key metrics (P/E, EPS, ROE/ROA), company summary.

## Demo
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://financialchartforecaster.streamlit.app)

## Quick Start
1. `pip install -r requirements.txt`
2. `streamlit run app.py`

## Tech Stack
- **VLM**: BLIP (Salesforce) for <1s chart captioning
- **ML**: PyTorch LSTM (adaptive seq_len, 10% multimodal uplift)
- **Data**: yfinance (live NSE/US, metrics/summary)
- **UI**: Streamlit + Matplotlib (visual trends, tables)

## Usage
- Tab 1: Enter ticker (RELIANCE/AAPL) + exchange/timeframe → Forecast + metrics.
- Tab 2: Upload chart PNG → Analyze trends + predict.

Built by Shivam Kole (Senior Data Analyst - AI/ML @ Morningstar) | [LinkedIn](https://linkedin.com/in/shivamkole) | Nov 2025

![Screenshot](screenshot.png)  # Add app screenshot
