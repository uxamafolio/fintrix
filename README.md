# Fintrix AI 📈

> **Real-time, multi-asset trading signal engine** with backtesting, alerting, and paper trading capabilities.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://github.com/pre-commit/pre-commit)

Fintrix AI is a production-grade quantitative trading system that generates real-time trading signals across multiple assets (crypto and gold), provides comprehensive backtesting capabilities, and supports paper trading with risk management.

## ✨ Features

### 🎯 Signal Generation
- **Multi-asset support**: BTC, ETH, SOL, XRP, ADA, DOGE, BNB, LINK (crypto) + XAUUSD (gold)
- **Multiple timeframes**: 1m, 15m, 30m, 1h with automatic resampling
- **Advanced strategy**: EMA crossover + RSI filter + pullback detection + ATR-based stops
- **Configurable parameters**: Per-symbol and per-timeframe parameter optimization

### 📊 Backtesting Engine
- **Event-driven architecture** with realistic fills, slippage, and commissions
- **Comprehensive metrics**: Win rate, Profit factor, Sharpe ratio, Maximum drawdown, CAGR
- **Walk-forward analysis** with parameter optimization guard against overfitting
- **Multiple take-profit levels** with position scaling

### 🔍 Real-time Scanner
- **Async multi-symbol scanning** with rate limiting and error handling
- **Signal deduplication** to prevent duplicate alerts
- **Risk management** with portfolio exposure limits and position sizing
- **Telegram integration** for instant signal notifications

### 💰 Paper Trading
- **Binance Testnet integration** for risk-free testing
- **Full order management**: Market, limit, stop orders with partial fills
- **Real-time PnL tracking** and position management
- **Risk controls**: Max positions, daily loss limits, correlation checks

### 📈 Dashboard & Monitoring
- **Streamlit dashboard** with real-time signal monitoring
- **Performance analytics** with interactive charts
- **System health monitoring** and connection status
- **Historical analysis** and trade reporting

### 🏗️ Production-Ready
- **Async architecture** with proper error handling and retries
- **Structured logging** with JSON output and correlation IDs
- **Configuration management** via YAML and environment variables
- **Docker support** with multi-service architecture
- **Comprehensive testing** with unit, integration, and smoke tests

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- Git

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/fintrix-ai/fintrix-ai.git
   cd fintrix-ai
   ```

2. **Install dependencies**
   ```bash
   # Using Poetry (recommended)
   pip install poetry
   poetry install

   # Or using pip
   pip install -r requirements.txt
   ```

3. **Set up environment**
   ```bash
   cp .env.example .env
   # Edit .env with your API keys
   ```

4. **Run setup**
   ```bash
   # Create data directories
   mkdir -p data/{raw,processed,results}
   mkdir -p logs
   