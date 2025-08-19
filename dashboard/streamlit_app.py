"""Streamlit dashboard for Fintrix AI monitoring"""

import streamlit as st
import asyncio
import logging
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timezone, timedelta
from pathlib import Path
import sys
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.settings import get_settings
from src.data.store import DataStore
from src.scanner.dedup import SignalDeduplicator
from src.scanner.risk import RiskManager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page config
st.set_page_config(
    page_title="Fintrix AI Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
    }
    .positive { color: #2E8B57; }
    .negative { color: #DC143C; }
    .neutral { color: #708090; }
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=60)
def load_settings():
    """Load settings with caching"""
    return get_settings()


@st.cache_data(ttl=300)
def load_recent_signals(hours=24):
    """Load recent signals with caching"""
    try:
        settings = load_settings()
        deduplicator = SignalDeduplicator(settings)
        signals = deduplicator.get_recent_signals(hours=hours)
        return signals
    except Exception as e:
        st.error(f"Failed to load signals: {e}")
        return []


@st.cache_data(ttl=300)
def load_backtest_results():
    """Load recent backtest results"""
    try:
        settings = load_settings()
        data_store = DataStore(settings.data_dir)
        available = data_store.get_available_data()
        
        results = []
        for filename in available.get('results', []):
            if filename.startswith('backtest_'):
                result = data_store.load_backtest_result(filename)
                if result:
                    results.append(result)
                    
        return sorted(results, key=lambda x: x.end_date, reverse=True)[:10]
    except Exception as e:
        st.error(f"Failed to load backtest results: {e}")
        return []


@st.cache_data(ttl=300)
def load_paper_trading_results():
    """Load recent paper trading results"""
    try:
        settings = load_settings()
        results_dir = Path(settings.data_dir) / "results"
        
        paper_results = []
        for file_path in results_dir.glob("paper_trading_*.json"):
            try:
                with open(file_path, 'r') as f:
                    data = json.load(f)
                    data['filename'] = file_path.name
                    paper_results.append(data)
            except Exception as e:
                logger.warning(f"Failed to load {file_path}: {e}")
                
        return sorted(paper_results, key=lambda x: x.get('session_date', ''), reverse=True)[:10]
    except Exception as e:
        st.error(f"Failed to load paper trading results: {e}")
        return []


def create_signals_chart(signals):
    """Create signals chart"""
    if not signals:
        return go.Figure()
        
    # Convert signals to DataFrame
    data = []
    for signal in signals:
        data.append({
            'timestamp': signal.timestamp,
            'symbol': signal.symbol,
            'timeframe': signal.timeframe,
            'direction': signal.direction.value,
            'entry_price': signal.entry_price,
            'confidence': signal.confidence,
            'risk_reward': signal.risk_reward_ratio
        })
        
    df = pd.DataFrame(data)
    
    if df.empty:
        return go.Figure()
        
    # Group by hour for time series
    df['hour'] = pd.to_datetime(df['timestamp']).dt.floor('H')
    hourly_counts = df.groupby(['hour', 'direction']).size().reset_index(name='count')
    
    fig = px.bar(
        hourly_counts,
        x='hour',
        y='count',
        color='direction',
        title="Signals Over Time",
        color_discrete_map={'LONG': '#2E8B57', 'SHORT': '#DC143C'}
    )
    
    fig.update_layout(
        xaxis_title="Time (UTC)",
        yaxis_title="Number of Signals",
        hovermode='x unified'
    )
    
    return fig


def create_performance_chart(backtest_results):
    """Create performance comparison chart"""
    if not backtest_results:
        return go.Figure()
        
    # Extract performance data
    data = []
    for result in backtest_results:
        data.append({
            'date': result.end_date.strftime('%Y-%m-%d'),
            'return_pct': result.total_return_pct,
            'sharpe_ratio': result.sharpe_ratio,
            'max_drawdown': result.max_drawdown_pct,
            'win_rate': result.win_rate
        })
        
    df = pd.DataFrame(data)
    
    if df.empty:
        return go.Figure()
        
    fig = go.Figure()
    
    # Add return percentage
    fig.add_trace(go.Scatter(
        x=df['date'],
        y=df['return_pct'],
        mode='lines+markers',
        name='Return %',
        line=dict(color='#1f77b4')
    ))
    
    fig.update_layout(
        title="Backtest Performance Over Time",
        xaxis_title="Date",
        yaxis_title="Return %",
        hovermode='x unified'
    )
    
    return fig


def create_equity_curve(backtest_result):
    """Create equity curve chart"""
    if not backtest_result or not backtest_result.equity_curve:
        return go.Figure()
        
    equity_data = backtest_result.equity_curve
    
    timestamps = [point['timestamp'] for point in equity_data]
    equity_values = [point['equity'] for point in equity_data]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=timestamps,
        y=equity_values,
        mode='lines',
        name='Equity',
        line=dict(color='#1f77b4', width=2)
    ))
    
    # Add initial capital line
    fig.add_hline(
        y=backtest_result.initial_capital,
        line_dash="dash",
        line_color="gray",
        annotation_text="Initial Capital"
    )
    
    fig.update_layout(
        title="Equity Curve",
        xaxis_title="Time",
        yaxis_title="Portfolio Value ($)",
        hovermode='x unified'
    )
    
    return fig


def show_metrics_placeholder():
    st.header("System Metrics (Placeholder)")
    st.info("Metrics such as Win Rate, Profit Factor, Max Drawdown, Sharpe Ratio, and Equity Curve will be displayed here once available.")
    # TODO: Connect to backtest results and live signal data

def main():
    """Main dashboard function"""
    st.title("📈 Fintrix AI Dashboard")
    st.markdown("Real-time monitoring for your quantitative trading system")
    
    # Sidebar controls
    st.sidebar.title("Controls")
    
    # Auto-refresh toggle
    auto_refresh = st.sidebar.checkbox("Auto Refresh (30s)", value=True)
    
    if auto_refresh:
        st.sidebar.markdown("🔄 Auto-refreshing...")
        # Auto-refresh every 30 seconds
        import time
        time.sleep(30)
        st.rerun()
        
    # Manual refresh button
    if st.sidebar.button("🔄 Refresh Now"):
        st.cache_data.clear()
        st.rerun()
        
    # Time range selector
    time_range = st.sidebar.selectbox(
        "Signal Time Range",
        ["1 hour", "6 hours", "24 hours", "7 days"],
        index=2
    )
    
    hours_map = {"1 hour": 1, "6 hours": 6, "24 hours": 24, "7 days": 168}
    selected_hours = hours_map[time_range]
    
    # Load data
    try:
        settings = load_settings()
        signals = load_recent_signals(selected_hours)
        backtest_results = load_backtest_results()
        paper_results = load_paper_trading_results()
        
        # System status
        st.header("📊 System Status")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Scanner Status", "🟢 Active" if True else "🔴 Inactive")
            
        with col2:
            st.metric("Recent Signals", len(signals))
            
        with col3:
            if signals:
                latest_signal_time = max(s.timestamp for s in signals)
                time_diff = datetime.now(timezone.utc) - latest_signal_time
                minutes_ago = int(time_diff.total_seconds() / 60)
                st.metric("Last Signal", f"{minutes_ago}m ago")
            else:
                st.metric("Last Signal", "No recent signals")
                
        with col4:
            st.metric("Active Symbols", len(settings.scanner_symbols))
            
        # Recent signals
        st.header("🎯 Recent Signals")
        
        if signals:
            # Signals chart
            signals_chart = create_signals_chart(signals)
            st.plotly_chart(signals_chart, use_container_width=True)
            
            # Signals table
            signals_data = []
            for signal in signals[-20:]:  # Last 20 signals
                signals_data.append({
                    'Time': signal.timestamp.strftime('%Y-%m-%d %H:%M'),
                    'Symbol': signal.symbol,
                    'Timeframe': signal.timeframe,
                    'Direction': signal.direction.value,
                    'Entry': f"${signal.entry_price:.4f}",
                    'Stop Loss': f"${signal.stop_loss:.4f}",
                    'R/R': f"{signal.risk_reward_ratio:.1f}",
                    'Confidence': f"{signal.confidence:.2f}"
                })
                
            df_signals = pd.DataFrame(signals_data)
            
            # Style the DataFrame
            def style_direction(val):
                if val == 'LONG':
                    return 'color: #2E8B57; font-weight: bold'
                elif val == 'SHORT':
                    return 'color: #DC143C; font-weight: bold'
                return ''
                
            styled_df = df_signals.style.apply(
                lambda col: [style_direction(val) for val in col], subset=['Direction']
            )
            
            st.dataframe(styled_df, use_container_width=True)
            
        else:
            st.info(f"No signals found in the last {time_range}")
            
        # Backtesting results
        st.header("🧪 Backtesting Performance")
        
        if backtest_results:
            # Performance chart
            perf_chart = create_performance_chart(backtest_results)
            st.plotly_chart(perf_chart, use_container_width=True)
            
            # Latest backtest details
            latest_backtest = backtest_results[0]
            
            st.subheader("Latest Backtest Results")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                return_pct = latest_backtest.total_return_pct
                color = "positive" if return_pct > 0 else "negative"
                st.markdown(f"<div class='metric-card'><h3>Total Return</h3><h2 class='{color}'>{return_pct:+.2f}%</h2></div>", unsafe_allow_html=True)
                
            with col2:
                st.markdown(f"<div class='metric-card'><h3>Win Rate</h3><h2>{latest_backtest.win_rate:.1f}%</h2></div>", unsafe_allow_html=True)
                
            with col3:
                st.markdown(f"<div class='metric-card'><h3>Sharpe Ratio</h3><h2>{latest_backtest.sharpe_ratio:.2f}</h2></div>", unsafe_allow_html=True)
                
            with col4:
                st.markdown(f"<div class='metric-card'><h3>Max Drawdown</h3><h2 class='negative'>{latest_backtest.max_drawdown_pct:.2f}%</h2></div>", unsafe_allow_html=True)
                
            # Equity curve
            equity_chart = create_equity_curve(latest_backtest)
            st.plotly_chart(equity_chart, use_container_width=True)
            
        else:
            st.info("No backtest results available")
            
        # Paper trading results
        st.header("📝 Paper Trading")
        
        if paper_results:
            # Summary metrics from latest session
            latest_paper = paper_results[0]
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                return_pct = latest_paper.get('return_pct', 0)
                color = "positive" if return_pct > 0 else "negative"
                st.markdown(f"<div class='metric-card'><h3>Latest Return</h3><h2 class='{color}'>{return_pct:+.2f}%</h2></div>", unsafe_allow_html=True)
                
            with col2:
                stats = latest_paper.get('stats', {})
                win_rate = stats.get('win_rate', 0)
                st.markdown(f"<div class='metric-card'><h3>Win Rate</h3><h2>{win_rate:.1f}%</h2></div>", unsafe_allow_html=True)
                
            with col3:
                total_trades = len(latest_paper.get('trades', []))
                st.markdown(f"<div class='metric-card'><h3>Total Trades</h3><h2>{total_trades}</h2></div>", unsafe_allow_html=True)
                
            with col4:
                ending_balance = latest_paper.get('ending_balance', 0)
                st.markdown(f"<div class='metric-card'><h3>Balance</h3><h2>${ending_balance:,.2f}</h2></div>", unsafe_allow_html=True)
                
            # Paper trading history
            st.subheader("Recent Sessions")
            
            paper_data = []
            for session in paper_results[:10]:
                paper_data.append({
                    'Date': session.get('session_date', '').split('T')[0],
                    'Return %': f"{session.get('return_pct', 0):+.2f}%",
                    'Win Rate': f"{session.get('stats', {}).get('win_rate', 0):.1f}%",
                    'Trades': len(session.get('trades', [])),
                    'Final Balance': f"${session.get('ending_balance', 0):,.2f}"
                })
                
            if paper_data:
                st.dataframe(pd.DataFrame(paper_data), use_container_width=True)
                
        else:
            st.info("No paper trading results available")
            
        # Configuration
        st.header("⚙️ Configuration")
        
        with st.expander("Scanner Settings"):
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Symbols:**")
                for symbol in settings.scanner_symbols:
                    st.write(f"• {symbol}")
                    
            with col2:
                st.write("**Timeframes:**")
                for tf in settings.scanner_timeframes:
                    st.write(f"• {tf}")
                    
            st.write(f"**Scan Interval:** {settings.scanner_interval} seconds")
            st.write(f"**Max Positions:** {settings.max_positions}")
            # Only show risk per trade if present
            risk_per_trade = getattr(settings, "max_risk_per_trade_pct", None)
            if risk_per_trade is not None:
                st.write(f"**Risk per Trade:** {risk_per_trade}%")
            else:
                st.write("**Risk per Trade:** (not configured)")
            
        # Footer
        st.markdown("---")
        st.markdown(
            f"<div style='text-align: center; color: #666;'>"
            f"Fintrix AI v{settings.app_version} | "
            f"Last updated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}"
            f"</div>",
            unsafe_allow_html=True
        )
        
    except Exception as e:
        st.error(f"Dashboard error: {e}")
        logger.error(f"Dashboard error: {e}")


if __name__ == "__main__":
    main()
