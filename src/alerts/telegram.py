"""Telegram bot for sending trading signal alerts"""

import asyncio
import logging
from datetime import datetime, timezone
from typing import Optional, Dict, Any
import aiohttp
import json
from src.config.settings import Settings
from src.data.schema import Signal, Direction

logger = logging.getLogger(__name__)


class TelegramBot:
    """Telegram bot for sending trading alerts"""
    
    def __init__(self, settings: Settings):
        self.settings = settings
        self.bot_token = settings.telegram_bot_token
        self.chat_id = settings.telegram_chat_id
        self.base_url = f"https://api.telegram.org/bot{self.bot_token}"
        
        # Rate limiting
        self._last_message_time = 0.0
        self._message_interval = 1.0  # Minimum seconds between messages
        self._rate_limit_semaphore = asyncio.Semaphore(1)
        
        # Session management
        self._session: Optional[aiohttp.ClientSession] = None
        
        # Statistics
        self._stats = {
            'messages_sent': 0,
            'messages_failed': 0,
            'rate_limits_hit': 0,
            'last_message_time': None
        }
        
    async def start(self) -> None:
        """Initialize Telegram bot session"""
        timeout = aiohttp.ClientTimeout(total=30)
        self._session = aiohttp.ClientSession(timeout=timeout)
        
        # Test connection
        success = await self.test_connection()
        if success:
            logger.info("Telegram bot initialized successfully")
        else:
            logger.error("Telegram bot initialization failed")
            
    async def stop(self) -> None:
        """Close Telegram bot session"""
        if self._session:
            await self._session.close()
            
    async def test_connection(self) -> bool:
        """Test Telegram bot connection"""
        try:
            result = await self._make_request('getMe')
            if result and result.get('ok'):
                bot_info = result.get('result', {})
                logger.info(f"Connected to Telegram bot: {bot_info.get('first_name', 'Unknown')}")
                return True
        except Exception as e:
            logger.error(f"Telegram connection test failed: {e}")
            
        return False
        
    async def _make_request(self, method: str, data: Optional[Dict] = None) -> Optional[Dict]:
        """Make request to Telegram API with rate limiting"""
        if not self._session:
            raise RuntimeError("Telegram session not initialized")
            
        url = f"{self.base_url}/{method}"
        
        async with self._rate_limit_semaphore:
            # Rate limiting
            current_time = asyncio.get_event_loop().time()
            time_since_last = current_time - self._last_message_time
            
            if time_since_last < self._message_interval:
                sleep_time = self._message_interval - time_since_last
                await asyncio.sleep(sleep_time)
                self._stats['rate_limits_hit'] += 1
                
            try:
                async with self._session.post(url, json=data or {}) as response:
                    self._last_message_time = asyncio.get_event_loop().time()
                    
                    if response.status == 429:
                        # Rate limit exceeded
                        retry_after = int(response.headers.get('Retry-After', 60))
                        logger.warning(f"Telegram rate limit exceeded, waiting {retry_after}s")
                        await asyncio.sleep(retry_after)
                        return await self._make_request(method, data)  # Retry
                        
                    response.raise_for_status()
                    result = await response.json()
                    
                    if not result.get('ok'):
                        error_code = result.get('error_code')
                        description = result.get('description')
                        logger.error(f"Telegram API error {error_code}: {description}")
                        
                    return result
                    
            except Exception as e:
                logger.error(f"Telegram request failed: {e}")
                return None
                
    async def send_message(
        self,
        text: str,
        parse_mode: str = 'HTML',
        disable_web_page_preview: bool = True
    ) -> bool:
        """Send a text message"""
        data = {
            'chat_id': self.chat_id,
            'text': text,
            'parse_mode': parse_mode,
            'disable_web_page_preview': disable_web_page_preview
        }
        
        try:
            result = await self._make_request('sendMessage', data)
            
            if result and result.get('ok'):
                self._stats['messages_sent'] += 1
                self._stats['last_message_time'] = datetime.now(timezone.utc).isoformat()
                return True
            else:
                self._stats['messages_failed'] += 1
                return False
                
        except Exception as e:
            logger.error(f"Failed to send Telegram message: {e}")
            self._stats['messages_failed'] += 1
            return False
            
    async def send_signal_alert(self, signal: Signal) -> bool:
        """Send formatted signal alert"""
        try:
            message = self._format_signal_message(signal)
            success = await self.send_message(message)
            
            if success:
                logger.info(f"Sent signal alert: {signal.symbol} {signal.direction.value}")
            else:
                logger.error(f"Failed to send signal alert: {signal.symbol}")
                
            return success
            
        except Exception as e:
            logger.error(f"Error sending signal alert: {e}")
            return False
            
    def _format_signal_message(self, signal: Signal) -> str:
        """Format signal as HTML message"""
        # Direction emoji
        direction_emoji = "🟢" if signal.direction == Direction.LONG else "🔴"
        
        # Format prices with appropriate precision
        precision = self._get_price_precision(signal.symbol)
        
        entry_str = f"{signal.entry_price:.{precision}f}"
        sl_str = f"{signal.stop_loss:.{precision}f}"
        
        # Format timestamp
        timestamp_str = signal.bar_open_time.strftime('%Y-%m-%d %H:%M UTC')
        
        # Build message
        message_lines = [
            f"<b>[{signal.symbol} | {signal.timeframe} | {timestamp_str}]</b>",
            f"{direction_emoji} <b>{signal.direction.value} SIGNAL</b>",
            "",
            f"📈 <b>Entry:</b> {entry_str}",
            f"🛑 <b>SL:</b> {sl_str}",
        ]
        
        # Add take profit levels
        for i, tp in enumerate(signal.take_profits, 1):
            tp_price_str = f"{tp.price:.{precision}f}"
            qty_pct = int(tp.quantity_pct * 100)
            message_lines.append(f"🎯 <b>TP{i}:</b> {tp_price_str} ({qty_pct}%)")
            
        # Add additional info
        message_lines.extend([
            "",
            f"⚖️ <b>RR:</b> {signal.risk_reward_ratio:.1f}",
            f"🎲 <b>Confidence:</b> {signal.confidence:.2f}",
        ])
        
        # Add strategy parameters if available
        if signal.strategy_params:
            params_str = self._format_strategy_params(signal.strategy_params)
            if params_str:
                message_lines.extend(["", f"<i>{params_str}</i>"])
                
        return "\n".join(message_lines)
        
    def _get_price_precision(self, symbol: str) -> int:
        """Get appropriate price precision for symbol"""
        if symbol == 'XAUUSD':
            return 2  # Gold: 2 decimal places
        elif 'USDT' in symbol:
            if symbol in ['BTCUSDT', 'ETHUSDT']:
                return 2  # Major crypto: 2 decimal places
            else:
                return 4  # Alt crypto: 4 decimal places
        else:
            return 5  # Default precision
            
    def _format_strategy_params(self, params: Dict[str, Any]) -> str:
        """Format strategy parameters for display"""
        try:
            key_params = [
                f"EMA {params.get('ema_fast', '?')}/{params.get('ema_slow', '?')}",
                f"RSI {params.get('rsi_period', '?')}",
                f"ATR {params.get('atr_stop_mult', '?')}x"
            ]
            return " | ".join(key_params)
        except Exception:
            return ""
            
    async def send_status_update(self, status: Dict[str, Any]) -> bool:
        """Send system status update"""
        try:
            message = self._format_status_message(status)
            return await self.send_message(message)
        except Exception as e:
            logger.error(f"Failed to send status update: {e}")
            return False
            
    def _format_status_message(self, status: Dict[str, Any]) -> str:
        """Format status update message"""
        lines = [
            "🤖 <b>Fintrix AI Status Update</b>",
            "",
            f"🔍 <b>Scanner:</b> {'Running' if status.get('running') else 'Stopped'}",
            f"📊 <b>Scans:</b> {status.get('scan_count', 0)}",
            f"🎯 <b>Symbols:</b> {len(status.get('symbols', []))}",
            f"⏰ <b>Timeframes:</b> {len(status.get('timeframes', []))}",
        ]
        
        # Add connection status
        connections = status.get('connections', {})
        if connections:
            lines.append("")
            lines.append("<b>Connections:</b>")
            for service, connected in connections.items():
                emoji = "✅" if connected else "❌"
                lines.append(f"{emoji} {service.title()}")
                
        # Add recent statistics
        dedup_stats = status.get('dedup_stats', {})
        if dedup_stats:
            duplicate_rate = dedup_stats.get('duplicate_rate', 0)
            lines.extend([
                "",
                f"📈 <b>Signals:</b> {dedup_stats.get('total_signals', 0)}",
                f"🔄 <b>Duplicates:</b> {duplicate_rate:.1f}%"
            ])
            
        return "\n".join(lines)
        
    async def send_error_alert(self, error: str, context: str = "") -> bool:
        """Send error alert"""
        try:
            lines = [
                "⚠️ <b>Fintrix AI Error Alert</b>",
                "",
                f"<b>Error:</b> {error}"
            ]
            
            if context:
                lines.append(f"<b>Context:</b> {context}")
                
            lines.append(f"<b>Time:</b> {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
            
            message = "\n".join(lines)
            return await self.send_message(message)
            
        except Exception as e:
            logger.error(f"Failed to send error alert: {e}")
            return False
            
    async def send_daily_report(self, report: Dict[str, Any]) -> bool:
        """Send daily trading report"""
        try:
            message = self._format_daily_report(report)
            return await self.send_message(message)
        except Exception as e:
            logger.error(f"Failed to send daily report: {e}")
            return False
            
    def _format_daily_report(self, report: Dict[str, Any]) -> str:
        """Format daily report message"""
        lines = [
            "📊 <b>Daily Trading Report</b>",
            "",
            f"📅 <b>Date:</b> {report.get('date', 'Unknown')}",
            "",
            f"🎯 <b>Signals Generated:</b> {report.get('total_signals', 0)}",
            f"📈 <b>Long Signals:</b> {report.get('long_signals', 0)}",
            f"📉 <b>Short Signals:</b> {report.get('short_signals', 0)}",
            "",
            f"💰 <b>Trades Executed:</b> {report.get('trades_executed', 0)}",
            f"✅ <b>Winning Trades:</b> {report.get('winning_trades', 0)}",
            f"❌ <b>Losing Trades:</b> {report.get('losing_trades', 0)}",
        ]
        
        # Add PnL if available
        if 'total_pnl' in report:
            pnl = report['total_pnl']
            pnl_emoji = "📈" if pnl >= 0 else "📉"
            lines.extend([
                "",
                f"{pnl_emoji} <b>Total PnL:</b> ${pnl:.2f}",
                f"📊 <b>Win Rate:</b> {report.get('win_rate', 0):.1f}%"
            ])
            
        return "\n".join(lines)
        
    async def send_backtest_result(self, result) -> bool:
        """Send backtest result summary"""
        try:
            lines = [
                "🧪 <b>Backtest Results</b>",
                "",
                f"📅 <b>Period:</b> {result.start_date.strftime('%Y-%m-%d')} to {result.end_date.strftime('%Y-%m-%d')}",
                f"💰 <b>Initial Capital:</b> ${result.initial_capital:,.2f}",
                f"💵 <b>Final Capital:</b> ${result.final_capital:,.2f}",
                f"📈 <b>Total Return:</b> {result.total_return_pct:.2f}%",
                f"📊 <b>CAGR:</b> {result.cagr:.2f}%",
                "",
                f"🎯 <b>Total Trades:</b> {result.total_trades}",
                f"✅ <b>Win Rate:</b> {result.win_rate:.1f}%",
                f"⚖️ <b>Profit Factor:</b> {result.profit_factor:.2f}",
                f"📉 <b>Max Drawdown:</b> {result.max_drawdown_pct:.2f}%",
                f"📊 <b>Sharpe Ratio:</b> {result.sharpe_ratio:.2f}",
            ]
            
            message = "\n".join(lines)
            return await self.send_message(message)
            
        except Exception as e:
            logger.error(f"Failed to send backtest result: {e}")
            return False
            
    def get_stats(self) -> Dict[str, Any]:
        """Get Telegram bot statistics"""
        return self._stats.copy()
        
    async def send_startup_message(self) -> bool:
        """Send system startup notification"""
        try:
            lines = [
                "🚀 <b>Fintrix AI Started</b>",
                "",
                f"⏰ <b>Time:</b> {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
                "🤖 <b>Status:</b> Ready for trading signals",
                "",
                "Good luck trading! 📈"
            ]
            
            message = "\n".join(lines)
            return await self.send_message(message)
            
        except Exception as e:
            logger.error(f"Failed to send startup message: {e}")
            return False
            
    async def send_shutdown_message(self) -> bool:
        """Send system shutdown notification"""
        try:
            lines = [
                "🛑 <b>Fintrix AI Stopped</b>",
                "",
                f"⏰ <b>Time:</b> {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
                "🤖 <b>Status:</b> Scanner stopped",
                "",
                "Thanks for using Fintrix AI! 👋"
            ]
            
            message = "\n".join(lines)
            return await self.send_message(message)
            
        except Exception as e:
            logger.error(f"Failed to send shutdown message: {e}")
            return False

