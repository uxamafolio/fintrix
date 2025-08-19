#!/usr/bin/env python3
"""Paper trading script using Binance Testnet"""

import asyncio
import logging
import argparse
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, List, Optional

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.settings import get_settings
from src.adapters.ccxt_client import CCXTClient
from src.data.store import DataStore
from src.strategy.composite import CompositeStrategy
from src.strategy.params import get_default_params
from src.scanner.risk import RiskManager
from src.data.schema import Signal, Direction, Trade, OrderStatus

logger = logging.getLogger(__name__)


class PaperTrader:
    """Paper trading system using Binance Testnet"""
    
    def __init__(self, settings):
        self.settings = settings
        self.ccxt_client = None
        self.risk_manager = RiskManager(settings)
        self.data_store = DataStore(settings.data_dir)
        
        # Trading state
        self.account_balance = 10000.0  # Starting balance
        self.open_orders: Dict[str, Dict] = {}
        self.positions: List[Dict] = []
        self.trade_history: List[Dict] = []
        
        # Statistics
        self.stats = {
            'signals_received': 0,
            'orders_placed': 0,
            'orders_filled': 0,
            'orders_cancelled': 0,
            'total_pnl': 0.0,
            'win_rate': 0.0
        }
        
    async def start(self):
        """Initialize paper trading system"""
        try:
            # Initialize CCXT client for testnet
            self.ccxt_client = CCXTClient(self.settings)
            await self.ccxt_client.connect()
            
            logger.info("Paper trader initialized successfully")
            logger.info(f"Starting balance: ${self.account_balance:,.2f}")
            
            # Test connection
            ticker = await self.ccxt_client.get_ticker('BTCUSDT')
            logger.info(f"Test ticker: BTC/USDT @ ${ticker['last']}")
            
        except Exception as e:
            logger.error(f"Failed to initialize paper trader: {e}")
            raise
            
    async def stop(self):
        """Cleanup paper trading system"""
        if self.ccxt_client:
            await self.ccxt_client.close()
            
        # Save final statistics
        await self.save_session_summary()
        logger.info("Paper trader stopped")
        
    async def run_trading_session(
        self,
        symbol: str,
        timeframe: str,
        duration_hours: int = 24,
        risk_pct: float = 1.0
    ):
        """Run a paper trading session"""
        logger.info(f"Starting paper trading session for {symbol} {timeframe}")
        logger.info(f"Duration: {duration_hours} hours, Risk: {risk_pct}%")
        
        # Get strategy parameters
        strategy_params = get_default_params('conservative', symbol, timeframe)
        strategy = CompositeStrategy(strategy_params)
        
        # Update risk settings
        self.risk_manager.max_risk_per_trade_pct = risk_pct
        
        session_start = datetime.now(timezone.utc)
        session_end = session_start + timedelta(hours=duration_hours)
        
        try:
            while datetime.now(timezone.utc) < session_end:
                # Update existing positions
                await self.update_positions()
                
                # Check for new signals
                await self.check_for_signals(symbol, timeframe, strategy)
                
                # Process pending orders
                await self.process_orders()
                
                # Wait before next iteration
                await asyncio.sleep(60)  # Check every minute
                
        except KeyboardInterrupt:
            logger.info("Trading session interrupted by user")
        except Exception as e:
            logger.error(f"Trading session error: {e}")
            
        finally:
            # Close all positions at end of session
            await self.close_all_positions()
            
    async def check_for_signals(self, symbol: str, timeframe: str, strategy: CompositeStrategy):
        """Check for new trading signals"""
        try:
            # Fetch recent data
            candles = await self.ccxt_client.fetch_ohlcv(symbol, timeframe, 200)
            
            if not candles or len(candles) < strategy.params.min_data_points:
                logger.debug(f"Insufficient data for {symbol} {timeframe}")
                return
                
            # Generate signal
            signal = strategy.generate_signal(candles)
            
            if not signal:
                return
                
            # Validate signal
            if not strategy.validate_signal_quality(signal, candles):
                logger.debug("Signal failed quality check")
                return
                
            # Check risk management
            if not self.risk_manager.check_signal_risk(signal):
                logger.debug("Signal failed risk check")
                return
                
            # Execute signal
            await self.execute_signal(signal)
            
        except Exception as e:
            logger.error(f"Error checking for signals: {e}")
            
    async def execute_signal(self, signal: Signal):
        """Execute a trading signal"""
        try:
            self.stats['signals_received'] += 1
            
            # Calculate position size
            position_sizing = self.risk_manager.get_position_sizes(
                signal, self.account_balance, 'fixed_pct'
            )
            
            position_size = position_sizing['position_size']
            
            if position_size <= 0:
                logger.warning("Position size too small, skipping signal")
                return
                
            logger.info(f"Executing signal: {signal.symbol} {signal.direction.value} @ {signal.entry_price}")
            logger.info(f"Position size: {position_size:.6f}, Notional: ${position_sizing['notional_value']:.2f}")
            
            # Place entry order
            order_result = await self.place_order(
                symbol=signal.symbol,
                side='buy' if signal.direction == Direction.LONG else 'sell',
                amount=position_size,
                price=signal.entry_price,
                order_type='limit'
            )
            
            if order_result:
                # Store signal and order info
                self.open_orders[order_result['id']] = {
                    'signal': signal,
                    'order': order_result,
                    'position_sizing': position_sizing,
                    'created_at': datetime.now(timezone.utc)
                }
                
                logger.info(f"Order placed: {order_result['id']}")
                
        except Exception as e:
            logger.error(f"Failed to execute signal: {e}")
            
    async def place_order(
        self,
        symbol: str,
        side: str,
        amount: float,
        price: float,
        order_type: str = 'limit'
    ) -> Optional[Dict]:
        """Place an order on testnet"""
        try:
            order = await self.ccxt_client.create_order(
                symbol=symbol,
                order_type=order_type,
                side=side,
                amount=amount,
                price=price
            )
            
            self.stats['orders_placed'] += 1
            logger.info(f"Order placed: {side} {amount} {symbol} @ {price}")
            
            return order
            
        except Exception as e:
            logger.error(f"Failed to place order: {e}")
            return None
            
    async def process_orders(self):
        """Process pending orders and update positions"""
        for order_id in list(self.open_orders.keys()):
            try:
                order_info = self.open_orders[order_id]
                order = order_info['order']
                signal = order_info['signal']
                
                # Check order status
                updated_order = await self.ccxt_client.fetch_order(order_id, signal.symbol)
                
                if updated_order['status'] == 'closed':
                    # Order filled - create position
                    await self.create_position_from_filled_order(order_info, updated_order)
                    del self.open_orders[order_id]
                    
                elif updated_order['status'] == 'canceled':
                    # Order cancelled
                    logger.info(f"Order cancelled: {order_id}")
                    del self.open_orders[order_id]
                    
                # Check for order timeout (e.g., 1 hour)
                elif (datetime.now(timezone.utc) - order_info['created_at']).total_seconds() > 3600:
                    # Cancel old orders
                    await self.cancel_order(order_id, signal.symbol)
                    
            except Exception as e:
                logger.error(f"Error processing order {order_id}: {e}")
                
    async def create_position_from_filled_order(self, order_info: Dict, filled_order: Dict):
        """Create position from filled order"""
        signal = order_info['signal']
        position_sizing = order_info['position_sizing']
        
        # Create position
        position = {
            'signal': signal,
            'symbol': signal.symbol,
            'direction': signal.direction,
            'entry_price': filled_order['average'] or signal.entry_price,
            'quantity': filled_order['filled'],
            'entry_time': datetime.now(timezone.utc),
            'stop_loss': signal.stop_loss,
            'take_profits': signal.take_profits,
            'unrealized_pnl': 0.0
        }
        
        self.positions.append(position)
        self.stats['orders_filled'] += 1
        
        # Add to risk manager
        self.risk_manager.add_position(signal, filled_order['filled'], self.account_balance)
        
        logger.info(f"Position created: {signal.symbol} {signal.direction.value}")
        
        # Place stop loss and take profit orders
        await self.place_exit_orders(position)
        
    async def place_exit_orders(self, position: Dict):
        """Place stop loss and take profit orders"""
        try:
            signal = position['signal']
            quantity = position['quantity']
            
            # Place stop loss order
            stop_side = 'sell' if signal.direction == Direction.LONG else 'buy'
            
            stop_order = await self.place_order(
                symbol=signal.symbol,
                side=stop_side,
                amount=quantity,
                price=signal.stop_loss,
                order_type='stop_limit'
            )
            
            if stop_order:
                position['stop_order_id'] = stop_order['id']
                
            # Place take profit orders
            position['tp_order_ids'] = []
            
            for i, tp in enumerate(signal.take_profits):
                tp_quantity = quantity * tp.quantity_pct
                
                tp_order = await self.place_order(
                    symbol=signal.symbol,
                    side=stop_side,  # Same side as stop loss
                    amount=tp_quantity,
                    price=tp.price,
                    order_type='limit'
                )
                
                if tp_order:
                    position['tp_order_ids'].append(tp_order['id'])
                    
        except Exception as e:
            logger.error(f"Failed to place exit orders: {e}")
            
    async def update_positions(self):
        """Update open positions and check for exits"""
        for position in self.positions[:]:  # Copy list to avoid modification issues
            try:
                # Get current price
                ticker = await self.ccxt_client.get_ticker(position['symbol'])
                current_price = ticker['last']
                
                # Update unrealized PnL
                if position['direction'] == Direction.LONG:
                    pnl = (current_price - position['entry_price']) * position['quantity']
                else:
                    pnl = (position['entry_price'] - current_price) * position['quantity']
                    
                position['unrealized_pnl'] = pnl
                
                # Update risk manager
                self.risk_manager.update_position_pnl(
                    position['signal'].signal_key, current_price
                )
                
                # Check if any exit orders were filled
                await self.check_exit_orders(position)
                
            except Exception as e:
                logger.error(f"Error updating position {position['symbol']}: {e}")
                
    async def check_exit_orders(self, position: Dict):
        """Check if any exit orders were filled"""
        try:
            # Check stop loss order
            if 'stop_order_id' in position:
                stop_order = await self.ccxt_client.fetch_order(
                    position['stop_order_id'], position['symbol']
                )
                
                if stop_order['status'] == 'closed':
                    await self.close_position(position, 'stop_loss', stop_order['average'])
                    return
                    
            # Check take profit orders
            if 'tp_order_ids' in position:
                for tp_order_id in position['tp_order_ids']:
                    tp_order = await self.ccxt_client.fetch_order(tp_order_id, position['symbol'])
                    
                    if tp_order['status'] == 'closed':
                        await self.partial_close_position(position, tp_order)
                        
        except Exception as e:
            logger.error(f"Error checking exit orders: {e}")
            
    async def close_position(self, position: Dict, reason: str, exit_price: float):
        """Close a position completely"""
        try:
            # Calculate final PnL
            if position['direction'] == Direction.LONG:
                pnl = (exit_price - position['entry_price']) * position['quantity']
            else:
                pnl = (position['entry_price'] - exit_price) * position['quantity']
                
            # Update account balance
            self.account_balance += pnl
            self.stats['total_pnl'] += pnl
            
            # Create trade record
            trade_record = {
                'symbol': position['symbol'],
                'direction': position['direction'].value,
                'entry_time': position['entry_time'],
                'exit_time': datetime.now(timezone.utc),
                'entry_price': position['entry_price'],
                'exit_price': exit_price,
                'quantity': position['quantity'],
                'pnl': pnl,
                'exit_reason': reason
            }
            
            self.trade_history.append(trade_record)
            
            # Remove from risk manager
            self.risk_manager.remove_position(position['signal'].signal_key, pnl)
            
            # Remove position
            self.positions.remove(position)
            
            logger.info(f"Position closed: {position['symbol']} {reason}, PnL: ${pnl:.2f}")
            
            # Cancel any remaining orders
            await self.cancel_position_orders(position)
            
        except Exception as e:
            logger.error(f"Error closing position: {e}")
            
    async def partial_close_position(self, position: Dict, tp_order: Dict):
        """Partially close position from take profit"""
        try:
            filled_quantity = tp_order['filled']
            exit_price = tp_order['average']
            
            # Calculate PnL for partial close
            if position['direction'] == Direction.LONG:
                partial_pnl = (exit_price - position['entry_price']) * filled_quantity
            else:
                partial_pnl = (position['entry_price'] - exit_price) * filled_quantity
                
            # Update position quantity
            position['quantity'] -= filled_quantity
            
            # Update account balance
            self.account_balance += partial_pnl
            self.stats['total_pnl'] += partial_pnl
            
            logger.info(f"Partial close: {position['symbol']}, PnL: ${partial_pnl:.2f}")
            
            # If position fully closed, remove it
            if position['quantity'] <= 0:
                await self.close_position(position, 'take_profit', exit_price)
                
        except Exception as e:
            logger.error(f"Error with partial close: {e}")
            
    async def cancel_order(self, order_id: str, symbol: str):
        """Cancel an order"""
        try:
            await self.ccxt_client.cancel_order(order_id, symbol)
            self.stats['orders_cancelled'] += 1
            logger.info(f"Order cancelled: {order_id}")
        except Exception as e:
            logger.error(f"Failed to cancel order {order_id}: {e}")
            
    async def cancel_position_orders(self, position: Dict):
        """Cancel all orders for a position"""
        try:
            # Cancel stop loss order
            if 'stop_order_id' in position:
                await self.cancel_order(position['stop_order_id'], position['symbol'])
                
            # Cancel take profit orders
            if 'tp_order_ids' in position:
                for tp_order_id in position['tp_order_ids']:
                    await self.cancel_order(tp_order_id, position['symbol'])
                    
        except Exception as e:
            logger.error(f"Error cancelling position orders: {e}")
            
    async def close_all_positions(self):
        """Close all open positions at market price"""
        logger.info("Closing all positions...")
        
        for position in self.positions[:]:
            try:
                # Get current market price
                ticker = await self.ccxt_client.get_ticker(position['symbol'])
                market_price = ticker['last']
                
                await self.close_position(position, 'session_end', market_price)
                
            except Exception as e:
                logger.error(f"Failed to close position {position['symbol']}: {e}")
                
    async def save_session_summary(self):
        """Save trading session summary"""
        try:
            # Calculate statistics
            if self.trade_history:
                winning_trades = sum(1 for trade in self.trade_history if trade['pnl'] > 0)
                self.stats['win_rate'] = (winning_trades / len(self.trade_history)) * 100
                
            summary = {
                'session_date': datetime.now(timezone.utc).isoformat(),
                'starting_balance': 10000.0,
                'ending_balance': self.account_balance,
                'total_return': self.account_balance - 10000.0,
                'return_pct': ((self.account_balance - 10000.0) / 10000.0) * 100,
                'stats': self.stats,
                'trades': self.trade_history
            }
            
            # Save to file
            filename = f"paper_trading_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json"
            filepath = Path(self.settings.data_dir) / "results" / filename
            
            import json
            with open(filepath, 'w') as f:
                json.dump(summary, f, indent=2, default=str)
                
            logger.info(f"Session summary saved: {filepath}")
            
        except Exception as e:
            logger.error(f"Failed to save session summary: {e}")
            
    def print_session_summary(self):
        """Print session summary"""
        print("\n" + "="*60)
        print("              PAPER TRADING SESSION SUMMARY")
        print("="*60)
        
        print(f"Starting Balance:     ${10000.0:,.2f}")
        print(f"Ending Balance:       ${self.account_balance:,.2f}")
        
        total_return = self.account_balance - 10000.0
        return_pct = (total_return / 10000.0) * 100
        
        print(f"Total Return:         ${total_return:,.2f} ({return_pct:+.2f}%)")
        
        print(f"\nTrading Statistics:")
        print(f"Signals Received:     {self.stats['signals_received']}")
        print(f"Orders Placed:        {self.stats['orders_placed']}")
        print(f"Orders Filled:        {self.stats['orders_filled']}")
        print(f"Orders Cancelled:     {self.stats['orders_cancelled']}")
        print(f"Total Trades:         {len(self.trade_history)}")
        print(f"Win Rate:             {self.stats['win_rate']:.1f}%")
        
        print(f"\nOpen Positions:       {len(self.positions)}")
        print(f"Pending Orders:       {len(self.open_orders)}")
        
        # Show recent trades
        if self.trade_history:
            print(f"\nRecent Trades:")
            for trade in self.trade_history[-5:]:  # Last 5 trades
                pnl_sign = "+" if trade['pnl'] >= 0 else ""
                print(f"  {trade['symbol']} {trade['direction']:5} ${pnl_sign}{trade['pnl']:7.2f} ({trade['exit_reason']})")
                
        print("="*60)


async def main_async(args):
    """Main async function"""
    settings = get_settings()
    
    # Force testnet mode for paper trading
    settings.sandbox_mode = True
    
    paper_trader = PaperTrader(settings)
    
    try:
        await paper_trader.start()
        
        if args.status:
            # Show current status
            paper_trader.print_session_summary()
        else:
            # Run trading session
            await paper_trader.run_trading_session(
                symbol=args.symbol,
                timeframe=args.timeframe,
                duration_hours=args.hours,
                risk_pct=args.risk_pct
            )
            
        # Print final summary
        paper_trader.print_session_summary()
        
    finally:
        await paper_trader.stop()


def main():
    parser = argparse.ArgumentParser(description="Paper trading with Binance Testnet")
    
    parser.add_argument("--symbol", type=str, default="BTCUSDT",
                       help="Symbol to trade")
    parser.add_argument("--tf", "--timeframe", dest="timeframe", type=str, default="15m",
                       help="Timeframe for signals")
    parser.add_argument("--hours", type=int, default=24,
                       help="Trading session duration in hours")
    parser.add_argument("--risk-pct", type=float, default=1.0,
                       help="Risk percentage per trade")
    parser.add_argument("--status", action="store_true",
                       help="Show current status only")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Verbose logging")
    
    args = parser.parse_args()
    
    # Setup logging
    if args.verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.INFO)
        
    logger.info("Starting paper trading session...")
    
    try:
        asyncio.run(main_async(args))
    except KeyboardInterrupt:
        logger.info("Paper trading interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Paper trading failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
