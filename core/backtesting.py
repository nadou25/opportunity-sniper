"""
🧪 BACKTESTING ENGINE v1.0 - Test Stratégies sur Données Historiques
Backtesting complet avec métriques de performance

📊 MÉTRIQUES CALCULÉES:
- Win Rate (%)
- Profit Factor
- Sharpe Ratio
- Max Drawdown
- Calmar Ratio
- Total Return
- Average Trade Return
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import json
import os


class TradeDirection(Enum):
    LONG = "LONG"
    SHORT = "SHORT"


@dataclass
class Trade:
    """Représente un trade individuel"""
    entry_date: datetime
    exit_date: Optional[datetime]
    symbol: str
    direction: TradeDirection
    entry_price: float
    exit_price: Optional[float]
    quantity: float
    stop_loss: float
    take_profit: float
    signal_confidence: float
    status: str  # 'OPEN', 'CLOSED', 'STOPPED'
    pnl: float = 0.0
    pnl_percent: float = 0.0
    
    def close(self, exit_price: float, exit_date: datetime, status: str = 'CLOSED'):
        """Ferme le trade et calcule le P&L"""
        self.exit_price = exit_price
        self.exit_date = exit_date
        self.status = status
        
        if self.direction == TradeDirection.LONG:
            self.pnl = (exit_price - self.entry_price) * self.quantity
            self.pnl_percent = ((exit_price / self.entry_price) - 1) * 100
        else:  # SHORT
            self.pnl = (self.entry_price - exit_price) * self.quantity
            self.pnl_percent = ((self.entry_price / exit_price) - 1) * 100


@dataclass
class BacktestResult:
    """Résultats complets du backtest"""
    # Général
    start_date: datetime
    end_date: datetime
    initial_capital: float
    final_capital: float
    
    # Trades
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    
    # Rendements
    total_return: float
    total_return_percent: float
    avg_trade_return: float
    avg_win: float
    avg_loss: float
    
    # Ratios
    profit_factor: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    
    # Risque
    max_drawdown: float
    max_drawdown_percent: float
    max_consecutive_losses: int
    
    # Détails
    trades: List[Trade]
    equity_curve: List[float]
    drawdown_curve: List[float]
    
    def to_dict(self) -> Dict:
        return {
            'period': f"{self.start_date.strftime('%Y-%m-%d')} to {self.end_date.strftime('%Y-%m-%d')}",
            'initial_capital': self.initial_capital,
            'final_capital': round(self.final_capital, 2),
            'total_return_percent': round(self.total_return_percent, 2),
            'total_trades': self.total_trades,
            'win_rate': round(self.win_rate * 100, 1),
            'profit_factor': round(self.profit_factor, 2),
            'sharpe_ratio': round(self.sharpe_ratio, 2),
            'max_drawdown_percent': round(self.max_drawdown_percent, 2),
            'avg_trade_return': round(self.avg_trade_return, 2)
        }


@dataclass
class OHLCV:
    """Données OHLCV pour une période"""
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


class BacktestEngine:
    """
    🧪 Moteur de Backtesting
    
    Test les stratégies ML sur des données historiques
    """
    
    def __init__(self, initial_capital: float = 10000, 
                 risk_per_trade: float = 0.02,
                 commission: float = 0.001):
        """
        Args:
            initial_capital: Capital initial ($)
            risk_per_trade: % du capital risqué par trade (2% par défaut)
            commission: Commission par trade (0.1% par défaut)
        """
        self.initial_capital = initial_capital
        self.risk_per_trade = risk_per_trade
        self.commission = commission
        
        self.capital = initial_capital
        self.equity_curve = [initial_capital]
        self.trades: List[Trade] = []
        self.open_trades: List[Trade] = []
        
    def reset(self):
        """Réinitialise le backtest"""
        self.capital = self.initial_capital
        self.equity_curve = [self.initial_capital]
        self.trades = []
        self.open_trades = []
    
    def generate_synthetic_data(self, symbol: str, days: int = 365, 
                                initial_price: float = 100,
                                volatility: float = 0.02,
                                trend: float = 0.0001) -> List[OHLCV]:
        """
        Génère des données OHLCV synthétiques pour le backtesting
        
        Args:
            symbol: Symbole de l'actif
            days: Nombre de jours
            initial_price: Prix initial
            volatility: Volatilité journalière
            trend: Tendance moyenne journalière
        
        Returns: Liste de OHLCV
        """
        np.random.seed(hash(symbol) % 2**32)
        
        data = []
        price = initial_price
        base_volume = 1000000
        
        start_date = datetime.now() - timedelta(days=days)
        
        for day in range(days):
            # Génération du prix avec tendance + bruit
            daily_return = trend + np.random.normal(0, volatility)
            price = price * (1 + daily_return)
            
            # OHLCV
            daily_range = price * np.random.uniform(0.01, 0.03)
            open_price = price + np.random.uniform(-daily_range/2, daily_range/2)
            high = max(open_price, price) + np.random.uniform(0, daily_range/2)
            low = min(open_price, price) - np.random.uniform(0, daily_range/2)
            close = price
            volume = base_volume * np.random.uniform(0.5, 2.0)
            
            ohlcv = OHLCV(
                timestamp=start_date + timedelta(days=day),
                open=float(open_price),
                high=float(high),
                low=float(low),
                close=float(close),
                volume=float(volume)
            )
            data.append(ohlcv)
        
        return data
    
    def run_backtest(self, data: List[OHLCV], signal_generator: Callable,
                     min_confidence: float = 0.5,
                     progress_callback: Callable = None) -> BacktestResult:
        """
        Exécute le backtest sur des données historiques
        
        Args:
            data: Liste de OHLCV
            signal_generator: Fonction qui prend des données et retourne un signal
            min_confidence: Confiance minimum pour prendre un trade
            progress_callback: Callback pour la progression
        
        Returns: BacktestResult
        """
        self.reset()
        
        if len(data) < 52:  # Besoin d'au moins 52 jours pour Ichimoku
            raise ValueError("Besoin d'au moins 52 jours de données")
        
        start_date = data[0].timestamp
        end_date = data[-1].timestamp
        
        # Parcourir les données
        for i in range(52, len(data)):
            current = data[i]
            history = data[max(0, i-60):i]
            
            # Mettre à jour les trades ouverts
            self._update_open_trades(current)
            
            # Générer signal
            market_data = {
                'ticker': 'BACKTEST',
                'price': current.close,
                'high': current.high,
                'low': current.low,
                'open': current.open,
                'volume_24h': current.volume,
                'change_24h': ((current.close / data[i-1].close) - 1) * 100 if i > 0 else 0,
                'change_7d': ((current.close / data[i-7].close) - 1) * 100 if i >= 7 else 0,
                'volatility': self._calculate_volatility(history),
                'momentum': self._calculate_momentum(history),
                'rsi': self._calculate_rsi(history)
            }
            
            history_dict = {
                'high': [d.high for d in history],
                'low': [d.low for d in history],
                'close': [d.close for d in history],
                'volume': [d.volume for d in history]
            }
            
            try:
                signal = signal_generator(market_data, history_dict)
            except Exception as e:
                print(f"Erreur signal: {e}")
                continue
            
            # Vérifier si on doit ouvrir un trade
            if signal and signal.get('confidence', 0) >= min_confidence:
                if len(self.open_trades) == 0:  # Un seul trade à la fois
                    self._open_trade(signal, current)
            
            # Mettre à jour la courbe d'équité
            self._update_equity(current)
            
            # Progress callback
            if progress_callback and i % 50 == 0:
                progress = int((i / len(data)) * 100)
                progress_callback(progress, f"Jour {i}/{len(data)}")
        
        # Fermer tous les trades ouverts
        if self.open_trades and len(data) > 0:
            for trade in self.open_trades:
                trade.close(data[-1].close, data[-1].timestamp, 'CLOSED_END')
                self.trades.append(trade)
            self.open_trades = []
        
        return self._calculate_results(start_date, end_date)
    
    def _calculate_volatility(self, history: List[OHLCV]) -> float:
        """Calcule la volatilité sur l'historique"""
        if len(history) < 2:
            return 5.0
        
        returns = []
        for i in range(1, len(history)):
            ret = (history[i].close / history[i-1].close) - 1
            returns.append(ret)
        
        return float(np.std(returns) * np.sqrt(252) * 100)  # Annualisé en %
    
    def _calculate_momentum(self, history: List[OHLCV]) -> float:
        """Calcule le momentum"""
        if len(history) < 10:
            return 0.0
        
        return ((history[-1].close / history[-10].close) - 1) * 100
    
    def _calculate_rsi(self, history: List[OHLCV], period: int = 14) -> float:
        """Calcule le RSI"""
        if len(history) < period + 1:
            return 50.0
        
        gains = []
        losses = []
        
        for i in range(-period, 0):
            change = history[i].close - history[i-1].close
            if change > 0:
                gains.append(change)
                losses.append(0)
            else:
                gains.append(0)
                losses.append(abs(change))
        
        avg_gain = np.mean(gains)
        avg_loss = np.mean(losses)
        
        if avg_loss == 0:
            return 100.0
        
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        
        return float(rsi)
    
    def _open_trade(self, signal: Dict, current: OHLCV):
        """Ouvre un nouveau trade"""
        price = current.close
        
        # Calculer la taille de position basée sur le risque
        if signal.get('signal_type') in ['STRONG_BUY', 'BUY']:
            direction = TradeDirection.LONG
            stop_loss = price * 0.95  # 5% stop loss par défaut
            take_profit = price * 1.10  # 10% take profit
        elif signal.get('signal_type') in ['STRONG_SELL', 'SELL']:
            direction = TradeDirection.SHORT
            stop_loss = price * 1.05
            take_profit = price * 0.90
        else:
            return  # HOLD = pas de trade
        
        # Utiliser le stop loss du signal s'il existe
        if 'stop_loss' in signal:
            stop_loss = signal['stop_loss']
        if 'target' in signal:
            take_profit = signal['target']
        
        # Calculer la taille de position
        risk_amount = self.capital * self.risk_per_trade
        risk_per_unit = abs(price - stop_loss)
        
        if risk_per_unit > 0:
            quantity = risk_amount / risk_per_unit
        else:
            quantity = (self.capital * 0.1) / price  # 10% du capital
        
        # Commission
        commission_cost = price * quantity * self.commission
        
        if self.capital < price * quantity + commission_cost:
            return  # Pas assez de capital
        
        self.capital -= commission_cost
        
        trade = Trade(
            entry_date=current.timestamp,
            exit_date=None,
            symbol='BACKTEST',
            direction=direction,
            entry_price=price,
            exit_price=None,
            quantity=quantity,
            stop_loss=stop_loss,
            take_profit=take_profit,
            signal_confidence=signal.get('confidence', 0.5),
            status='OPEN'
        )
        
        self.open_trades.append(trade)
    
    def _update_open_trades(self, current: OHLCV):
        """Met à jour et ferme les trades si nécessaire"""
        closed = []
        
        for trade in self.open_trades:
            if trade.direction == TradeDirection.LONG:
                # Stop Loss
                if current.low <= trade.stop_loss:
                    trade.close(trade.stop_loss, current.timestamp, 'STOPPED')
                    closed.append(trade)
                # Take Profit
                elif current.high >= trade.take_profit:
                    trade.close(trade.take_profit, current.timestamp, 'TARGET')
                    closed.append(trade)
            else:  # SHORT
                # Stop Loss
                if current.high >= trade.stop_loss:
                    trade.close(trade.stop_loss, current.timestamp, 'STOPPED')
                    closed.append(trade)
                # Take Profit
                elif current.low <= trade.take_profit:
                    trade.close(trade.take_profit, current.timestamp, 'TARGET')
                    closed.append(trade)
        
        for trade in closed:
            self.open_trades.remove(trade)
            self.trades.append(trade)
            # Mettre à jour le capital
            commission = abs(trade.pnl) * self.commission
            self.capital += trade.pnl - commission
    
    def _update_equity(self, current: OHLCV):
        """Met à jour la courbe d'équité"""
        equity = self.capital
        
        # Ajouter la valeur des positions ouvertes
        for trade in self.open_trades:
            if trade.direction == TradeDirection.LONG:
                unrealized_pnl = (current.close - trade.entry_price) * trade.quantity
            else:
                unrealized_pnl = (trade.entry_price - current.close) * trade.quantity
            equity += unrealized_pnl
        
        self.equity_curve.append(equity)
    
    def _calculate_results(self, start_date: datetime, end_date: datetime) -> BacktestResult:
        """Calcule les résultats finaux du backtest"""
        total_trades = len(self.trades)
        
        if total_trades == 0:
            return BacktestResult(
                start_date=start_date,
                end_date=end_date,
                initial_capital=self.initial_capital,
                final_capital=self.capital,
                total_trades=0,
                winning_trades=0,
                losing_trades=0,
                win_rate=0.0,
                total_return=0.0,
                total_return_percent=0.0,
                avg_trade_return=0.0,
                avg_win=0.0,
                avg_loss=0.0,
                profit_factor=0.0,
                sharpe_ratio=0.0,
                sortino_ratio=0.0,
                calmar_ratio=0.0,
                max_drawdown=0.0,
                max_drawdown_percent=0.0,
                max_consecutive_losses=0,
                trades=[],
                equity_curve=self.equity_curve,
                drawdown_curve=[]
            )
        
        # Trades gagnants/perdants
        winning_trades = [t for t in self.trades if t.pnl > 0]
        losing_trades = [t for t in self.trades if t.pnl <= 0]
        
        win_rate = len(winning_trades) / total_trades
        
        # Rendements
        total_return = self.capital - self.initial_capital
        total_return_percent = (total_return / self.initial_capital) * 100
        
        trade_returns = [t.pnl_percent for t in self.trades]
        avg_trade_return = np.mean(trade_returns)
        
        avg_win = np.mean([t.pnl_percent for t in winning_trades]) if winning_trades else 0
        avg_loss = np.mean([t.pnl_percent for t in losing_trades]) if losing_trades else 0
        
        # Profit Factor
        gross_profit = sum(t.pnl for t in winning_trades)
        gross_loss = abs(sum(t.pnl for t in losing_trades))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
        
        # Drawdown
        equity = np.array(self.equity_curve)
        peak = np.maximum.accumulate(equity)
        drawdown = (peak - equity)
        drawdown_percent = (drawdown / peak) * 100
        
        max_drawdown = np.max(drawdown)
        max_drawdown_percent = np.max(drawdown_percent)
        
        # Sharpe Ratio (annualisé)
        returns = np.diff(equity) / equity[:-1]
        if len(returns) > 0 and np.std(returns) > 0:
            sharpe_ratio = (np.mean(returns) / np.std(returns)) * np.sqrt(252)
        else:
            sharpe_ratio = 0.0
        
        # Sortino Ratio (seulement volatilité négative)
        negative_returns = returns[returns < 0]
        if len(negative_returns) > 0 and np.std(negative_returns) > 0:
            sortino_ratio = (np.mean(returns) / np.std(negative_returns)) * np.sqrt(252)
        else:
            sortino_ratio = sharpe_ratio
        
        # Calmar Ratio
        years = (end_date - start_date).days / 365
        annual_return = total_return_percent / years if years > 0 else total_return_percent
        calmar_ratio = annual_return / max_drawdown_percent if max_drawdown_percent > 0 else 0
        
        # Max consecutive losses
        consecutive_losses = 0
        max_consecutive = 0
        for trade in self.trades:
            if trade.pnl <= 0:
                consecutive_losses += 1
                max_consecutive = max(max_consecutive, consecutive_losses)
            else:
                consecutive_losses = 0
        
        return BacktestResult(
            start_date=start_date,
            end_date=end_date,
            initial_capital=self.initial_capital,
            final_capital=self.capital,
            total_trades=total_trades,
            winning_trades=len(winning_trades),
            losing_trades=len(losing_trades),
            win_rate=win_rate,
            total_return=total_return,
            total_return_percent=total_return_percent,
            avg_trade_return=avg_trade_return,
            avg_win=avg_win,
            avg_loss=avg_loss,
            profit_factor=profit_factor,
            sharpe_ratio=sharpe_ratio,
            sortino_ratio=sortino_ratio,
            calmar_ratio=calmar_ratio,
            max_drawdown=max_drawdown,
            max_drawdown_percent=max_drawdown_percent,
            max_consecutive_losses=max_consecutive,
            trades=self.trades,
            equity_curve=self.equity_curve,
            drawdown_curve=drawdown_percent.tolist()
        )
    
    def generate_report(self, result: BacktestResult) -> str:
        """Génère un rapport de backtest détaillé"""
        report = []
        
        report.append("╔══════════════════════════════════════════════════════════════════════╗")
        report.append("║                  🧪 RAPPORT DE BACKTESTING                           ║")
        report.append("╠══════════════════════════════════════════════════════════════════════╣")
        report.append(f"║  📅 Période: {result.start_date.strftime('%Y-%m-%d')} → {result.end_date.strftime('%Y-%m-%d')}")
        report.append(f"║  💰 Capital initial: ${result.initial_capital:,.2f}")
        report.append(f"║  💵 Capital final: ${result.final_capital:,.2f}")
        report.append("╠══════════════════════════════════════════════════════════════════════╣")
        report.append("║                     📊 STATISTIQUES DE TRADING                       ║")
        report.append("╠══════════════════════════════════════════════════════════════════════╣")
        report.append(f"║  📈 Total trades: {result.total_trades}")
        report.append(f"║  ✅ Trades gagnants: {result.winning_trades} ({result.win_rate*100:.1f}%)")
        report.append(f"║  ❌ Trades perdants: {result.losing_trades}")
        report.append(f"║  📊 Gain moyen: {result.avg_win:+.2f}%")
        report.append(f"║  📉 Perte moyenne: {result.avg_loss:.2f}%")
        report.append("╠══════════════════════════════════════════════════════════════════════╣")
        report.append("║                      💹 PERFORMANCE                                  ║")
        report.append("╠══════════════════════════════════════════════════════════════════════╣")
        report.append(f"║  💰 Rendement total: {result.total_return_percent:+.2f}%")
        report.append(f"║  📊 Rendement moyen/trade: {result.avg_trade_return:+.2f}%")
        report.append(f"║  📈 Profit Factor: {result.profit_factor:.2f}")
        report.append(f"║  📉 Max Drawdown: {result.max_drawdown_percent:.2f}%")
        report.append("╠══════════════════════════════════════════════════════════════════════╣")
        report.append("║                       📐 RATIOS                                      ║")
        report.append("╠══════════════════════════════════════════════════════════════════════╣")
        report.append(f"║  📊 Sharpe Ratio: {result.sharpe_ratio:.2f}")
        report.append(f"║  📈 Sortino Ratio: {result.sortino_ratio:.2f}")
        report.append(f"║  📉 Calmar Ratio: {result.calmar_ratio:.2f}")
        report.append(f"║  🔴 Max pertes consécutives: {result.max_consecutive_losses}")
        report.append("╚══════════════════════════════════════════════════════════════════════╝")
        
        # Interprétation
        report.append("")
        report.append("╔══════════════════════════════════════════════════════════════════════╗")
        report.append("║                      📝 INTERPRÉTATION                               ║")
        report.append("╠══════════════════════════════════════════════════════════════════════╣")
        
        if result.win_rate >= 0.55:
            report.append("║  ✅ Win Rate > 55%: Stratégie avec bon taux de réussite")
        elif result.win_rate >= 0.45:
            report.append("║  🟡 Win Rate 45-55%: Stratégie moyenne, vérifier le risk/reward")
        else:
            report.append("║  ❌ Win Rate < 45%: Stratégie à optimiser")
        
        if result.profit_factor >= 2.0:
            report.append("║  ✅ Profit Factor > 2: Excellente rentabilité")
        elif result.profit_factor >= 1.5:
            report.append("║  🟢 Profit Factor > 1.5: Bonne rentabilité")
        elif result.profit_factor >= 1.0:
            report.append("║  🟡 Profit Factor 1-1.5: Rentabilité marginale")
        else:
            report.append("║  ❌ Profit Factor < 1: Stratégie non rentable")
        
        if result.sharpe_ratio >= 2.0:
            report.append("║  ✅ Sharpe > 2: Excellent rendement ajusté au risque")
        elif result.sharpe_ratio >= 1.0:
            report.append("║  🟢 Sharpe > 1: Bon rendement ajusté au risque")
        elif result.sharpe_ratio >= 0:
            report.append("║  🟡 Sharpe 0-1: Rendement faible par rapport au risque")
        else:
            report.append("║  ❌ Sharpe < 0: Rendement négatif")
        
        if result.max_drawdown_percent <= 10:
            report.append("║  ✅ Drawdown < 10%: Risque bien contrôlé")
        elif result.max_drawdown_percent <= 20:
            report.append("║  🟡 Drawdown 10-20%: Risque acceptable")
        else:
            report.append("║  ❌ Drawdown > 20%: Risque élevé")
        
        report.append("╚══════════════════════════════════════════════════════════════════════╝")
        
        return "\n".join(report)


# Test si exécuté directement
if __name__ == "__main__":
    print("🧪 Test Backtesting Engine v1.0")
    print("=" * 50)
    
    engine = BacktestEngine(initial_capital=10000)
    
    # Générer données synthétiques
    print("\n📊 Génération de données synthétiques (365 jours)...")
    data = engine.generate_synthetic_data('TEST', days=365, volatility=0.02, trend=0.0003)
    
    # Fonction de signal simple pour le test
    def simple_signal(market_data: Dict, history: Dict) -> Dict:
        rsi = market_data.get('rsi', 50)
        momentum = market_data.get('momentum', 0)
        price = market_data.get('price', 100)
        
        if rsi < 35 and momentum > 0:
            return {
                'signal_type': 'BUY',
                'confidence': 0.7,
                'stop_loss': price * 0.95,
                'target': price * 1.10
            }
        elif rsi > 65 and momentum < 0:
            return {
                'signal_type': 'SELL',
                'confidence': 0.7,
                'stop_loss': price * 1.05,
                'target': price * 0.90
            }
        return None
    
    # Exécuter le backtest
    print("🔄 Exécution du backtest...")
    result = engine.run_backtest(data, simple_signal, min_confidence=0.5)
    
    # Afficher le rapport
    print("\n" + engine.generate_report(result))
    
    print("\n✅ Test terminé!")
