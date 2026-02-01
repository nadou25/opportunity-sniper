"""
🛡️ RISK MANAGER - Gestion Avancée du Risque
Calculs de position sizing, drawdown, et gestion du portefeuille
"""

from dataclasses import dataclass
from typing import Dict, List, Optional
from enum import Enum
import math


class RiskLevel(Enum):
    CONSERVATIVE = "Conservative"
    MODERATE = "Moderate"
    AGGRESSIVE = "Aggressive"


@dataclass
class PositionSize:
    """Résultat du calcul de taille de position"""
    units: float
    value: float
    risk_amount: float
    risk_percent: float
    stop_loss_price: float
    max_loss: float
    potential_gain_tp1: float
    potential_gain_tp2: float
    potential_gain_tp3: float
    risk_reward_ratio: float


@dataclass
class PortfolioRisk:
    """Analyse de risque du portefeuille"""
    total_value: float
    total_risk: float
    risk_percent: float
    max_drawdown: float
    diversification_score: float
    correlation_risk: float
    recommendations: List[str]


class RiskManager:
    """Gestionnaire de risque avancé"""
    
    def __init__(self, config: dict = None):
        self.config = config or self._default_config()
    
    def _default_config(self) -> dict:
        return {
            'max_risk_per_trade': 2.0,  # % du capital
            'max_portfolio_risk': 10.0,  # % total
            'max_position_size': 20.0,  # % du capital par position
            'max_correlated_exposure': 40.0,  # % en actifs corrélés
            'risk_levels': {
                'conservative': {'risk_per_trade': 1.0, 'max_positions': 5},
                'moderate': {'risk_per_trade': 2.0, 'max_positions': 10},
                'aggressive': {'risk_per_trade': 3.0, 'max_positions': 15},
            }
        }
    
    def calculate_position_size(self, 
                               capital: float,
                               entry_price: float,
                               stop_loss: float,
                               take_profit_1: float,
                               take_profit_2: float = None,
                               take_profit_3: float = None,
                               risk_level: RiskLevel = RiskLevel.MODERATE) -> PositionSize:
        """
        Calcule la taille de position optimale basée sur le risque
        Méthode: Fixed Fractional Position Sizing
        """
        
        # Paramètres selon le niveau de risque
        risk_config = self.config['risk_levels'][risk_level.value.lower()]
        risk_percent = risk_config['risk_per_trade']
        
        # Risque par trade en valeur absolue
        risk_amount = capital * (risk_percent / 100)
        
        # Distance au stop loss
        stop_distance = abs(entry_price - stop_loss)
        if stop_distance == 0:
            stop_distance = entry_price * 0.02  # Default 2%
        
        # Calcul du nombre d'unités
        units = risk_amount / stop_distance
        
        # Vérification de la taille max de position
        max_position_value = capital * (self.config['max_position_size'] / 100)
        position_value = units * entry_price
        
        if position_value > max_position_value:
            units = max_position_value / entry_price
            position_value = max_position_value
        
        # Calcul des gains potentiels
        tp1 = take_profit_1 or entry_price * 1.03
        tp2 = take_profit_2 or entry_price * 1.05
        tp3 = take_profit_3 or entry_price * 1.08
        
        gain_tp1 = (tp1 - entry_price) * units
        gain_tp2 = (tp2 - entry_price) * units
        gain_tp3 = (tp3 - entry_price) * units
        
        # Risk/Reward ratio
        risk = stop_distance * units
        reward = (tp1 - entry_price) * units
        rr_ratio = reward / risk if risk > 0 else 0
        
        return PositionSize(
            units=round(units, 6),
            value=round(position_value, 2),
            risk_amount=round(risk_amount, 2),
            risk_percent=risk_percent,
            stop_loss_price=round(stop_loss, 6),
            max_loss=round(risk, 2),
            potential_gain_tp1=round(gain_tp1, 2),
            potential_gain_tp2=round(gain_tp2, 2),
            potential_gain_tp3=round(gain_tp3, 2),
            risk_reward_ratio=round(rr_ratio, 2)
        )
    
    def kelly_criterion(self, 
                       win_rate: float, 
                       avg_win: float, 
                       avg_loss: float) -> float:
        """
        Calcule le pourcentage optimal de capital à risquer
        Formule de Kelly: f* = (bp - q) / b
        où b = ratio gain/perte, p = probabilité de gain, q = 1-p
        """
        if avg_loss == 0 or win_rate <= 0 or win_rate >= 1:
            return 0
        
        b = avg_win / abs(avg_loss)  # Ratio gain/perte
        p = win_rate
        q = 1 - p
        
        kelly = (b * p - q) / b
        
        # Half-Kelly pour être plus conservateur
        half_kelly = kelly / 2
        
        # Limiter entre 0 et le max configuré
        return max(0, min(half_kelly * 100, self.config['max_risk_per_trade']))
    
    def calculate_var(self, 
                     returns: List[float], 
                     confidence: float = 0.95,
                     portfolio_value: float = 10000) -> dict:
        """
        Calcule la Value at Risk (VaR) historique
        """
        if not returns or len(returns) < 20:
            return {
                'var_percent': 0,
                'var_value': 0,
                'confidence': confidence,
                'method': 'historical'
            }
        
        # Tri des rendements
        sorted_returns = sorted(returns)
        
        # Index pour le percentile
        index = int((1 - confidence) * len(sorted_returns))
        
        var_percent = abs(sorted_returns[index])
        var_value = portfolio_value * var_percent / 100
        
        # CVaR (Expected Shortfall)
        cvar_returns = sorted_returns[:index+1]
        cvar_percent = abs(sum(cvar_returns) / len(cvar_returns)) if cvar_returns else 0
        cvar_value = portfolio_value * cvar_percent / 100
        
        return {
            'var_percent': round(var_percent, 2),
            'var_value': round(var_value, 2),
            'cvar_percent': round(cvar_percent, 2),
            'cvar_value': round(cvar_value, 2),
            'confidence': confidence,
            'method': 'historical'
        }
    
    def analyze_portfolio_risk(self, 
                              positions: List[dict],
                              total_capital: float) -> PortfolioRisk:
        """
        Analyse le risque global du portefeuille
        positions: [{'ticker': 'BTC', 'value': 1000, 'risk': 50, 'market': 'CRYPTO'}, ...]
        """
        if not positions:
            return PortfolioRisk(
                total_value=0,
                total_risk=0,
                risk_percent=0,
                max_drawdown=0,
                diversification_score=100,
                correlation_risk=0,
                recommendations=["Aucune position ouverte"]
            )
        
        total_value = sum(p['value'] for p in positions)
        total_risk = sum(p.get('risk', p['value'] * 0.02) for p in positions)
        
        # Concentration par marché
        market_exposure = {}
        for p in positions:
            market = p.get('market', 'UNKNOWN')
            market_exposure[market] = market_exposure.get(market, 0) + p['value']
        
        # Score de diversification (100 = parfait)
        num_positions = len(positions)
        num_markets = len(market_exposure)
        
        # Herfindahl-Hirschman Index simplifié
        hhi = sum((v / total_value * 100) ** 2 for v in market_exposure.values())
        diversification_score = max(0, 100 - hhi / 100)
        
        # Risque de corrélation (simplifié)
        max_market_exposure = max(market_exposure.values())
        correlation_risk = (max_market_exposure / total_value) * 100
        
        # Recommandations
        recommendations = []
        
        if total_risk / total_capital > self.config['max_portfolio_risk'] / 100:
            recommendations.append(f"⚠️ Risque total ({total_risk/total_capital*100:.1f}%) dépasse le max ({self.config['max_portfolio_risk']}%)")
        
        if correlation_risk > self.config['max_correlated_exposure']:
            recommendations.append(f"⚠️ Exposition corrélée élevée ({correlation_risk:.1f}%) - Diversifier")
        
        if num_positions < 3:
            recommendations.append("💡 Considérer plus de diversification (moins de 3 positions)")
        
        if diversification_score < 50:
            recommendations.append("💡 Concentration élevée - Répartir sur plus de marchés")
        
        if not recommendations:
            recommendations.append("✅ Portefeuille bien équilibré")
        
        return PortfolioRisk(
            total_value=round(total_value, 2),
            total_risk=round(total_risk, 2),
            risk_percent=round(total_risk / total_capital * 100, 2),
            max_drawdown=round(total_risk / total_value * 100, 2) if total_value > 0 else 0,
            diversification_score=round(diversification_score, 1),
            correlation_risk=round(correlation_risk, 1),
            recommendations=recommendations
        )
    
    def calculate_optimal_stop_loss(self, 
                                   prices: List[float],
                                   method: str = 'atr') -> dict:
        """
        Calcule le stop loss optimal selon différentes méthodes
        """
        if not prices or len(prices) < 14:
            current = prices[-1] if prices else 0
            return {
                'method': 'default',
                'stop_loss': current * 0.98,
                'distance_percent': 2.0
            }
        
        current = prices[-1]
        
        if method == 'atr':
            # Average True Range
            trs = []
            for i in range(1, len(prices)):
                tr = abs(prices[i] - prices[i-1])
                trs.append(tr)
            
            atr = sum(trs[-14:]) / 14
            stop_loss = current - (atr * 2)
            distance = (current - stop_loss) / current * 100
            
        elif method == 'percent':
            # Pourcentage fixe
            stop_loss = current * 0.98
            distance = 2.0
            
        elif method == 'swing':
            # Dernier swing low
            min_price = min(prices[-20:])
            stop_loss = min_price * 0.99
            distance = (current - stop_loss) / current * 100
            
        else:
            stop_loss = current * 0.98
            distance = 2.0
        
        return {
            'method': method,
            'stop_loss': round(stop_loss, 6),
            'distance_percent': round(distance, 2)
        }
    
    def calculate_take_profits(self, 
                              entry: float, 
                              stop_loss: float,
                              risk_reward_targets: List[float] = None) -> dict:
        """
        Calcule les niveaux de take profit basés sur le R:R
        """
        risk_reward_targets = risk_reward_targets or [1.5, 2.5, 4.0]
        
        risk = entry - stop_loss
        
        take_profits = {}
        for i, rr in enumerate(risk_reward_targets, 1):
            tp = entry + (risk * rr)
            take_profits[f'tp{i}'] = {
                'price': round(tp, 6),
                'risk_reward': rr,
                'gain_percent': round((tp - entry) / entry * 100, 2)
            }
        
        return take_profits
    
    def monte_carlo_simulation(self, 
                              win_rate: float,
                              avg_win: float,
                              avg_loss: float,
                              num_trades: int = 100,
                              simulations: int = 1000,
                              initial_capital: float = 10000) -> dict:
        """
        Simulation Monte Carlo pour estimer les résultats possibles
        """
        import random
        
        final_capitals = []
        max_drawdowns = []
        
        for _ in range(simulations):
            capital = initial_capital
            peak = capital
            max_dd = 0
            
            for _ in range(num_trades):
                if random.random() < win_rate:
                    capital += avg_win * (capital / initial_capital)
                else:
                    capital -= abs(avg_loss) * (capital / initial_capital)
                
                if capital > peak:
                    peak = capital
                
                dd = (peak - capital) / peak * 100
                max_dd = max(max_dd, dd)
                
                if capital <= 0:
                    capital = 0
                    break
            
            final_capitals.append(capital)
            max_drawdowns.append(max_dd)
        
        # Statistiques
        final_capitals.sort()
        
        return {
            'median_capital': round(final_capitals[len(final_capitals)//2], 2),
            'mean_capital': round(sum(final_capitals) / len(final_capitals), 2),
            'percentile_5': round(final_capitals[int(0.05 * len(final_capitals))], 2),
            'percentile_95': round(final_capitals[int(0.95 * len(final_capitals))], 2),
            'worst_case': round(min(final_capitals), 2),
            'best_case': round(max(final_capitals), 2),
            'avg_max_drawdown': round(sum(max_drawdowns) / len(max_drawdowns), 2),
            'ruin_probability': round(sum(1 for c in final_capitals if c <= 0) / len(final_capitals) * 100, 2)
        }
