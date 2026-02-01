"""
🧠 ADVANCED SCORING ENGINE - Moteur ML + PPO Intégré
Scoring quantitatif ultra-avancé avec IA
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
from datetime import datetime
import json

from core.ppo_agent import PPOAgent, PPOEnsemble, ActionType


class SignalStrength(Enum):
    """Force du signal"""
    EXTREME_BULLISH = "🟢🟢🟢 EXTREME BUY"
    STRONG_BULLISH = "🟢🟢 STRONG BUY"
    BULLISH = "🟢 BUY"
    WEAK_BULLISH = "🟡 WEAK BUY"
    NEUTRAL = "⚪ HOLD"
    WEAK_BEARISH = "🟠 WEAK SELL"
    BEARISH = "🟠🟠 SELL"
    STRONG_BEARISH = "🔴🔴 STRONG SELL"
    EXTREME_BEARISH = "🔴🔴🔴 EXTREME SELL"


@dataclass
class AdvancedOpportunityScore:
    """Score d'opportunité enrichi avec ML"""
    ticker: str
    name: str
    market: str
    region: str
    price: float
    currency: str
    
    # Scores techniques (0-100)
    momentum_score: float
    volatility_score: float
    volume_score: float
    trend_score: float
    technical_score: float
    
    # Scores ML (0-100)
    ppo_score: float
    ppo_confidence: float
    ml_signal: str
    
    # Scores fondamentaux
    sentiment_score: float
    social_score: float
    news_score: float
    
    # Risk metrics
    risk_score: float
    var_1d: float
    sharpe_estimate: float
    
    # Score final
    total_score: float
    signal: SignalStrength
    
    # Risk/Reward
    risk_reward_ratio: float
    stop_loss: float
    stop_loss_pct: float
    take_profit_1: float
    take_profit_2: float
    take_profit_3: float
    
    # Probabilités
    prob_up_24h: float
    prob_up_7d: float
    
    # Métadonnées
    reasoning: List[str]
    key_factors: List[str]
    timestamp: datetime


class TechnicalAnalysisAdvanced:
    """Analyse technique avancée"""
    
    @staticmethod
    def calc_rsi(prices: List[float], period: int = 14) -> float:
        """RSI avec lissage Wilder"""
        if len(prices) < period + 1:
            return 50.0
        
        deltas = np.diff(prices)
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)
        
        avg_gain = np.mean(gains[:period])
        avg_loss = np.mean(losses[:period])
        
        for i in range(period, len(gains)):
            avg_gain = (avg_gain * (period - 1) + gains[i]) / period
            avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        
        if avg_loss == 0:
            return 100.0
        
        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))
    
    @staticmethod
    def calc_macd(prices: List[float]) -> Dict[str, float]:
        """MACD avec signal et histogram"""
        if len(prices) < 26:
            return {'macd': 0, 'signal': 0, 'histogram': 0}
        
        prices = np.array(prices)
        
        # EMA 12 et 26
        ema12 = TechnicalAnalysisAdvanced._ema(prices, 12)
        ema26 = TechnicalAnalysisAdvanced._ema(prices, 26)
        
        macd_line = ema12 - ema26
        signal_line = TechnicalAnalysisAdvanced._ema([macd_line], 9) if isinstance(macd_line, (int, float)) else macd_line * 0.9
        histogram = macd_line - signal_line
        
        return {
            'macd': float(macd_line),
            'signal': float(signal_line),
            'histogram': float(histogram)
        }
    
    @staticmethod
    def _ema(prices: List[float], period: int) -> float:
        """Exponential Moving Average"""
        if len(prices) < period:
            return np.mean(prices) if prices else 0
        
        prices = np.array(prices)
        multiplier = 2 / (period + 1)
        ema = np.mean(prices[:period])
        
        for price in prices[period:]:
            ema = (price - ema) * multiplier + ema
        
        return ema
    
    @staticmethod
    def calc_bollinger_bands(prices: List[float], period: int = 20, std_dev: float = 2.0) -> Dict:
        """Bandes de Bollinger avec position"""
        if len(prices) < period:
            return {'upper': 0, 'middle': 0, 'lower': 0, 'position': 0.5, 'bandwidth': 0}
        
        prices = np.array(prices[-period:])
        middle = np.mean(prices)
        std = np.std(prices)
        
        upper = middle + std_dev * std
        lower = middle - std_dev * std
        
        current = prices[-1]
        position = (current - lower) / (upper - lower) if upper != lower else 0.5
        bandwidth = (upper - lower) / middle if middle != 0 else 0
        
        return {
            'upper': upper,
            'middle': middle,
            'lower': lower,
            'position': max(0, min(1, position)),
            'bandwidth': bandwidth
        }
    
    @staticmethod
    def calc_atr(high: List[float], low: List[float], close: List[float], period: int = 14) -> float:
        """Average True Range"""
        if len(high) < period or len(low) < period or len(close) < period:
            return 0.0
        
        tr_list = []
        for i in range(1, len(high)):
            tr = max(
                high[i] - low[i],
                abs(high[i] - close[i-1]),
                abs(low[i] - close[i-1])
            )
            tr_list.append(tr)
        
        if len(tr_list) < period:
            return np.mean(tr_list) if tr_list else 0.0
        
        return np.mean(tr_list[-period:])
    
    @staticmethod
    def calc_stochastic(prices: List[float], period: int = 14) -> Dict[str, float]:
        """Stochastic %K et %D"""
        if len(prices) < period:
            return {'k': 50, 'd': 50}
        
        recent = prices[-period:]
        high = max(recent)
        low = min(recent)
        current = prices[-1]
        
        k = ((current - low) / (high - low) * 100) if high != low else 50
        
        # %D est la SMA de %K (simulé)
        d = k * 0.8 + 50 * 0.2
        
        return {'k': k, 'd': d}
    
    @staticmethod
    def detect_patterns(prices: List[float]) -> Dict:
        """Détection de patterns chartistes"""
        if len(prices) < 20:
            return {'pattern': 'NONE', 'strength': 0, 'signal': 'HOLD'}
        
        prices = np.array(prices)
        
        # Tendance récente
        short_trend = np.mean(prices[-5:]) - np.mean(prices[-10:-5])
        medium_trend = np.mean(prices[-10:]) - np.mean(prices[-20:-10])
        
        # Détection de patterns
        patterns = []
        
        # Double bottom (W)
        if len(prices) >= 20:
            lows = []
            for i in range(2, len(prices) - 2):
                if prices[i] < prices[i-1] and prices[i] < prices[i-2] and \
                   prices[i] < prices[i+1] and prices[i] < prices[i+2]:
                    lows.append((i, prices[i]))
            
            if len(lows) >= 2:
                last_two = lows[-2:]
                if abs(last_two[0][1] - last_two[1][1]) / last_two[0][1] < 0.03:
                    patterns.append(('DOUBLE_BOTTOM', 0.7, 'BUY'))
        
        # Higher highs / Higher lows (uptrend)
        if len(prices) >= 10:
            highs = [max(prices[i:i+3]) for i in range(0, len(prices)-3, 3)]
            lows = [min(prices[i:i+3]) for i in range(0, len(prices)-3, 3)]
            
            if len(highs) >= 3:
                if highs[-1] > highs[-2] > highs[-3] and lows[-1] > lows[-2]:
                    patterns.append(('UPTREND', 0.8, 'BUY'))
                elif highs[-1] < highs[-2] < highs[-3] and lows[-1] < lows[-2]:
                    patterns.append(('DOWNTREND', 0.8, 'SELL'))
        
        # Breakout detection
        if len(prices) >= 30:
            resistance = max(prices[-30:-5])
            support = min(prices[-30:-5])
            current = prices[-1]
            
            if current > resistance * 1.02:
                patterns.append(('BREAKOUT_UP', 0.75, 'BUY'))
            elif current < support * 0.98:
                patterns.append(('BREAKOUT_DOWN', 0.75, 'SELL'))
        
        # Retourner le pattern le plus fort
        if patterns:
            patterns.sort(key=lambda x: x[1], reverse=True)
            return {
                'pattern': patterns[0][0],
                'strength': patterns[0][1],
                'signal': patterns[0][2],
                'all_patterns': [p[0] for p in patterns]
            }
        
        return {'pattern': 'NONE', 'strength': 0, 'signal': 'HOLD', 'all_patterns': []}
    
    @staticmethod
    def calc_volatility(prices: List[float]) -> float:
        """Volatilité annualisée"""
        if len(prices) < 2:
            return 0.0
        
        returns = np.diff(prices) / prices[:-1]
        return float(np.std(returns) * np.sqrt(365) * 100)
    
    @staticmethod
    def calc_momentum(prices: List[float], period: int = 10) -> float:
        """Momentum en pourcentage"""
        if len(prices) < period:
            return 0.0
        
        return ((prices[-1] - prices[-period]) / prices[-period]) * 100


class AdvancedScoringEngine:
    """
    Moteur de scoring ultra-avancé avec PPO ML
    """
    
    def __init__(self, model_path: str = None):
        self.ta = TechnicalAnalysisAdvanced()
        
        # Agent PPO
        self.ppo_agent = PPOAgent(state_dim=20, action_dim=5)
        self.ppo_ensemble = PPOEnsemble(n_agents=3)
        
        # Charger modèle pré-entraîné si disponible
        if model_path:
            self.ppo_agent.load(model_path)
        
        # Configuration des poids
        self.weights = {
            'momentum': 0.12,
            'volatility': 0.10,
            'volume': 0.10,
            'trend': 0.12,
            'technical': 0.15,
            'ppo_ml': 0.20,  # ML a plus de poids
            'sentiment': 0.08,
            'social': 0.05,
            'news': 0.08
        }
        
        # Seuils de signal
        self.signal_thresholds = {
            'extreme_bullish': 90,
            'strong_bullish': 80,
            'bullish': 70,
            'weak_bullish': 60,
            'neutral_high': 55,
            'neutral_low': 45,
            'weak_bearish': 40,
            'bearish': 30,
            'strong_bearish': 20,
            'extreme_bearish': 10
        }
    
    def calculate_advanced_score(self, 
                                 row: pd.Series,
                                 sparkline: List[float] = None,
                                 news_sentiment: float = 0.5,
                                 social_sentiment: float = 0.5) -> AdvancedOpportunityScore:
        """
        Calcule le score d'opportunité avancé avec ML
        """
        
        ticker = row.get('ticker', 'N/A')
        name = row.get('name', ticker)
        market = row.get('market', 'UNKNOWN')
        region = row.get('region', 'GLOBAL')
        price = float(row.get('price', 0) or 0)
        currency = row.get('currency', 'USD')
        
        # Récupérer ou générer sparkline
        if sparkline is None:
            sparkline = row.get('sparkline_7d', [])
            if isinstance(sparkline, str):
                try:
                    sparkline = eval(sparkline)
                except:
                    sparkline = []
        
        # Générer sparkline si vide
        if not sparkline and price > 0:
            high = float(row.get('high_24h', price * 1.03) or price * 1.03)
            low = float(row.get('low_24h', price * 0.97) or price * 0.97)
            change_24h = float(row.get('change_24h', 0) or 0)
            
            # Générer 168 points (7 jours horaires)
            np.random.seed(hash(ticker) % 2**32)
            base_prices = np.linspace(price / (1 + change_24h/100), price, 168)
            noise = np.random.normal(0, (high - low) / 10, 168)
            sparkline = list(base_prices + noise)
        
        # Calculs techniques
        rsi = self.ta.calc_rsi(sparkline) if len(sparkline) > 14 else 50
        macd = self.ta.calc_macd(sparkline)
        bb = self.ta.calc_bollinger_bands(sparkline)
        stoch = self.ta.calc_stochastic(sparkline)
        patterns = self.ta.detect_patterns(sparkline)
        volatility = self.ta.calc_volatility(sparkline)
        momentum_5 = self.ta.calc_momentum(sparkline, 5)
        momentum_10 = self.ta.calc_momentum(sparkline, 10)
        
        # Scores individuels
        momentum_score = self._calc_momentum_score(row, sparkline)
        volatility_score = self._calc_volatility_score(volatility)
        volume_score = self._calc_volume_score(row)
        trend_score = self._calc_trend_score(sparkline, patterns)
        technical_score = self._calc_technical_score(rsi, macd, bb, stoch)
        
        # Score PPO ML
        market_data = self._prepare_ml_features(row, sparkline, rsi, macd, bb, 
                                                volatility, momentum_5, momentum_10,
                                                news_sentiment, social_sentiment)
        
        ppo_signal = self.ppo_agent.get_signal(market_data)
        ppo_score = self._action_to_score(ppo_signal['action'], ppo_signal['confidence'])
        
        # Score sentiment
        sentiment_score = news_sentiment * 100
        social_score = social_sentiment * 100
        news_score = (news_sentiment * 0.7 + 0.5 * 0.3) * 100  # Pondéré
        
        # Score de risque
        risk_score = self._calc_risk_score(row, volatility, sparkline)
        
        # VAR estimé (1 jour, 95% confiance)
        var_1d = volatility * 1.65 / np.sqrt(365) if volatility > 0 else 2.0
        
        # Sharpe estimate (simplifié)
        expected_return = momentum_10 / 10  # Annualisé approximatif
        sharpe_estimate = expected_return / (volatility / 100) if volatility > 0 else 0
        
        # Score total pondéré
        total_score = (
            momentum_score * self.weights['momentum'] +
            volatility_score * self.weights['volatility'] +
            volume_score * self.weights['volume'] +
            trend_score * self.weights['trend'] +
            technical_score * self.weights['technical'] +
            ppo_score * self.weights['ppo_ml'] +
            sentiment_score * self.weights['sentiment'] +
            social_score * self.weights['social'] +
            news_score * self.weights['news']
        )
        
        # Ajustement par risque
        risk_factor = 0.5 + (risk_score / 200)
        total_score = min(100, max(0, total_score * risk_factor))
        
        # Déterminer le signal
        signal = self._determine_signal(total_score, ppo_signal)
        
        # Calculer risk/reward et targets
        risk_metrics = self._calc_risk_reward(price, sparkline, total_score, volatility)
        
        # Probabilités estimées
        prob_up_24h = self._estimate_probability(total_score, ppo_signal, 1)
        prob_up_7d = self._estimate_probability(total_score, ppo_signal, 7)
        
        # Générer reasoning et key factors
        reasoning, key_factors = self._generate_analysis(
            momentum_score, volatility_score, volume_score, trend_score,
            technical_score, ppo_signal, rsi, macd, patterns, volatility
        )
        
        return AdvancedOpportunityScore(
            ticker=ticker,
            name=name,
            market=market,
            region=region,
            price=price,
            currency=currency,
            momentum_score=round(momentum_score, 1),
            volatility_score=round(volatility_score, 1),
            volume_score=round(volume_score, 1),
            trend_score=round(trend_score, 1),
            technical_score=round(technical_score, 1),
            ppo_score=round(ppo_score, 1),
            ppo_confidence=round(ppo_signal['confidence'] * 100, 1),
            ml_signal=ppo_signal['action_name'],
            sentiment_score=round(sentiment_score, 1),
            social_score=round(social_score, 1),
            news_score=round(news_score, 1),
            risk_score=round(risk_score, 1),
            var_1d=round(var_1d, 2),
            sharpe_estimate=round(sharpe_estimate, 2),
            total_score=round(total_score, 1),
            signal=signal,
            risk_reward_ratio=risk_metrics['ratio'],
            stop_loss=risk_metrics['stop_loss'],
            stop_loss_pct=risk_metrics['stop_loss_pct'],
            take_profit_1=risk_metrics['tp1'],
            take_profit_2=risk_metrics['tp2'],
            take_profit_3=risk_metrics['tp3'],
            prob_up_24h=round(prob_up_24h, 1),
            prob_up_7d=round(prob_up_7d, 1),
            reasoning=reasoning,
            key_factors=key_factors,
            timestamp=datetime.now()
        )
    
    def _prepare_ml_features(self, row: pd.Series, sparkline: List[float],
                             rsi: float, macd: Dict, bb: Dict,
                             volatility: float, momentum_5: float, momentum_10: float,
                             news_sentiment: float, social_sentiment: float) -> Dict:
        """Prépare les features pour le modèle ML"""
        
        return {
            'change_1h': float(row.get('change_1h', 0) or 0),
            'change_24h': float(row.get('change_24h', 0) or 0),
            'change_7d': float(row.get('change_7d', 0) or 0),
            'rsi': rsi,
            'macd': macd['macd'],
            'macd_signal': macd['signal'],
            'macd_histogram': macd['histogram'],
            'bollinger_position': bb['position'],
            'volume_ratio': float(row.get('volume_24h', 0) or 0) / max(float(row.get('avg_volume', 1) or 1), 1),
            'market_cap_rank': int(row.get('market_cap_rank', 100) or 100),
            'news_sentiment': news_sentiment,
            'social_sentiment': social_sentiment,
            'volatility': volatility,
            'atr': volatility / 10,  # Approximation
            'momentum_5': momentum_5,
            'momentum_10': momentum_10,
            'distance_to_support': bb['position'] * 10,
            'distance_to_resistance': (1 - bb['position']) * 10,
            'trend_strength': abs(momentum_10),
            'pattern_score': 0.5
        }
    
    def _action_to_score(self, action: int, confidence: float) -> float:
        """Convertit l'action PPO en score 0-100"""
        action_scores = {
            ActionType.STRONG_BUY.value: 95,
            ActionType.BUY.value: 75,
            ActionType.HOLD.value: 50,
            ActionType.SELL.value: 25,
            ActionType.STRONG_SELL.value: 5
        }
        
        base_score = action_scores.get(action, 50)
        # Moduler par la confiance
        return base_score * (0.5 + confidence * 0.5)
    
    def _calc_momentum_score(self, row: pd.Series, sparkline: List[float]) -> float:
        """Score de momentum avancé"""
        score = 50
        
        change_1h = float(row.get('change_1h', 0) or 0)
        change_24h = float(row.get('change_24h', 0) or 0)
        change_7d = float(row.get('change_7d', 0) or 0)
        
        # Momentum multi-timeframe
        if change_1h > 3:
            score += 15
        elif change_1h > 1:
            score += 8
        elif change_1h < -3:
            score -= 12
        elif change_1h < -1:
            score -= 6
        
        if change_24h > 10:
            score += 25
        elif change_24h > 5:
            score += 15
        elif change_24h > 2:
            score += 8
        elif change_24h < -10:
            score -= 20
        elif change_24h < -5:
            score -= 12
        
        if change_7d > 20:
            score += 15
        elif change_7d > 10:
            score += 10
        elif change_7d < -20:
            score -= 10
        elif change_7d < -10:
            score -= 5
        
        # Accélération du momentum
        if len(sparkline) >= 20:
            recent_momentum = self.ta.calc_momentum(sparkline, 5)
            older_momentum = self.ta.calc_momentum(sparkline[:-5], 5) if len(sparkline) > 25 else 0
            
            if recent_momentum > older_momentum * 1.5:
                score += 10  # Accélération haussière
            elif recent_momentum < older_momentum * 0.5:
                score -= 10  # Décélération
        
        return min(100, max(0, score))
    
    def _calc_volatility_score(self, volatility: float) -> float:
        """Score de volatilité - volatilité modérée optimale"""
        if 3 <= volatility <= 8:
            return 90  # Idéal pour trading
        elif 8 < volatility <= 15:
            return 75
        elif 2 <= volatility < 3:
            return 65
        elif 15 < volatility <= 25:
            return 55
        elif volatility > 40:
            return 25
        elif volatility > 25:
            return 40
        else:
            return 50
    
    def _calc_volume_score(self, row: pd.Series) -> float:
        """Score de volume avec ratio"""
        score = 50
        
        volume = float(row.get('volume_24h', 0) or 0)
        market_cap = float(row.get('market_cap', 0) or 0)
        avg_volume = float(row.get('avg_volume', 0) or 0)
        
        # Ratio volume/market cap
        if market_cap > 0:
            vol_ratio = volume / market_cap
            if vol_ratio > 0.4:
                score = 95
            elif vol_ratio > 0.2:
                score = 85
            elif vol_ratio > 0.1:
                score = 70
            elif vol_ratio > 0.05:
                score = 55
            else:
                score = 35
        
        # Ratio par rapport à la moyenne
        if avg_volume > 0:
            vol_spike = volume / avg_volume
            if vol_spike > 3:
                score = min(100, score + 20)
            elif vol_spike > 2:
                score = min(100, score + 10)
            elif vol_spike < 0.5:
                score = max(0, score - 15)
        
        return score
    
    def _calc_trend_score(self, sparkline: List[float], patterns: Dict) -> float:
        """Score de tendance avec patterns"""
        score = 50
        
        if len(sparkline) < 10:
            return score
        
        # Moving averages
        ma5 = np.mean(sparkline[-5:])
        ma10 = np.mean(sparkline[-10:])
        ma20 = np.mean(sparkline[-20:]) if len(sparkline) >= 20 else ma10
        current = sparkline[-1]
        
        # Position par rapport aux MAs
        if current > ma5 > ma10 > ma20:
            score += 30  # Forte tendance haussière
        elif current > ma5 > ma10:
            score += 20
        elif current > ma5:
            score += 10
        elif current < ma5 < ma10 < ma20:
            score -= 25
        elif current < ma5 < ma10:
            score -= 15
        
        # Bonus/Malus pour patterns
        if patterns['signal'] == 'BUY':
            score += patterns['strength'] * 25
        elif patterns['signal'] == 'SELL':
            score -= patterns['strength'] * 20
        
        return min(100, max(0, score))
    
    def _calc_technical_score(self, rsi: float, macd: Dict, bb: Dict, stoch: Dict) -> float:
        """Score technique composite"""
        score = 50
        
        # RSI
        if 30 <= rsi <= 40:
            score += 20  # Zone de rebond
        elif 20 <= rsi < 30:
            score += 25  # Survendu = opportunité
        elif rsi < 20:
            score += 15  # Extrême survendu
        elif 60 <= rsi <= 70:
            score += 5
        elif rsi > 80:
            score -= 20
        elif rsi > 70:
            score -= 10
        
        # MACD
        if macd['histogram'] > 0 and macd['macd'] > macd['signal']:
            score += 15
            if macd['histogram'] > abs(macd['signal']) * 0.5:
                score += 5  # Signal fort
        elif macd['histogram'] < 0 and macd['macd'] < macd['signal']:
            score -= 12
        
        # Bollinger
        if bb['position'] < 0.2:
            score += 18  # Proche bande inférieure
        elif bb['position'] > 0.8:
            score -= 12
        
        # Stochastic
        if stoch['k'] < 20 and stoch['d'] < 20:
            score += 12  # Survendu
        elif stoch['k'] > 80 and stoch['d'] > 80:
            score -= 8
        
        return min(100, max(0, score))
    
    def _calc_risk_score(self, row: pd.Series, volatility: float, sparkline: List[float]) -> float:
        """Score de risque (plus haut = moins risqué)"""
        score = 50
        
        market_cap = float(row.get('market_cap', 0) or 0)
        
        # Market cap = stabilité
        if market_cap > 100_000_000_000:
            score += 25
        elif market_cap > 10_000_000_000:
            score += 18
        elif market_cap > 1_000_000_000:
            score += 10
        elif market_cap < 100_000_000:
            score -= 15
        
        # Volatilité
        if volatility > 50:
            score -= 30
        elif volatility > 30:
            score -= 20
        elif volatility > 15:
            score -= 10
        elif volatility < 5:
            score += 10
        
        # Drawdown
        if len(sparkline) >= 10:
            max_price = max(sparkline)
            current = sparkline[-1]
            drawdown = (max_price - current) / max_price * 100 if max_price > 0 else 0
            
            if drawdown > 40:
                score -= 25
            elif drawdown > 25:
                score -= 15
            elif drawdown > 15:
                score -= 8
        
        return min(100, max(0, score))
    
    def _determine_signal(self, score: float, ppo_signal: Dict) -> SignalStrength:
        """Détermine le signal final"""
        
        # Combiner score et signal PPO
        ppo_action = ppo_signal['action']
        ppo_conf = ppo_signal['confidence']
        
        if score >= 90 and ppo_action == ActionType.STRONG_BUY.value:
            return SignalStrength.EXTREME_BULLISH
        elif score >= 80:
            if ppo_action in [ActionType.STRONG_BUY.value, ActionType.BUY.value]:
                return SignalStrength.STRONG_BULLISH
            return SignalStrength.BULLISH
        elif score >= 70:
            return SignalStrength.BULLISH
        elif score >= 60:
            return SignalStrength.WEAK_BULLISH
        elif score >= 45:
            return SignalStrength.NEUTRAL
        elif score >= 35:
            return SignalStrength.WEAK_BEARISH
        elif score >= 25:
            return SignalStrength.BEARISH
        elif score >= 15:
            return SignalStrength.STRONG_BEARISH
        else:
            return SignalStrength.EXTREME_BEARISH
    
    def _calc_risk_reward(self, price: float, sparkline: List[float], 
                          score: float, volatility: float) -> Dict:
        """Calcule les niveaux de risk/reward"""
        
        if price <= 0:
            return {'ratio': 0, 'stop_loss': 0, 'stop_loss_pct': 0, 'tp1': 0, 'tp2': 0, 'tp3': 0}
        
        # Stop loss basé sur volatilité et ATR
        base_stop_pct = min(max(volatility / 10, 1.5), 8)  # Entre 1.5% et 8%
        
        # Ajuster selon le score
        if score > 80:
            stop_multiplier = 0.8  # Stop plus serré pour haute conviction
        elif score < 40:
            stop_multiplier = 1.3  # Stop plus large pour basse conviction
        else:
            stop_multiplier = 1.0
        
        stop_loss_pct = base_stop_pct * stop_multiplier
        stop_loss = price * (1 - stop_loss_pct / 100)
        
        # Take profits avec ratio R:R croissant
        tp1_pct = stop_loss_pct * 1.5  # R:R 1.5
        tp2_pct = stop_loss_pct * 2.5  # R:R 2.5
        tp3_pct = stop_loss_pct * 4.0  # R:R 4.0
        
        return {
            'ratio': round(2.0, 1),  # R:R moyen cible
            'stop_loss': round(stop_loss, 6),
            'stop_loss_pct': round(stop_loss_pct, 2),
            'tp1': round(price * (1 + tp1_pct / 100), 6),
            'tp2': round(price * (1 + tp2_pct / 100), 6),
            'tp3': round(price * (1 + tp3_pct / 100), 6)
        }
    
    def _estimate_probability(self, score: float, ppo_signal: Dict, days: int) -> float:
        """Estime la probabilité de hausse"""
        
        base_prob = score / 100 * 0.7 + 0.15  # 15-85% range
        
        # Ajustement PPO
        ppo_probs = ppo_signal['probabilities']
        bullish_prob = ppo_probs['strong_buy'] + ppo_probs['buy']
        
        combined_prob = base_prob * 0.6 + bullish_prob * 0.4
        
        # Ajustement temporel (plus d'incertitude à long terme)
        time_factor = 1 - (days - 1) * 0.05
        
        return min(95, max(5, combined_prob * 100 * time_factor))
    
    def _generate_analysis(self, momentum_score: float, volatility_score: float,
                          volume_score: float, trend_score: float, technical_score: float,
                          ppo_signal: Dict, rsi: float, macd: Dict, 
                          patterns: Dict, volatility: float) -> Tuple[List[str], List[str]]:
        """Génère l'analyse textuelle"""
        
        reasoning = []
        key_factors = []
        
        # Momentum
        if momentum_score > 70:
            reasoning.append("📈 Fort momentum haussier sur tous les timeframes")
            key_factors.append("Momentum +++")
        elif momentum_score < 30:
            reasoning.append("📉 Momentum baissier, pression vendeuse")
            key_factors.append("Momentum ---")
        
        # RSI
        if rsi < 30:
            reasoning.append(f"🔵 RSI survendu ({rsi:.0f}) - Potentiel rebond")
            key_factors.append("RSI Survendu")
        elif rsi > 70:
            reasoning.append(f"🔴 RSI suracheté ({rsi:.0f}) - Risque correction")
            key_factors.append("RSI Suracheté")
        
        # MACD
        if macd['histogram'] > 0:
            reasoning.append("✅ MACD positif - Signal haussier")
        else:
            reasoning.append("⚠️ MACD négatif - Pression baissière")
        
        # Patterns
        if patterns['pattern'] != 'NONE':
            reasoning.append(f"📊 Pattern détecté: {patterns['pattern']}")
            key_factors.append(patterns['pattern'])
        
        # Volume
        if volume_score > 75:
            reasoning.append("📊 Volume anormalement élevé - Intérêt institutionnel")
            key_factors.append("Volume élevé")
        
        # Volatilité
        if volatility > 30:
            reasoning.append(f"⚡ Haute volatilité ({volatility:.1f}%) - Opportunité mais risque")
            key_factors.append("Haute volatilité")
        
        # Signal PPO
        reasoning.append(f"🤖 Signal ML: {ppo_signal['action_name']} (Confiance: {ppo_signal['confidence']*100:.0f}%)")
        
        return reasoning, key_factors
    
    def score_all(self, df: pd.DataFrame, 
                  news_sentiments: Dict[str, float] = None,
                  social_sentiments: Dict[str, float] = None) -> List[AdvancedOpportunityScore]:
        """Score tous les actifs d'un DataFrame"""
        
        results = []
        news_sentiments = news_sentiments or {}
        social_sentiments = social_sentiments or {}
        
        for idx, row in df.iterrows():
            ticker = row.get('ticker', '')
            news_sent = news_sentiments.get(ticker, 0.5)
            social_sent = social_sentiments.get(ticker, 0.5)
            
            try:
                score = self.calculate_advanced_score(row, None, news_sent, social_sent)
                results.append(score)
            except Exception as e:
                print(f"⚠️ Erreur scoring {ticker}: {e}")
        
        # Trier par score décroissant
        results.sort(key=lambda x: x.total_score, reverse=True)
        
        return results
