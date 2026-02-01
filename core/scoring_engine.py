"""
🎯 SCORING ENGINE - Moteur de Scoring Quantitatif Avancé
Calcule un score d'opportunité basé sur des règles mathématiques
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass
from enum import Enum
from datetime import datetime
from core.data_fetcher import TechnicalAnalysis

class SignalType(Enum):
    STRONG_BUY = "🟢 STRONG BUY"
    BUY = "🟡 BUY"
    HOLD = "⚪ HOLD"
    SELL = "🟠 SELL"
    STRONG_SELL = "🔴 STRONG SELL"

@dataclass
class OpportunityScore:
    """Structure d'un score d'opportunité"""
    ticker: str
    name: str
    market: str
    price: float
    
    # Scores individuels (0-100)
    momentum_score: float
    volatility_score: float
    volume_score: float
    trend_score: float
    technical_score: float
    sentiment_score: float
    risk_score: float
    
    # Score final
    total_score: float
    signal: SignalType
    
    # Risk/Reward
    risk_reward_ratio: float
    stop_loss: float
    take_profit_1: float
    take_profit_2: float
    take_profit_3: float
    
    # Métadonnées
    reasoning: List[str]
    timestamp: datetime


class ScoringEngine:
    """Moteur de scoring quantitatif avancé"""
    
    def __init__(self, config: dict = None):
        self.config = config or self._default_config()
        self.ta = TechnicalAnalysis()
        
    def _default_config(self) -> dict:
        """Configuration par défaut des poids"""
        return {
            'weights': {
                'momentum': 0.20,
                'volatility': 0.15,
                'volume': 0.15,
                'trend': 0.20,
                'technical': 0.20,
                'sentiment': 0.10,
            },
            'thresholds': {
                'strong_buy': 80,
                'buy': 65,
                'hold': 45,
                'sell': 30,
            },
            'risk': {
                'default_stop_loss_pct': 2.0,
                'risk_reward_min': 2.0,
                'max_volatility': 50,
            }
        }
    
    def calculate_opportunity_score(self, row: pd.Series, 
                                   news_sentiment: float = 0.5) -> OpportunityScore:
        """Calcule le score d'opportunité complet pour un actif"""
        
        ticker = row.get('ticker', 'N/A')
        name = row.get('name', ticker)
        market = row.get('market', 'UNKNOWN')
        price = float(row.get('price', 0) or 0)
        
        # Générer une sparkline simulée basée sur les données disponibles
        sparkline = row.get('sparkline_7d', [])
        if isinstance(sparkline, str):
            try:
                sparkline = eval(sparkline)
            except:
                sparkline = []
        
        # Si pas de sparkline, générer des prix simulés basés sur high/low/price
        if not sparkline and price > 0:
            high = float(row.get('high_24h', price * 1.02) or price * 1.02)
            low = float(row.get('low_24h', price * 0.98) or price * 0.98)
            # Générer 20 points de prix simulés
            import random
            sparkline = [low + (high - low) * random.random() for _ in range(19)]
            sparkline.append(price)  # Prix actuel en dernier
        
        # Calcul des scores individuels
        momentum_score = self._calc_momentum_score(row, sparkline)
        volatility_score = self._calc_volatility_score(row, sparkline)
        volume_score = self._calc_volume_score(row)
        trend_score = self._calc_trend_score(row, sparkline)
        technical_score = self._calc_technical_score(sparkline)
        sentiment_score = self._calc_sentiment_score(news_sentiment, row)
        
        # Score de risque (inversé: haut = moins risqué)
        risk_score = self._calc_risk_score(row, sparkline)
        
        # Score total pondéré
        weights = self.config['weights']
        total_score = (
            momentum_score * weights['momentum'] +
            volatility_score * weights['volatility'] +
            volume_score * weights['volume'] +
            trend_score * weights['trend'] +
            technical_score * weights['technical'] +
            sentiment_score * weights['sentiment']
        )
        
        # Ajustement par le risque
        risk_adjusted_score = total_score * (0.5 + risk_score * 0.005)
        total_score = min(100, max(0, risk_adjusted_score))
        
        # Détermination du signal
        signal = self._determine_signal(total_score)
        
        # Calcul Risk/Reward
        risk_metrics = self._calc_risk_reward(price, sparkline, total_score)
        
        # Génération du raisonnement
        reasoning = self._generate_reasoning(
            momentum_score, volatility_score, volume_score,
            trend_score, technical_score, sentiment_score, risk_score,
            sparkline
        )
        
        return OpportunityScore(
            ticker=ticker,
            name=name,
            market=market,
            price=price,
            momentum_score=round(momentum_score, 1),
            volatility_score=round(volatility_score, 1),
            volume_score=round(volume_score, 1),
            trend_score=round(trend_score, 1),
            technical_score=round(technical_score, 1),
            sentiment_score=round(sentiment_score, 1),
            risk_score=round(risk_score, 1),
            total_score=round(total_score, 1),
            signal=signal,
            risk_reward_ratio=risk_metrics['ratio'],
            stop_loss=risk_metrics['stop_loss'],
            take_profit_1=risk_metrics['tp1'],
            take_profit_2=risk_metrics['tp2'],
            take_profit_3=risk_metrics['tp3'],
            reasoning=reasoning,
            timestamp=datetime.now()
        )
    
    def _calc_momentum_score(self, row: pd.Series, sparkline: list) -> float:
        """Score de momentum (0-100)"""
        score = 50  # Base neutre
        
        change_1h = float(row.get('change_1h', 0) or 0)
        change_24h = float(row.get('change_24h', 0) or 0)
        change_7d = float(row.get('change_7d', 0) or 0)
        
        # Momentum court terme (1h)
        if change_1h > 5:
            score += 20
        elif change_1h > 2:
            score += 10
        elif change_1h < -5:
            score -= 15
        elif change_1h < -2:
            score -= 8
        
        # Momentum moyen terme (24h)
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
        
        # Momentum long terme (7d) - moins de poids mais important
        if change_7d > 20:
            score += 15
        elif change_7d > 10:
            score += 10
        elif change_7d < -20:
            score -= 10
        
        # Momentum calculé sur sparkline
        if len(sparkline) >= 7:
            momentum = self.ta.calc_momentum(sparkline, 7)
            score += min(20, max(-20, momentum))
        
        return min(100, max(0, score))
    
    def _calc_volatility_score(self, row: pd.Series, sparkline: list) -> float:
        """Score de volatilité (0-100) - Volatilité modérée = meilleur score"""
        score = 50
        
        if len(sparkline) >= 7:
            volatility = self.ta.calc_volatility(sparkline)
            
            # Volatilité idéale entre 2-5% pour scalping
            if 2 <= volatility <= 5:
                score = 90  # Idéal
            elif 5 < volatility <= 10:
                score = 75  # Bon
            elif 1 <= volatility < 2:
                score = 60  # Trop calme
            elif 10 < volatility <= 20:
                score = 50  # Risqué mais tradable
            elif volatility > 20:
                score = 30  # Très risqué
            else:
                score = 40  # Trop calme
        
        return score
    
    def _calc_volume_score(self, row: pd.Series) -> float:
        """Score de volume (0-100)"""
        score = 50
        
        volume = float(row.get('volume_24h', 0) or 0)
        market_cap = float(row.get('market_cap', 0) or 0)
        
        # Ratio volume/market cap
        if market_cap > 0:
            vol_ratio = volume / market_cap
            
            if vol_ratio > 0.3:
                score = 95  # Volume explosif
            elif vol_ratio > 0.15:
                score = 85  # Très bon volume
            elif vol_ratio > 0.08:
                score = 70  # Bon volume
            elif vol_ratio > 0.03:
                score = 55  # Volume correct
            else:
                score = 35  # Volume faible
        
        # Bonus pour gros volumes absolus
        if volume > 1_000_000_000:  # >1B
            score = min(100, score + 10)
        elif volume > 100_000_000:  # >100M
            score = min(100, score + 5)
        
        return score
    
    def _calc_trend_score(self, row: pd.Series, sparkline: list) -> float:
        """Score de tendance (0-100)"""
        score = 50
        
        if len(sparkline) < 5:
            return score
        
        # Moving averages
        ma5 = sum(sparkline[-5:]) / 5
        ma10 = sum(sparkline[-10:]) / 10 if len(sparkline) >= 10 else ma5
        ma20 = sum(sparkline[-20:]) / 20 if len(sparkline) >= 20 else ma10
        
        current = sparkline[-1]
        
        # Prix au-dessus des moyennes mobiles = bullish
        if current > ma5 > ma10:
            score += 25
        elif current > ma5:
            score += 15
        elif current < ma5 < ma10:
            score -= 20
        
        # Golden cross / Death cross simplifié
        if len(sparkline) >= 20:
            if ma5 > ma10 > ma20:
                score += 15  # Tendance haussière confirmée
            elif ma5 < ma10 < ma20:
                score -= 15  # Tendance baissière
        
        # Détection de pattern
        pattern = self.ta.detect_pattern(sparkline)
        if pattern['signal'] == 'BUY':
            score += pattern['confidence'] * 20
        elif pattern['signal'] == 'SELL':
            score -= pattern['confidence'] * 15
        
        return min(100, max(0, score))
    
    def _calc_technical_score(self, sparkline: list) -> float:
        """Score technique basé sur RSI, MACD, Bollinger"""
        score = 50
        
        if len(sparkline) < 20:
            return score
        
        # RSI
        rsi = self.ta.calc_rsi(sparkline)
        if 30 <= rsi <= 40:
            score += 25  # Zone de survente, rebond probable
        elif 40 < rsi <= 60:
            score += 15  # Zone neutre saine
        elif 20 <= rsi < 30:
            score += 30  # Très survendu = opportunité
        elif rsi < 20:
            score += 20  # Extrême - attention
        elif 60 < rsi <= 70:
            score += 5  # Zone de surachat légère
        elif rsi > 70:
            score -= 15  # Surachat
        elif rsi > 80:
            score -= 25  # Très suracheté
        
        # MACD
        macd = self.ta.calc_macd(sparkline)
        if macd['histogram'] > 0 and macd['macd'] > macd['signal']:
            score += 15  # Signal bullish
        elif macd['histogram'] < 0 and macd['macd'] < macd['signal']:
            score -= 10  # Signal bearish
        
        # Bollinger Bands
        bb = self.ta.calc_bollinger_bands(sparkline)
        if bb['position'] < 0.2:
            score += 20  # Proche de la bande inférieure
        elif bb['position'] > 0.8:
            score -= 10  # Proche de la bande supérieure
        
        return min(100, max(0, score))
    
    def _calc_sentiment_score(self, news_sentiment: float, row: pd.Series) -> float:
        """Score de sentiment (0-100)"""
        # Base sur le sentiment des news (0-1)
        score = news_sentiment * 100
        
        # Ajustement par le comportement du marché
        change_24h = float(row.get('change_24h', 0) or 0)
        
        if change_24h > 5 and score < 50:
            score += 20  # Marché monte malgré sentiment négatif = fort
        elif change_24h < -5 and score > 70:
            score -= 20  # Marché baisse malgré sentiment positif = faible
        
        return min(100, max(0, score))
    
    def _calc_risk_score(self, row: pd.Series, sparkline: list) -> float:
        """Score de risque (0-100) - Plus haut = moins risqué"""
        score = 50
        
        market_cap = float(row.get('market_cap', 0) or 0)
        
        # Market cap = stabilité
        if market_cap > 100_000_000_000:  # >100B
            score += 30
        elif market_cap > 10_000_000_000:  # >10B
            score += 20
        elif market_cap > 1_000_000_000:  # >1B
            score += 10
        elif market_cap < 100_000_000:  # <100M
            score -= 15
        
        # Volatilité = risque
        if len(sparkline) >= 7:
            volatility = self.ta.calc_volatility(sparkline)
            if volatility > 30:
                score -= 30
            elif volatility > 20:
                score -= 20
            elif volatility > 10:
                score -= 10
            elif volatility < 3:
                score += 10
        
        # Drawdown récent
        if len(sparkline) >= 7:
            max_price = max(sparkline)
            current = sparkline[-1]
            drawdown = (max_price - current) / max_price * 100
            
            if drawdown > 30:
                score -= 20
            elif drawdown > 20:
                score -= 10
            elif drawdown < 5:
                score += 10
        
        return min(100, max(0, score))
    
    def _determine_signal(self, score: float) -> SignalType:
        """Détermine le signal basé sur le score"""
        thresholds = self.config['thresholds']
        
        if score >= thresholds['strong_buy']:
            return SignalType.STRONG_BUY
        elif score >= thresholds['buy']:
            return SignalType.BUY
        elif score >= thresholds['hold']:
            return SignalType.HOLD
        elif score >= thresholds['sell']:
            return SignalType.SELL
        else:
            return SignalType.STRONG_SELL
    
    def _calc_risk_reward(self, price: float, sparkline: list, score: float) -> dict:
        """Calcule les niveaux de stop loss et take profit"""
        
        if len(sparkline) < 7 or price <= 0:
            return {
                'ratio': 0,
                'stop_loss': price * 0.98,
                'tp1': price * 1.02,
                'tp2': price * 1.04,
                'tp3': price * 1.06,
            }
        
        # ATR simplifié pour le stop loss
        volatility = self.ta.calc_volatility(sparkline)
        atr_pct = max(1.5, min(5, volatility * 1.5))
        
        stop_loss = price * (1 - atr_pct / 100)
        
        # Take profits basés sur le score et la volatilité
        base_tp = atr_pct * (1 + score / 100)
        
        tp1 = price * (1 + base_tp / 100)
        tp2 = price * (1 + base_tp * 1.5 / 100)
        tp3 = price * (1 + base_tp * 2.5 / 100)
        
        # Risk/Reward ratio
        risk = price - stop_loss
        reward = tp1 - price
        ratio = reward / risk if risk > 0 else 0
        
        return {
            'ratio': round(ratio, 2),
            'stop_loss': round(stop_loss, 6),
            'tp1': round(tp1, 6),
            'tp2': round(tp2, 6),
            'tp3': round(tp3, 6),
        }
    
    def _generate_reasoning(self, momentum: float, volatility: float, 
                           volume: float, trend: float, technical: float,
                           sentiment: float, risk: float, sparkline: list) -> List[str]:
        """Génère une explication du score"""
        reasons = []
        
        if momentum >= 70:
            reasons.append("✅ Fort momentum positif")
        elif momentum <= 30:
            reasons.append("⚠️ Momentum négatif")
        
        if volatility >= 70:
            reasons.append("✅ Volatilité idéale pour scalping")
        elif volatility <= 30:
            reasons.append("⚠️ Volatilité excessive")
        
        if volume >= 70:
            reasons.append("✅ Volume élevé (liquidité)")
        elif volume <= 40:
            reasons.append("⚠️ Volume faible")
        
        if trend >= 70:
            reasons.append("✅ Tendance haussière confirmée")
        elif trend <= 30:
            reasons.append("⚠️ Tendance baissière")
        
        if technical >= 70:
            reasons.append("✅ Indicateurs techniques favorables")
        elif technical <= 30:
            reasons.append("⚠️ Indicateurs techniques défavorables")
        
        if len(sparkline) >= 14:
            rsi = TechnicalAnalysis.calc_rsi(sparkline)
            if rsi < 30:
                reasons.append(f"🔥 RSI en survente ({rsi:.0f})")
            elif rsi > 70:
                reasons.append(f"⚠️ RSI en surachat ({rsi:.0f})")
        
        if risk >= 70:
            reasons.append("✅ Risque maîtrisé")
        elif risk <= 30:
            reasons.append("⚠️ Risque élevé")
        
        return reasons if reasons else ["📊 Score neutre"]
    
    def batch_score(self, df: pd.DataFrame, 
                    news_sentiments: Dict[str, float] = None) -> List[OpportunityScore]:
        """Score en lot pour toutes les données"""
        scores = []
        news_sentiments = news_sentiments or {}
        
        for _, row in df.iterrows():
            ticker = row.get('ticker', '')
            sentiment = news_sentiments.get(ticker, 0.5)
            
            try:
                score = self.calculate_opportunity_score(row, sentiment)
                scores.append(score)
            except Exception as e:
                print(f"Erreur scoring {ticker}: {e}")
        
        # Tri par score décroissant
        scores.sort(key=lambda x: x.total_score, reverse=True)
        
        return scores
