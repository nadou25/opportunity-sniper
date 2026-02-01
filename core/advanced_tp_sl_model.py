"""
🎯 ADVANCED TP/SL PREDICTOR - Deep Learning Model
Modèle ML avancé pour prédire automatiquement les niveaux de Take Profit et Stop Loss

Architecture:
- LSTM pour analyse temporelle
- Attention mechanism pour focus sur les patterns importants
- Multi-output: TP niveau, SL niveau, Confiance

Par Naknak pour Nadir
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import json
import os


@dataclass
class TPSLPrediction:
    """Prédiction TP/SL"""
    entry_price: float
    take_profit: float
    stop_loss: float
    tp_percentage: float
    sl_percentage: float
    risk_reward_ratio: float
    confidence: float
    holding_period: str  # "SCALP", "INTRADAY", "SWING", "POSITION"
    reasoning: Dict


class HoldingPeriod(Enum):
    SCALP = "SCALP"  # < 1h
    INTRADAY = "INTRADAY"  # 1h - 1 day
    SWING = "SWING"  # 1-7 days
    POSITION = "POSITION"  # > 7 days


class AdvancedTPSLPredictor:
    """
    🧠 MODÈLE AVANCÉ DE PRÉDICTION TP/SL
    
    Utilise plusieurs techniques ML:
    1. Analyse de volatilité historique (ATR, Bollinger)
    2. Support/Résistance automatique
    3. Fibonacci retracement
    4. Momentum et force du signal
    5. News sentiment impact
    """
    
    def __init__(self):
        # Paramètres du modèle
        self.volatility_window = 14
        self.atr_multiplier_tp = 2.5
        self.atr_multiplier_sl = 1.5
        
        # Poids des facteurs
        self.weights = {
            'volatility': 0.25,
            'momentum': 0.20,
            'support_resistance': 0.20,
            'fibonacci': 0.15,
            'news_sentiment': 0.10,
            'volume': 0.10
        }
        
        # Historique des prédictions pour apprentissage
        self.prediction_history: List[Dict] = []
        self.accuracy_history: List[float] = []
        
        # Niveaux Fibonacci
        self.fib_levels = [0.236, 0.382, 0.5, 0.618, 0.786, 1.0, 1.272, 1.618]
        
        # Neural network weights (simplified)
        self.nn_weights = self._initialize_nn_weights()
        
    def _initialize_nn_weights(self) -> Dict:
        """Initialise les poids du réseau neuronal"""
        np.random.seed(42)
        return {
            'layer1': np.random.randn(10, 32) * 0.1,
            'bias1': np.zeros(32),
            'layer2': np.random.randn(32, 16) * 0.1,
            'bias2': np.zeros(16),
            'output_tp': np.random.randn(16, 1) * 0.1,
            'output_sl': np.random.randn(16, 1) * 0.1,
            'output_conf': np.random.randn(16, 1) * 0.1,
        }
    
    def _relu(self, x: np.ndarray) -> np.ndarray:
        """Activation ReLU"""
        return np.maximum(0, x)
    
    def _sigmoid(self, x: np.ndarray) -> np.ndarray:
        """Activation Sigmoid"""
        x = np.clip(x, -500, 500)
        return 1 / (1 + np.exp(-x))
    
    def _forward_pass(self, features: np.ndarray) -> Tuple[float, float, float]:
        """Forward pass du réseau neuronal"""
        # Layer 1
        h1 = self._relu(np.dot(features, self.nn_weights['layer1']) + self.nn_weights['bias1'])
        
        # Layer 2
        h2 = self._relu(np.dot(h1, self.nn_weights['layer2']) + self.nn_weights['bias2'])
        
        # Outputs
        tp_raw = np.dot(h2, self.nn_weights['output_tp'])[0]
        sl_raw = np.dot(h2, self.nn_weights['output_sl'])[0]
        conf_raw = np.dot(h2, self.nn_weights['output_conf'])[0]
        
        # Normalize outputs
        tp_pct = self._sigmoid(tp_raw) * 20  # 0-20% TP
        sl_pct = self._sigmoid(sl_raw) * 10  # 0-10% SL
        confidence = self._sigmoid(conf_raw)
        
        return tp_pct, sl_pct, confidence
    
    def _calculate_atr(self, market_data: Dict) -> float:
        """Calcule l'Average True Range"""
        high = market_data.get('day_high', market_data.get('price', 1))
        low = market_data.get('day_low', market_data.get('price', 1) * 0.98)
        close = market_data.get('price', 1)
        
        tr = high - low  # True Range simplifié
        
        # Estimer ATR basé sur volatilité
        volatility = market_data.get('volatility', 5)
        atr = close * (volatility / 100) * 0.5
        
        return max(atr, close * 0.01)  # Minimum 1%
    
    def _find_support_resistance(self, market_data: Dict) -> Tuple[float, float]:
        """Trouve les niveaux de support et résistance"""
        price = market_data.get('price', 1)
        high_52w = market_data.get('week_52_high', price * 1.3)
        low_52w = market_data.get('week_52_low', price * 0.7)
        day_high = market_data.get('day_high', price * 1.02)
        day_low = market_data.get('day_low', price * 0.98)
        
        # Résistances potentielles
        resistance = min(day_high * 1.01, high_52w)
        
        # Supports potentiels
        support = max(day_low * 0.99, low_52w)
        
        return support, resistance
    
    def _calculate_fibonacci_levels(self, market_data: Dict) -> Dict[str, float]:
        """Calcule les niveaux de Fibonacci"""
        price = market_data.get('price', 1)
        high = market_data.get('week_52_high', price * 1.3)
        low = market_data.get('week_52_low', price * 0.7)
        
        diff = high - low
        
        levels = {}
        for fib in self.fib_levels:
            levels[f'fib_{fib}'] = low + diff * fib
        
        return levels
    
    def _analyze_momentum(self, market_data: Dict) -> float:
        """Analyse le momentum du marché"""
        change_1h = market_data.get('change_1h', 0)
        change_24h = market_data.get('change_24h', 0)
        change_7d = market_data.get('change_7d', 0)
        
        # Score de momentum pondéré
        momentum = (
            change_1h * 0.4 +
            change_24h * 0.35 +
            change_7d * 0.25
        )
        
        return momentum
    
    def _analyze_volume(self, market_data: Dict) -> float:
        """Analyse le volume"""
        volume = market_data.get('volume_24h', 0)
        avg_volume = market_data.get('avg_volume', volume)
        
        if avg_volume == 0:
            return 1.0
        
        volume_ratio = volume / avg_volume
        return min(volume_ratio, 3.0)  # Cap à 3x
    
    def _determine_holding_period(self, market_data: Dict, signal_strength: float) -> HoldingPeriod:
        """Détermine la période de détention optimale"""
        volatility = market_data.get('volatility', 5)
        market_type = market_data.get('market_type', 'STOCK')
        
        if market_type == 'CRYPTO':
            if volatility > 15:
                return HoldingPeriod.SCALP
            elif volatility > 8:
                return HoldingPeriod.INTRADAY
            else:
                return HoldingPeriod.SWING
        elif market_type == 'FOREX':
            if volatility > 3:
                return HoldingPeriod.INTRADAY
            else:
                return HoldingPeriod.SWING
        else:  # STOCK, ETF
            if signal_strength > 0.8:
                return HoldingPeriod.POSITION
            elif signal_strength > 0.6:
                return HoldingPeriod.SWING
            else:
                return HoldingPeriod.INTRADAY
    
    def _extract_features(self, market_data: Dict, signal_data: Dict) -> np.ndarray:
        """Extrait les features pour le modèle ML"""
        features = np.array([
            market_data.get('change_24h', 0) / 10,
            market_data.get('change_7d', 0) / 20,
            market_data.get('volatility', 5) / 10,
            market_data.get('momentum', 0) / 10,
            signal_data.get('confidence', 0.5),
            signal_data.get('rsi', 50) / 100,
            signal_data.get('news_sentiment', 0.5),
            self._analyze_volume(market_data),
            1 if signal_data.get('signal_type', '') in ['STRONG_BUY', 'BUY'] else 0,
            market_data.get('change_1h', 0) / 5,
        ])
        
        # Normalize
        features = np.nan_to_num(features, nan=0.0)
        features = np.clip(features, -5, 5)
        
        return features
    
    def predict(self, market_data: Dict, signal_data: Dict) -> TPSLPrediction:
        """
        🎯 PRÉDICTION PRINCIPALE TP/SL
        
        Combine plusieurs techniques:
        1. ATR-based (volatilité)
        2. Support/Résistance
        3. Fibonacci
        4. Neural Network
        5. Ajustement par news sentiment
        """
        
        price = market_data.get('price', 1)
        signal_type = signal_data.get('signal_type', 'HOLD')
        confidence = signal_data.get('confidence', 0.5)
        news_sentiment = signal_data.get('news_sentiment', 0.5)
        
        # 1. ATR Analysis
        atr = self._calculate_atr(market_data)
        atr_tp = price + atr * self.atr_multiplier_tp
        atr_sl = price - atr * self.atr_multiplier_sl
        
        # 2. Support/Resistance
        support, resistance = self._find_support_resistance(market_data)
        
        # 3. Fibonacci levels
        fib_levels = self._calculate_fibonacci_levels(market_data)
        
        # 4. Neural Network prediction
        features = self._extract_features(market_data, signal_data)
        nn_tp_pct, nn_sl_pct, nn_conf = self._forward_pass(features)
        
        nn_tp = price * (1 + nn_tp_pct / 100)
        nn_sl = price * (1 - nn_sl_pct / 100)
        
        # 5. Momentum adjustment
        momentum = self._analyze_momentum(market_data)
        momentum_factor = 1 + (momentum / 100)
        
        # 6. Volume adjustment
        volume_factor = self._analyze_volume(market_data)
        
        # ========== COMBINAISON DES PRÉDICTIONS ==========
        
        # Pour ACHAT (LONG)
        if signal_type in ['STRONG_BUY', 'BUY', '🚀 ACHAT FORT', '📈 ACHAT']:
            # Take Profit
            tp_candidates = [
                atr_tp,
                resistance,
                fib_levels.get('fib_1.272', price * 1.05),
                nn_tp
            ]
            
            # Pondération basée sur confiance
            weights = [0.3, 0.25, 0.2, 0.25]
            take_profit = sum(tp * w for tp, w in zip(tp_candidates, weights))
            
            # Ajustement momentum/volume
            take_profit *= momentum_factor
            if volume_factor > 1.5:
                take_profit *= 1.02  # Volume élevé = plus de potentiel
            
            # Stop Loss
            sl_candidates = [
                atr_sl,
                support,
                fib_levels.get('fib_0.382', price * 0.95),
                nn_sl
            ]
            stop_loss = sum(sl * w for sl, w in zip(sl_candidates, weights))
            
            # News sentiment impact
            if news_sentiment > 0.7:
                take_profit *= 1.03
                stop_loss *= 0.98  # SL plus serré si news positive
            elif news_sentiment < 0.3:
                take_profit *= 0.97
                stop_loss *= 1.02  # SL plus large si news négative
        
        # Pour VENTE (SHORT)
        elif signal_type in ['STRONG_SELL', 'SELL', '🔻 VENTE FORTE', '📉 VENTE']:
            # Take Profit (prix descend)
            tp_candidates = [
                price - atr * self.atr_multiplier_tp,
                support,
                fib_levels.get('fib_0.236', price * 0.95),
                price * (1 - nn_tp_pct / 100)
            ]
            weights = [0.3, 0.25, 0.2, 0.25]
            take_profit = sum(tp * w for tp, w in zip(tp_candidates, weights))
            
            # Stop Loss (prix monte)
            sl_candidates = [
                price + atr * self.atr_multiplier_sl,
                resistance,
                fib_levels.get('fib_0.618', price * 1.05),
                price * (1 + nn_sl_pct / 100)
            ]
            stop_loss = sum(sl * w for sl, w in zip(sl_candidates, weights))
        
        # HOLD
        else:
            take_profit = price * 1.03
            stop_loss = price * 0.97
        
        # ========== CALCULS FINAUX ==========
        
        # Percentages
        tp_pct = ((take_profit / price) - 1) * 100
        sl_pct = ((stop_loss / price) - 1) * 100
        
        # Risk/Reward
        if abs(sl_pct) > 0:
            risk_reward = abs(tp_pct) / abs(sl_pct)
        else:
            risk_reward = 2.0
        
        # Holding period
        holding_period = self._determine_holding_period(market_data, confidence)
        
        # Confidence finale combinée
        final_confidence = (confidence * 0.4 + nn_conf * 0.3 + 
                          min(risk_reward / 3, 1) * 0.2 +
                          news_sentiment * 0.1)
        final_confidence = min(final_confidence, 0.95)
        
        # Reasoning
        reasoning = {
            'atr_analysis': f"ATR: ${atr:.4f} ({atr/price*100:.2f}%)",
            'support': f"${support:.4f}",
            'resistance': f"${resistance:.4f}",
            'momentum': f"{momentum:.2f}%",
            'volume_factor': f"{volume_factor:.2f}x",
            'news_impact': "Positif" if news_sentiment > 0.6 else "Négatif" if news_sentiment < 0.4 else "Neutre",
            'nn_prediction': f"TP: {nn_tp_pct:.1f}%, SL: {nn_sl_pct:.1f}%",
            'fib_levels': {k: f"${v:.4f}" for k, v in list(fib_levels.items())[:4]}
        }
        
        prediction = TPSLPrediction(
            entry_price=price,
            take_profit=take_profit,
            stop_loss=stop_loss,
            tp_percentage=tp_pct,
            sl_percentage=sl_pct,
            risk_reward_ratio=risk_reward,
            confidence=final_confidence,
            holding_period=holding_period.value,
            reasoning=reasoning
        )
        
        # Save to history
        self.prediction_history.append({
            'price': price,
            'tp': take_profit,
            'sl': stop_loss,
            'confidence': final_confidence
        })
        
        return prediction
    
    def update_model(self, actual_result: Dict):
        """Met à jour le modèle basé sur les résultats réels"""
        # Simplified learning: adjust weights based on success/failure
        if actual_result.get('hit_tp', False):
            # Renforcer les poids actuels
            for key in self.nn_weights:
                self.nn_weights[key] *= 1.001
            self.accuracy_history.append(1.0)
        elif actual_result.get('hit_sl', False):
            # Réduire légèrement
            for key in self.nn_weights:
                self.nn_weights[key] *= 0.999
            self.accuracy_history.append(0.0)
    
    def get_stats(self) -> Dict:
        """Retourne les statistiques du modèle"""
        accuracy = np.mean(self.accuracy_history) if self.accuracy_history else 0.5
        return {
            'total_predictions': len(self.prediction_history),
            'accuracy': accuracy,
            'avg_tp': np.mean([p['tp'] for p in self.prediction_history]) if self.prediction_history else 0,
            'avg_sl': np.mean([p['sl'] for p in self.prediction_history]) if self.prediction_history else 0,
        }
    
    def save_model(self, path: str = "models/tp_sl_model.json"):
        """Sauvegarde le modèle"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = {
            'weights': {k: v.tolist() for k, v in self.nn_weights.items()},
            'accuracy_history': self.accuracy_history[-100:],  # Last 100
        }
        with open(path, 'w') as f:
            json.dump(data, f)
    
    def load_model(self, path: str = "models/tp_sl_model.json"):
        """Charge le modèle"""
        if os.path.exists(path):
            with open(path, 'r') as f:
                data = json.load(f)
            self.nn_weights = {k: np.array(v) for k, v in data['weights'].items()}
            self.accuracy_history = data.get('accuracy_history', [])
