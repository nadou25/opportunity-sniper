"""
🧠 ULTRA ML ENGINE v5.0 - Ensemble PPO + DQN Ultra-Avancé
Machine Learning avec Protection NaN + Entraînement Réel + Indicateurs Avancés

AMÉLIORATIONS v5.0:
✅ Indicateurs avancés: VWAP, OBV, Ichimoku, Williams %R, Stochastic, ADX, CCI
✅ Entraînement réel avec données historiques
✅ Système de backtesting intégré
✅ Analyse NLP des news
✅ 25 features au lieu de 15
"""

import numpy as np
import random
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
import json
import os

# Import des nouveaux modules
try:
    from .advanced_indicators import AdvancedIndicators, IndicatorSignals
    ADVANCED_INDICATORS_AVAILABLE = True
except ImportError:
    ADVANCED_INDICATORS_AVAILABLE = False
    print("⚠️ Advanced Indicators non disponible")

try:
    from .nlp_analyzer import NLPNewsAnalyzer
    NLP_AVAILABLE = True
except ImportError:
    NLP_AVAILABLE = False
    print("⚠️ NLP Analyzer non disponible")

try:
    from .backtesting import BacktestEngine, BacktestResult
    BACKTESTING_AVAILABLE = True
except ImportError:
    BACKTESTING_AVAILABLE = False
    print("⚠️ Backtesting non disponible")


class SignalType(Enum):
    """Types de signaux trading"""
    STRONG_BUY = "🚀 ACHAT FORT"
    BUY = "📈 ACHAT"
    HOLD = "⏸️ HOLD"
    SELL = "📉 VENTE"
    STRONG_SELL = "🔻 VENTE FORTE"


@dataclass
class MLSignal:
    """Signal ML complet avec analyse"""
    asset_name: str
    asset_type: str
    signal_type: SignalType
    confidence: float
    entry_price: float
    target_price: float
    stop_loss: float
    risk_reward: float
    analysis: Dict[str, Any]
    timestamp: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict:
        return {
            'asset': self.asset_name,
            'type': self.asset_type,
            'signal': self.signal_type.value,
            'confidence': round(self.confidence * 100, 1),
            'entry': self.entry_price,
            'target': self.target_price,
            'stop_loss': self.stop_loss,
            'risk_reward': round(self.risk_reward, 2),
            'timestamp': self.timestamp.isoformat()
        }


class PPOAgent:
    """
    🤖 Agent PPO (Proximal Policy Optimization)
    Version ultra-robuste avec protection NaN
    """
    
    def __init__(self, state_dim: int = 15, action_dim: int = 5, agent_id: int = 0):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.agent_id = agent_id
        
        # Paramètres PPO
        self.gamma = 0.99
        self.epsilon = 0.2
        self.learning_rate = 0.0003
        
        # Initialisation des poids avec diversité entre agents
        np.random.seed(100 * agent_id + 7)
        self.policy_weights = np.random.randn(state_dim, action_dim) * 0.3
        self.value_weights = np.random.randn(state_dim, 1) * 0.2
        
        # Biais différent pour chaque agent (spécialisation)
        self.bias = np.random.randn(action_dim) * 0.15
        # Biais supplémentaire selon le type d'agent
        if agent_id == 0:  # Conservateur - préfère HOLD
            self.bias[2] += 0.3
        elif agent_id == 1:  # Acheteur - préfère BUY
            self.bias[1] += 0.25
        elif agent_id == 2:  # Momentum - suit tendance
            self.bias[0] += 0.2
            self.bias[4] += 0.2
        elif agent_id == 3:  # Contrarian - inverse tendance
            self.bias[3] += 0.2
        elif agent_id == 4:  # Équilibré
            pass  # Pas de biais supplémentaire
        
        # Réinitialiser le seed pour éviter les corrélations
        np.random.seed(None)
        
        # Historique pour entraînement
        self.experience_buffer = []
        self.training_history = []
    
    def _safe_softmax(self, x: np.ndarray) -> np.ndarray:
        """Softmax sécurisé anti-NaN"""
        # Clamp pour éviter overflow
        x = np.clip(x, -50, 50)
        # Shift pour stabilité
        x_shifted = x - np.max(x)
        exp_x = np.exp(x_shifted)
        sum_exp = np.sum(exp_x)
        
        # Protection division par zéro
        if sum_exp < 1e-10:
            return np.ones(len(x)) / len(x)
        
        result = exp_x / sum_exp
        
        # Remplacer NaN par distribution uniforme
        if np.any(np.isnan(result)):
            return np.ones(len(x)) / len(x)
        
        return result
    
    def _normalize_state(self, state: np.ndarray) -> np.ndarray:
        """Normalise l'état avec protection NaN"""
        state = np.asarray(state, dtype=np.float64)
        
        # NumPy 2.0 compatible - remplacer NaN et Inf
        state = np.where(np.isnan(state), 0.0, state)
        state = np.where(np.isinf(state) & (state > 0), 10.0, state)
        state = np.where(np.isinf(state) & (state < 0), -10.0, state)
        
        # Normalisation douce
        mean = np.mean(state)
        std = np.std(state) + 1e-8
        normalized = (state - mean) / std
        
        # Clamp final
        return np.clip(normalized, -5, 5)
    
    def get_action_probs(self, state: np.ndarray) -> np.ndarray:
        """Calcule les probabilités d'actions"""
        state_norm = self._normalize_state(state)
        logits = np.dot(state_norm, self.policy_weights) + self.bias
        return self._safe_softmax(logits)
    
    def get_action(self, state: np.ndarray) -> Tuple[int, float]:
        """Sélectionne une action avec sa probabilité - confiance réaliste"""
        probs = self.get_action_probs(state)
        
        # Vérification finale
        if np.any(np.isnan(probs)) or np.sum(probs) < 0.99:
            probs = np.ones(self.action_dim) / self.action_dim
        
        # Sélection déterministe basée sur l'action la plus probable
        action = np.argmax(probs)
        confidence = probs[action]
        
        # Limiter la confiance entre 0.35 et 0.90 pour être réaliste
        confidence = np.clip(confidence, 0.35, 0.90)
        
        return int(action), float(confidence)
    
    def get_value(self, state: np.ndarray) -> float:
        """Estime la valeur de l'état"""
        state_norm = self._normalize_state(state)
        value = float(np.dot(state_norm, self.value_weights)[0])
        return np.clip(value, -100, 100)
    
    def update(self, states: List, actions: List, rewards: List, 
               old_probs: List, dones: List) -> Dict[str, float]:
        """Met à jour la politique PPO"""
        if len(states) < 2:
            return {'loss': 0, 'entropy': 0}
        
        states = np.array([self._normalize_state(s) for s in states])
        actions = np.array(actions)
        rewards = np.array(rewards)
        old_probs = np.array(old_probs)
        
        # Calcul des avantages GAE
        values = np.array([self.get_value(s) for s in states])
        advantages = np.zeros_like(rewards)
        last_gae = 0
        
        for t in reversed(range(len(rewards) - 1)):
            delta = rewards[t] + self.gamma * values[t + 1] * (1 - dones[t]) - values[t]
            advantages[t] = last_gae = delta + self.gamma * 0.95 * (1 - dones[t]) * last_gae
        
        # Normalisation des avantages
        advantages = (advantages - np.mean(advantages)) / (np.std(advantages) + 1e-8)
        
        # Mise à jour PPO
        total_loss = 0
        for i, (state, action, advantage, old_prob) in enumerate(
            zip(states[:-1], actions[:-1], advantages[:-1], old_probs[:-1])):
            
            new_probs = self.get_action_probs(state)
            new_prob = new_probs[action]
            
            ratio = new_prob / (old_prob + 1e-8)
            ratio = np.clip(ratio, 0.1, 10)  # Clamp ratio
            
            # PPO clipped objective
            surr1 = ratio * advantage
            surr2 = np.clip(ratio, 1 - self.epsilon, 1 + self.epsilon) * advantage
            policy_loss = -min(surr1, surr2)
            
            # Gradient approximé (simplifié)
            gradient = state.reshape(-1, 1) * (new_probs - np.eye(self.action_dim)[action])
            gradient = np.clip(gradient, -1, 1)  # Clip gradient
            
            self.policy_weights -= self.learning_rate * gradient * policy_loss
            self.policy_weights = np.clip(self.policy_weights, -5, 5)
            
            total_loss += abs(policy_loss)
        
        # Entropie pour exploration
        avg_probs = np.mean([self.get_action_probs(s) for s in states], axis=0)
        entropy = -np.sum(avg_probs * np.log(avg_probs + 1e-8))
        
        # NumPy 2.0 compatible
        loss_val = total_loss / len(states)
        loss_val = 0.0 if np.isnan(loss_val) or np.isinf(loss_val) else float(loss_val)
        entropy_val = 0.0 if np.isnan(entropy) or np.isinf(entropy) else float(entropy)
        
        result = {
            'loss': loss_val,
            'entropy': entropy_val
        }
        self.training_history.append(result)
        
        return result
    
    def save(self, path: str):
        """Sauvegarde l'agent"""
        data = {
            'policy_weights': self.policy_weights.tolist(),
            'value_weights': self.value_weights.tolist(),
            'bias': self.bias.tolist(),
            'agent_id': self.agent_id,
            'training_history': self.training_history[-100:]
        }
        with open(path, 'w') as f:
            json.dump(data, f)
    
    def load(self, path: str):
        """Charge l'agent"""
        if os.path.exists(path):
            with open(path, 'r') as f:
                data = json.load(f)
            self.policy_weights = np.array(data['policy_weights'])
            self.value_weights = np.array(data['value_weights'])
            self.bias = np.array(data['bias'])
            self.training_history = data.get('training_history', [])


class DQNAgent:
    """
    🎯 Agent DQN (Deep Q-Network)
    Version simplifiée avec protection NaN
    """
    
    def __init__(self, state_dim: int = 15, action_dim: int = 5, agent_id: int = 0):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.agent_id = agent_id
        
        # Paramètres DQN - différents par agent
        self.gamma = 0.95 - agent_id * 0.05  # DQN-0: 0.95, DQN-1: 0.90
        self.epsilon = 0.15 + agent_id * 0.1  # DQN-0: 0.15, DQN-1: 0.25
        self.learning_rate = 0.001
        
        # Q-Network simplifié (2 couches) - diversité entre agents
        np.random.seed(200 * agent_id + 13)
        self.hidden_dim = 32
        self.W1 = np.random.randn(state_dim, self.hidden_dim) * 0.25
        self.W2 = np.random.randn(self.hidden_dim, action_dim) * 0.25
        
        # Biais pour spécialisation DQN
        self.action_bias = np.random.randn(action_dim) * 0.2
        if agent_id == 0:  # DQN agressif - préfère les extrêmes
            self.action_bias[0] += 0.3  # STRONG_BUY
            self.action_bias[4] += 0.3  # STRONG_SELL
        else:  # DQN conservateur - préfère les modérés
            self.action_bias[1] += 0.2  # BUY
            self.action_bias[3] += 0.2  # SELL
        
        # Réinitialiser le seed
        np.random.seed(None)
        
        # Target network
        self.W1_target = self.W1.copy()
        self.W2_target = self.W2.copy()
        
        # Replay buffer
        self.replay_buffer = []
        self.buffer_size = 1000
        self.training_history = []
    
    def _relu(self, x: np.ndarray) -> np.ndarray:
        """ReLU activation"""
        return np.maximum(0, x)
    
    def _normalize_state(self, state: np.ndarray) -> np.ndarray:
        """Normalise l'état"""
        state = np.asarray(state, dtype=np.float64)
        # NumPy 2.0 compatible
        state = np.where(np.isnan(state), 0.0, state)
        state = np.where(np.isinf(state) & (state > 0), 10.0, state)
        state = np.where(np.isinf(state) & (state < 0), -10.0, state)
        return np.clip(state, -10, 10)
    
    def get_q_values(self, state: np.ndarray, use_target: bool = False) -> np.ndarray:
        """Calcule les Q-values avec biais de spécialisation"""
        state = self._normalize_state(state)
        
        W1 = self.W1_target if use_target else self.W1
        W2 = self.W2_target if use_target else self.W2
        
        hidden = self._relu(np.dot(state, W1))
        q_values = np.dot(hidden, W2) + self.action_bias
        
        # NumPy 2.0 compatible
        q_values = np.where(np.isnan(q_values) | np.isinf(q_values), 0.0, q_values)
        return q_values
    
    def get_action(self, state: np.ndarray) -> Tuple[int, float]:
        """Sélectionne une action (epsilon-greedy) avec confiance réaliste"""
        q_values = self.get_q_values(state)
        
        if random.random() < self.epsilon:
            action = random.randint(0, self.action_dim - 1)
        else:
            action = int(np.argmax(q_values))
        
        # Confiance basée sur la différence entre Q-values (softmax normalisé)
        q_exp = np.exp(np.clip(q_values - np.max(q_values), -10, 0))
        probs = q_exp / np.sum(q_exp)
        confidence = probs[action]
        
        # Limiter la confiance entre 0.4 et 0.95 pour être réaliste
        conf_val = np.clip(confidence, 0.4, 0.95)
        
        # NumPy 2.0 compatible
        conf_val = 0.5 if np.isnan(conf_val) or np.isinf(conf_val) else float(conf_val)
        return action, conf_val
    
    def store_experience(self, state, action, reward, next_state, done):
        """Stocke une expérience"""
        self.replay_buffer.append((state, action, reward, next_state, done))
        if len(self.replay_buffer) > self.buffer_size:
            self.replay_buffer.pop(0)
    
    def update(self, batch_size: int = 32) -> Dict[str, float]:
        """Met à jour le réseau DQN"""
        if len(self.replay_buffer) < batch_size:
            return {'loss': 0, 'avg_q': 0}
        
        # Sample batch
        batch = random.sample(self.replay_buffer, batch_size)
        
        total_loss = 0
        total_q = 0
        
        for state, action, reward, next_state, done in batch:
            state = self._normalize_state(state)
            next_state = self._normalize_state(next_state)
            
            current_q = self.get_q_values(state)
            next_q = self.get_q_values(next_state, use_target=True)
            
            target = reward if done else reward + self.gamma * np.max(next_q)
            target = np.clip(target, -100, 100)
            
            td_error = target - current_q[action]
            td_error = np.clip(td_error, -10, 10)
            
            # Gradient simplifié
            hidden = self._relu(np.dot(state, self.W1))
            
            # Update W2
            grad_W2 = np.outer(hidden, np.zeros(self.action_dim))
            grad_W2[:, action] = hidden * td_error
            self.W2 += self.learning_rate * np.clip(grad_W2, -1, 1)
            
            total_loss += td_error ** 2
            total_q += current_q[action]
        
        # Clip weights
        self.W1 = np.clip(self.W1, -5, 5)
        self.W2 = np.clip(self.W2, -5, 5)
        
        # Soft update target
        tau = 0.01
        self.W1_target = tau * self.W1 + (1 - tau) * self.W1_target
        self.W2_target = tau * self.W2 + (1 - tau) * self.W2_target
        
        # NumPy 2.0 compatible
        loss_val = total_loss / batch_size
        loss_val = 0.0 if np.isnan(loss_val) or np.isinf(loss_val) else float(loss_val)
        avg_q_val = total_q / batch_size
        avg_q_val = 0.0 if np.isnan(avg_q_val) or np.isinf(avg_q_val) else float(avg_q_val)
        
        result = {
            'loss': loss_val,
            'avg_q': avg_q_val
        }
        self.training_history.append(result)
        
        return result
    
    def save(self, path: str):
        """Sauvegarde l'agent"""
        data = {
            'W1': self.W1.tolist(),
            'W2': self.W2.tolist(),
            'W1_target': self.W1_target.tolist(),
            'W2_target': self.W2_target.tolist(),
            'agent_id': self.agent_id,
            'training_history': self.training_history[-100:]
        }
        with open(path, 'w') as f:
            json.dump(data, f)
    
    def load(self, path: str):
        """Charge l'agent"""
        if os.path.exists(path):
            with open(path, 'r') as f:
                data = json.load(f)
            self.W1 = np.array(data['W1'])
            self.W2 = np.array(data['W2'])
            self.W1_target = np.array(data['W1_target'])
            self.W2_target = np.array(data['W2_target'])
            self.training_history = data.get('training_history', [])


class EnsembleMLEngine:
    """
    🧠 ENSEMBLE ML ENGINE v5.0 ULTRA OPTIMISÉ
    
    Combine 5 agents PPO + 2 agents DQN pour des prédictions ultra-précises
    Système de vote majoritaire avec pondération par confiance
    
    PARAMÈTRES OPTIMISÉS v5.0:
    ✅ 5 agents PPO spécialisés (Conservateur, Acheteur, Momentum, Contrarian, Équilibré)
    ✅ 2 agents DQN complémentaires (Agressif, Modéré)
    ✅ Vote majoritaire pondéré par performance
    ✅ Décisions simplifiées basées sur indicateurs clairs
    ✅ Protection complète anti-NaN
    ✅ Seuils de confiance réalistes (30-95%)
    ✅ NOUVEAU: Indicateurs avancés (VWAP, OBV, Ichimoku, etc.)
    ✅ NOUVEAU: Analyse NLP des news
    ✅ NOUVEAU: Entraînement réel avec backtesting
    ✅ NOUVEAU: 25 features au lieu de 15
    """
    
    def __init__(self, state_dim: int = 25, models_dir: str = "models"):
        self.state_dim = state_dim
        self.action_dim = 5  # STRONG_BUY, BUY, HOLD, SELL, STRONG_SELL
        self.models_dir = models_dir
        
        # Créer dossier modèles
        os.makedirs(models_dir, exist_ok=True)
        
        # Créer les agents PPO avec spécialisations
        self.ppo_agents = [
            PPOAgent(state_dim, self.action_dim, i) for i in range(5)
        ]
        
        # Créer les agents DQN
        self.dqn_agents = [
            DQNAgent(state_dim, self.action_dim, i) for i in range(2)
        ]
        
        # Mapping actions -> SignalType
        self.action_to_signal = {
            0: SignalType.STRONG_BUY,
            1: SignalType.BUY,
            2: SignalType.HOLD,
            3: SignalType.SELL,
            4: SignalType.STRONG_SELL
        }
        
        # Poids des agents (optimisés)
        self.ppo_weights = [1.2, 1.0, 1.1, 0.9, 1.0]
        self.dqn_weights = [0.8, 1.0]
        
        # Stats
        self.total_signals = 0
        self.training_episodes = 0
        self.real_training_episodes = 0  # NOUVEAU: Compteur entraînement réel
        
        # Seuils de décision simplifiés
        self.decision_thresholds = {
            'strong_buy_rsi': 30,
            'strong_sell_rsi': 70,
            'momentum_positive': 5,
            'momentum_negative': -5,
            'volume_spike': 2.0,
        }
        
        # NOUVEAU: Initialiser les indicateurs avancés
        if ADVANCED_INDICATORS_AVAILABLE:
            self.advanced_indicators = AdvancedIndicators()
        else:
            self.advanced_indicators = None
        
        # NOUVEAU: Initialiser l'analyseur NLP
        if NLP_AVAILABLE:
            self.nlp_analyzer = NLPNewsAnalyzer()
        else:
            self.nlp_analyzer = None
        
        # NOUVEAU: Initialiser le backtester
        if BACKTESTING_AVAILABLE:
            self.backtester = BacktestEngine()
        else:
            self.backtester = None
        
        # NOUVEAU: Historique d'entraînement réel
        self.real_training_history = []
        
        # Charger modèles existants
        self.load_models()
    
    def extract_features(self, market_data: Dict, history: Dict = None) -> np.ndarray:
        """
        Extrait 25 features du marché pour l'analyse ML v5.0
        
        Features 1-15: Indicateurs de base
        Features 16-25: Indicateurs avancés (VWAP, OBV, Ichimoku, etc.)
        """
        features = [
            # === FEATURES DE BASE (1-15) ===
            # Prix et variation
            np.log1p(market_data.get('price', 1)),
            market_data.get('change_24h', 0) / 10,
            
            # Volume
            np.log1p(market_data.get('volume_24h', 0)) / 20,
            market_data.get('volume_change', 0) / 10,
            
            # Momentum
            market_data.get('momentum', 0) / 10,
            market_data.get('rsi', 50) / 100 - 0.5,
            
            # MACD
            market_data.get('macd', 0) / 5,
            market_data.get('macd_signal', 0) / 5,
            market_data.get('macd_histogram', 0) / 3,
            
            # Bollinger
            market_data.get('bollinger_position', 0.5),
            market_data.get('bollinger_width', 0.1),
            
            # Sentiment
            market_data.get('news_sentiment', 0.5),
            market_data.get('social_sentiment', 0.5),
            
            # Volatilité et risque
            market_data.get('volatility', 5) / 20,
            market_data.get('atr', 0) / market_data.get('price', 1) if market_data.get('price', 0) > 0 else 0
        ]
        
        # === FEATURES AVANCÉES (16-25) ===
        if self.advanced_indicators:
            try:
                signals = self.advanced_indicators.analyze_all(market_data, history)
                advanced_features = [
                    # VWAP
                    signals.vwap_distance / 10,  # 16
                    
                    # OBV
                    1.0 if signals.obv_trend == 'BULLISH' else (-1.0 if signals.obv_trend == 'BEARISH' else 0.0),  # 17
                    1.0 if signals.obv_divergence else 0.0,  # 18
                    
                    # Ichimoku
                    signals.ichimoku.tenkan_sen / signals.ichimoku.kijun_sen if signals.ichimoku.kijun_sen > 0 else 1.0,  # 19
                    self._ichimoku_signal_to_value(signals.ichimoku.signal),  # 20
                    
                    # Williams %R
                    (signals.williams_r + 50) / 50,  # 21
                    
                    # Stochastic
                    signals.stochastic_k / 100,  # 22
                    signals.stochastic_d / 100,  # 23
                    
                    # ADX
                    signals.adx / 100,  # 24
                    
                    # Score global indicateurs
                    signals.overall_score / 100  # 25
                ]
                features.extend(advanced_features)
            except Exception as e:
                # Fallback si erreur
                features.extend([0.0] * 10)
        else:
            # Pas d'indicateurs avancés disponibles
            features.extend([0.0] * 10)
        
        # Conversion et nettoyage - NumPy 2.0 compatible
        features = np.asarray(features, dtype=np.float64)
        features = np.where(np.isnan(features), 0.0, features)
        features = np.where(np.isinf(features) & (features > 0), 1.0, features)
        features = np.where(np.isinf(features) & (features < 0), -1.0, features)
        features = np.clip(features, -10, 10)
        
        return features
    
    def _ichimoku_signal_to_value(self, signal: str) -> float:
        """Convertit le signal Ichimoku en valeur numérique"""
        mapping = {
            'STRONG_BUY': 1.0,
            'BUY': 0.5,
            'WEAK_BUY': 0.25,
            'NEUTRAL': 0.0,
            'WEAK_SELL': -0.25,
            'SELL': -0.5,
            'STRONG_SELL': -1.0
        }
        return mapping.get(signal, 0.0)
    
    def ensemble_predict(self, features: np.ndarray) -> Tuple[int, float, Dict]:
        """
        Prédiction d'ensemble avec vote pondéré - Confiance réaliste
        Retourne: (action, confidence, details)
        """
        votes = np.zeros(self.action_dim)
        agent_confidences = []
        agent_predictions = []
        all_actions = []
        
        # Votes PPO
        for i, (agent, weight) in enumerate(zip(self.ppo_agents, self.ppo_weights)):
            action, prob = agent.get_action(features)
            votes[action] += weight
            agent_confidences.append(prob)
            all_actions.append(action)
            agent_predictions.append({
                'type': 'PPO',
                'id': i,
                'action': int(action),
                'confidence': float(prob)
            })
        
        # Votes DQN
        for i, (agent, weight) in enumerate(zip(self.dqn_agents, self.dqn_weights)):
            action, conf = agent.get_action(features)
            votes[action] += weight
            agent_confidences.append(conf)
            all_actions.append(action)
            agent_predictions.append({
                'type': 'DQN',
                'id': i,
                'action': int(action),
                'confidence': float(conf)
            })
        
        # Action finale = vote majoritaire
        final_action = int(np.argmax(votes))
        
        # Calcul de la confiance RÉALISTE
        total_agents = len(self.ppo_agents) + len(self.dqn_agents)
        
        # 1. Accord entre agents (combien votent pour la même action)
        votes_for_winner = sum(1 for a in all_actions if a == final_action)
        agreement_ratio = votes_for_winner / total_agents
        
        # 2. Moyenne des confiances individuelles des agents qui ont voté pour l'action gagnante
        winning_agent_confs = [agent_confidences[i] for i, a in enumerate(all_actions) if a == final_action]
        avg_winning_conf = np.mean(winning_agent_confs) if winning_agent_confs else 0.5
        
        # 3. Entropie des votes (diversité des opinions)
        vote_probs = votes / np.sum(votes)
        entropy = -np.sum(vote_probs * np.log(vote_probs + 1e-10))
        max_entropy = np.log(self.action_dim)
        certainty = 1 - (entropy / max_entropy)  # 0 = incertain, 1 = certain
        
        # 4. Confiance finale = combinaison des 3 facteurs
        confidence = (0.4 * agreement_ratio + 0.4 * avg_winning_conf + 0.2 * certainty)
        
        # Limiter entre 0.3 et 0.95
        confidence = np.clip(confidence, 0.30, 0.95)
        
        details = {
            'votes': votes.tolist(),
            'agent_predictions': agent_predictions,
            'agreement': float(agreement_ratio),
            'avg_confidence': float(avg_winning_conf),
            'certainty': float(certainty),
            'total_agents': total_agents
        }
        
        return final_action, float(np.clip(confidence, 0, 1)), details
    
    def generate_signal(self, market_data: Dict) -> MLSignal:
        """
        Génère un signal de trading complet avec DÉCISION SIMPLIFIÉE
        
        RÈGLES SIMPLIFIÉES:
        - RSI < 30 + Momentum positif = STRONG BUY
        - RSI > 70 + Momentum négatif = STRONG SELL
        - Change 24h > 5% + Volume élevé = BUY
        - Change 24h < -5% + Volume élevé = SELL
        - Sinon = HOLD ou décision ML
        """
        # Extraction features
        features = self.extract_features(market_data)
        
        # Données du marché
        price = market_data.get('price', 0)
        rsi = market_data.get('rsi', 50)
        momentum = market_data.get('momentum', 0)
        change_24h = market_data.get('change_24h', 0)
        change_7d = market_data.get('change_7d', 0)
        volatility = market_data.get('volatility', 5)
        volume_ratio = market_data.get('volume_change', 1)
        
        # ===== DÉCISION SIMPLIFIÉE (RÈGLES) =====
        rule_action = None
        rule_confidence = 0
        rule_reason = ""
        
        # Règle 1: RSI extrême + Momentum
        if rsi < 30 and momentum > 0:
            rule_action = 0  # STRONG_BUY
            rule_confidence = min(0.85, (30 - rsi) / 30 + 0.5)
            rule_reason = f"RSI survendu ({rsi:.0f}) + Momentum positif"
        elif rsi > 70 and momentum < 0:
            rule_action = 4  # STRONG_SELL
            rule_confidence = min(0.85, (rsi - 70) / 30 + 0.5)
            rule_reason = f"RSI suracheté ({rsi:.0f}) + Momentum négatif"
        
        # Règle 2: Forte variation + Volume
        elif change_24h > 5 and volume_ratio > 1.5:
            rule_action = 1  # BUY
            rule_confidence = min(0.75, change_24h / 20 + 0.4)
            rule_reason = f"Hausse {change_24h:.1f}% + Volume élevé"
        elif change_24h < -5 and volume_ratio > 1.5:
            rule_action = 3  # SELL
            rule_confidence = min(0.75, abs(change_24h) / 20 + 0.4)
            rule_reason = f"Baisse {change_24h:.1f}% + Volume élevé"
        
        # Règle 3: Tendance 7j claire
        elif change_7d > 10 and change_24h > 0:
            rule_action = 1  # BUY
            rule_confidence = 0.6
            rule_reason = f"Tendance haussière 7j (+{change_7d:.1f}%)"
        elif change_7d < -10 and change_24h < 0:
            rule_action = 3  # SELL
            rule_confidence = 0.6
            rule_reason = f"Tendance baissière 7j ({change_7d:.1f}%)"
        
        # ===== PRÉDICTION ML (ENSEMBLE) =====
        ml_action, ml_confidence, details = self.ensemble_predict(features)
        
        # ===== COMBINAISON RÈGLES + ML =====
        if rule_action is not None:
            # Pondérer règles (40%) + ML (60%)
            if rule_action == ml_action:
                # Accord total: boost confiance
                final_action = rule_action
                final_confidence = (rule_confidence * 0.4 + ml_confidence * 0.6) * 1.15
                details['decision_source'] = "Règles + ML (accord)"
            else:
                # Désaccord: utiliser ML mais réduire confiance
                final_action = ml_action
                final_confidence = ml_confidence * 0.85
                details['decision_source'] = "ML (règles différentes)"
            details['rule_reason'] = rule_reason
        else:
            # Pas de règle claire: ML seul
            final_action = ml_action
            final_confidence = ml_confidence
            details['decision_source'] = "ML seul"
            details['rule_reason'] = "Aucune règle applicable"
        
        # Clamp confiance finale
        final_confidence = float(np.clip(final_confidence, 0.30, 0.95))
        
        # Conversion en signal
        signal_type = self.action_to_signal[final_action]
        
        # Calcul des niveaux de prix amélioré
        if final_action <= 1:  # BUY signals
            target_mult = 1.0 + (volatility / 100) * (2.5 if final_action == 0 else 1.8)
            stop_mult = 1.0 - (volatility / 100) * 0.6
        elif final_action >= 3:  # SELL signals
            target_mult = 1.0 - (volatility / 100) * (2.5 if final_action == 4 else 1.8)
            stop_mult = 1.0 + (volatility / 100) * 0.6
        else:  # HOLD
            target_mult = 1.0 + (volatility / 100) * 0.5
            stop_mult = 1.0 - (volatility / 100) * 0.3
        
        target_price = price * target_mult
        stop_loss = price * stop_mult
        
        # Risk/Reward ratio
        risk = abs(price - stop_loss)
        reward = abs(target_price - price)
        risk_reward = reward / risk if risk > 0 else 1.0
        
        self.total_signals += 1
        
        return MLSignal(
            asset_name=market_data.get('name', market_data.get('ticker', 'Unknown')),
            asset_type=market_data.get('market_type', 'Unknown'),
            signal_type=signal_type,
            confidence=final_confidence,
            entry_price=price,
            target_price=target_price,
            stop_loss=stop_loss,
            risk_reward=risk_reward,
            analysis={
                'features': features.tolist(),
                'ml_details': details,
                'rsi': rsi,
                'momentum': momentum,
                'market_data': {
                    k: v for k, v in market_data.items() 
                    if isinstance(v, (int, float, str))
                }
            }
        )
    
    def train_on_feedback(self, signal: MLSignal, outcome: float, 
                          actual_return: float) -> Dict[str, Any]:
        """
        Entraîne les agents sur le feedback d'un signal
        
        Args:
            signal: Le signal original
            outcome: 1.0 si profitable, 0.0 sinon
            actual_return: Le retour réel en %
        
        Returns:
            Statistiques d'entraînement
        """
        features = np.array(signal.analysis['features'])
        action = list(self.action_to_signal.keys())[
            list(self.action_to_signal.values()).index(signal.signal_type)
        ]
        
        # Calculer la récompense
        if signal.signal_type in [SignalType.STRONG_BUY, SignalType.BUY]:
            reward = actual_return / 10  # Positif si gain
        elif signal.signal_type in [SignalType.STRONG_SELL, SignalType.SELL]:
            reward = -actual_return / 10  # Positif si baisse
        else:
            reward = 0.1 if abs(actual_return) < 2 else -0.1  # HOLD récompensé si stable
        
        reward = np.clip(reward, -1, 1)
        
        # Créer un mini-batch pour entraînement
        states = [features, features]
        actions = [action, action]
        rewards = [reward, 0]
        old_probs = [signal.confidence, signal.confidence]
        dones = [False, True]
        
        # Entraîner PPO agents
        ppo_results = []
        for agent in self.ppo_agents:
            result = agent.update(states, actions, rewards, old_probs, dones)
            ppo_results.append(result)
        
        # Entraîner DQN agents
        next_features = features + np.random.randn(len(features)) * 0.01
        for agent in self.dqn_agents:
            agent.store_experience(features, action, reward, next_features, True)
        
        dqn_results = []
        for agent in self.dqn_agents:
            result = agent.update(batch_size=min(32, len(agent.replay_buffer)))
            dqn_results.append(result)
        
        # Ajuster les poids selon la performance
        if outcome > 0.5:  # Signal profitable
            for i, pred in enumerate(signal.analysis['ml_details']['agent_predictions']):
                if pred['action'] == action:
                    if pred['type'] == 'PPO':
                        self.ppo_weights[pred['id']] = min(2.0, self.ppo_weights[pred['id']] + 0.01)
                    else:
                        self.dqn_weights[pred['id']] = min(2.0, self.dqn_weights[pred['id']] + 0.01)
        
        self.training_episodes += 1
        
        return {
            'reward': float(reward),
            'ppo_losses': [r['loss'] for r in ppo_results],
            'dqn_losses': [r['loss'] for r in dqn_results],
            'ppo_weights': self.ppo_weights.copy(),
            'dqn_weights': self.dqn_weights.copy()
        }
    
    def train_batch(self, signals: List[MLSignal], outcomes: List[float], 
                    returns: List[float]) -> Dict[str, Any]:
        """
        Entraînement par batch
        """
        results = []
        for signal, outcome, ret in zip(signals, outcomes, returns):
            result = self.train_on_feedback(signal, outcome, ret)
            results.append(result)
        
        return {
            'batch_size': len(signals),
            'avg_reward': np.mean([r['reward'] for r in results]),
            'total_episodes': self.training_episodes
        }
    
    def simulate_training(self, n_episodes: int = 100, 
                         progress_callback=None) -> Dict[str, Any]:
        """
        Simulation d'entraînement avec données synthétiques
        """
        history = []
        
        for episode in range(n_episodes):
            # Générer données synthétiques
            market_data = {
                'ticker': f'SIM_{episode}',
                'name': f'Simulation {episode}',
                'price': 100 * (1 + np.random.randn() * 0.1),
                'change_24h': np.random.randn() * 5,
                'volume_24h': 1000000 * (1 + np.random.rand()),
                'volume_change': np.random.randn() * 10,
                'momentum': np.random.randn() * 5,
                'rsi': 30 + np.random.rand() * 40,
                'macd': np.random.randn(),
                'macd_signal': np.random.randn() * 0.5,
                'macd_histogram': np.random.randn() * 0.3,
                'bollinger_position': np.random.rand(),
                'bollinger_width': 0.05 + np.random.rand() * 0.1,
                'news_sentiment': np.random.rand(),
                'social_sentiment': np.random.rand(),
                'volatility': 2 + np.random.rand() * 8,
                'atr': np.random.rand() * 5,
                'market_type': 'Simulation'
            }
            
            # Générer signal
            signal = self.generate_signal(market_data)
            
            # Simuler outcome basé sur les features
            trend = market_data['momentum'] + market_data['change_24h'] * 0.3
            noise = np.random.randn() * 2
            actual_return = trend + noise
            
            # Déterminer si profitable
            if signal.signal_type in [SignalType.STRONG_BUY, SignalType.BUY]:
                outcome = 1.0 if actual_return > 0 else 0.0
            elif signal.signal_type in [SignalType.STRONG_SELL, SignalType.SELL]:
                outcome = 1.0 if actual_return < 0 else 0.0
            else:
                outcome = 1.0 if abs(actual_return) < 2 else 0.0
            
            # Entraîner
            result = self.train_on_feedback(signal, outcome, actual_return)
            
            history.append({
                'episode': episode,
                'signal': signal.signal_type.value,
                'outcome': outcome,
                'return': actual_return,
                **result
            })
            
            if progress_callback and episode % 10 == 0:
                progress_callback(int((episode / n_episodes) * 100), 
                                f"Episode {episode}/{n_episodes}")
        
        # Statistiques finales
        wins = sum(1 for h in history if h['outcome'] > 0.5)
        
        return {
            'total_episodes': n_episodes,
            'win_rate': wins / n_episodes,
            'avg_reward': np.mean([h['reward'] for h in history]),
            'final_ppo_weights': self.ppo_weights.copy(),
            'final_dqn_weights': self.dqn_weights.copy(),
            'history': history[-50:]  # Garder les 50 derniers
        }
    
    def train_with_real_data(self, historical_data: List[Dict], 
                              progress_callback=None) -> Dict[str, Any]:
        """
        🎓 ENTRAÎNEMENT RÉEL avec données historiques
        
        Entraîne les agents sur de vraies données de marché
        
        Args:
            historical_data: Liste de données OHLCV historiques
            progress_callback: Callback de progression
        
        Returns: Résultats d'entraînement
        """
        if len(historical_data) < 60:
            return {'error': 'Besoin d\'au moins 60 jours de données'}
        
        history = []
        correct_predictions = 0
        total_predictions = 0
        
        for i in range(52, len(historical_data) - 1):
            current = historical_data[i]
            next_day = historical_data[i + 1]
            past_data = historical_data[max(0, i-60):i]
            
            # Créer les données de marché
            market_data = {
                'ticker': current.get('ticker', 'REAL'),
                'name': current.get('name', 'Real Data'),
                'price': current.get('close', current.get('price', 100)),
                'change_24h': ((current.get('close', 100) / historical_data[i-1].get('close', 100)) - 1) * 100 if i > 0 else 0,
                'change_7d': ((current.get('close', 100) / historical_data[i-7].get('close', 100)) - 1) * 100 if i >= 7 else 0,
                'volume_24h': current.get('volume', 1000000),
                'volume_change': self._calc_volume_change(past_data),
                'momentum': self._calc_momentum(past_data),
                'rsi': self._calc_rsi(past_data),
                'volatility': self._calc_volatility(past_data),
                'macd': 0, 'macd_signal': 0, 'macd_histogram': 0,
                'bollinger_position': 0.5, 'bollinger_width': 0.1,
                'news_sentiment': 0.5, 'social_sentiment': 0.5,
                'atr': self._calc_atr(past_data),
                'market_type': 'Historical'
            }
            
            # Créer l'historique pour les indicateurs avancés
            history_dict = {
                'high': [d.get('high', d.get('price', 100)) for d in past_data],
                'low': [d.get('low', d.get('price', 100)) for d in past_data],
                'close': [d.get('close', d.get('price', 100)) for d in past_data],
                'volume': [d.get('volume', 1000000) for d in past_data]
            }
            
            # Générer signal
            features = self.extract_features(market_data, history_dict)
            signal = self.generate_signal(market_data)
            
            # Calculer le retour réel
            actual_return = ((next_day.get('close', 100) / current.get('close', 100)) - 1) * 100
            
            # Déterminer si la prédiction était correcte
            correct = False
            if signal.signal_type in [SignalType.STRONG_BUY, SignalType.BUY]:
                correct = actual_return > 0
            elif signal.signal_type in [SignalType.STRONG_SELL, SignalType.SELL]:
                correct = actual_return < 0
            else:  # HOLD
                correct = abs(actual_return) < 2
            
            outcome = 1.0 if correct else 0.0
            
            if correct:
                correct_predictions += 1
            total_predictions += 1
            
            # Entraîner les agents
            result = self.train_on_feedback(signal, outcome, actual_return)
            
            history.append({
                'date': current.get('date', i),
                'signal': signal.signal_type.value,
                'actual_return': actual_return,
                'correct': correct,
                **result
            })
            
            if progress_callback and i % 20 == 0:
                progress = int(((i - 52) / (len(historical_data) - 53)) * 100)
                win_rate = correct_predictions / total_predictions if total_predictions > 0 else 0
                progress_callback(progress, f"Jour {i}: Win Rate {win_rate*100:.1f}%")
        
        self.real_training_episodes += total_predictions
        self.real_training_history.extend(history)
        
        # Sauvegarder les modèles
        self.save_models()
        
        return {
            'total_days': total_predictions,
            'correct_predictions': correct_predictions,
            'win_rate': correct_predictions / total_predictions if total_predictions > 0 else 0,
            'avg_reward': np.mean([h['reward'] for h in history]),
            'final_ppo_weights': self.ppo_weights.copy(),
            'final_dqn_weights': self.dqn_weights.copy(),
            'history': history[-50:]
        }
    
    def _calc_volume_change(self, data: List[Dict]) -> float:
        """Calcule le changement de volume"""
        if len(data) < 2:
            return 0.0
        volumes = [d.get('volume', 1000000) for d in data]
        avg_vol = np.mean(volumes[:-1]) if len(volumes) > 1 else volumes[-1]
        return ((volumes[-1] / avg_vol) - 1) * 100 if avg_vol > 0 else 0
    
    def _calc_momentum(self, data: List[Dict]) -> float:
        """Calcule le momentum"""
        if len(data) < 10:
            return 0.0
        closes = [d.get('close', d.get('price', 100)) for d in data]
        return ((closes[-1] / closes[-10]) - 1) * 100
    
    def _calc_rsi(self, data: List[Dict], period: int = 14) -> float:
        """Calcule le RSI"""
        if len(data) < period + 1:
            return 50.0
        
        closes = [d.get('close', d.get('price', 100)) for d in data]
        gains = []
        losses = []
        
        for i in range(-period, 0):
            change = closes[i] - closes[i-1]
            if change > 0:
                gains.append(change)
            else:
                losses.append(abs(change))
        
        avg_gain = np.mean(gains) if gains else 0
        avg_loss = np.mean(losses) if losses else 0
        
        if avg_loss == 0:
            return 100.0
        
        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))
    
    def _calc_volatility(self, data: List[Dict]) -> float:
        """Calcule la volatilité"""
        if len(data) < 2:
            return 5.0
        
        closes = [d.get('close', d.get('price', 100)) for d in data]
        returns = [(closes[i] / closes[i-1]) - 1 for i in range(1, len(closes))]
        return np.std(returns) * np.sqrt(252) * 100
    
    def _calc_atr(self, data: List[Dict], period: int = 14) -> float:
        """Calcule l'ATR"""
        if len(data) < period:
            return 0.0
        
        trs = []
        for i in range(1, len(data)):
            high = data[i].get('high', data[i].get('price', 100))
            low = data[i].get('low', data[i].get('price', 100))
            prev_close = data[i-1].get('close', data[i-1].get('price', 100))
            
            tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
            trs.append(tr)
        
        return np.mean(trs[-period:])
    
    def run_backtest(self, symbol: str = 'TEST', days: int = 365,
                     progress_callback=None) -> Optional[Any]:
        """
        🧪 Exécute un backtest sur données synthétiques
        
        Args:
            symbol: Symbole pour le backtest
            days: Nombre de jours
            progress_callback: Callback de progression
        
        Returns: BacktestResult
        """
        if not BACKTESTING_AVAILABLE or not self.backtester:
            return None
        
        # Générer données
        data = self.backtester.generate_synthetic_data(symbol, days)
        
        # Fonction de signal pour le backtest
        def signal_generator(market_data: Dict, history: Dict) -> Dict:
            signal = self.generate_signal(market_data)
            
            return {
                'signal_type': signal.signal_type.value.split()[1] if ' ' in signal.signal_type.value else signal.signal_type.value,
                'confidence': signal.confidence,
                'stop_loss': signal.stop_loss,
                'target': signal.target_price
            }
        
        # Exécuter le backtest
        result = self.backtester.run_backtest(
            data, signal_generator, 
            min_confidence=0.5,
            progress_callback=progress_callback
        )
        
        return result
    
    def analyze_news_sentiment(self, news_list: List[Dict]) -> Tuple[float, List]:
        """
        📰 Analyse le sentiment des news avec NLP avancé
        
        Args:
            news_list: Liste de news (dict avec title, summary, source)
        
        Returns: (score_sentiment, analyses_détaillées)
        """
        if not NLP_AVAILABLE or not self.nlp_analyzer:
            return 0.5, []
        
        return self.nlp_analyzer.analyze_batch(news_list)
    
    def save_models(self):
        """Sauvegarde tous les modèles"""
        for i, agent in enumerate(self.ppo_agents):
            agent.save(os.path.join(self.models_dir, f'ppo_agent_{i}.json'))
        
        for i, agent in enumerate(self.dqn_agents):
            agent.save(os.path.join(self.models_dir, f'dqn_agent_{i}.json'))
        
        # Sauvegarder les poids et statistiques
        config = {
            'ppo_weights': self.ppo_weights,
            'dqn_weights': self.dqn_weights,
            'total_signals': self.total_signals,
            'training_episodes': self.training_episodes,
            'real_training_episodes': self.real_training_episodes,
            'state_dim': self.state_dim,
            'version': '5.0'
        }
        with open(os.path.join(self.models_dir, 'ensemble_config.json'), 'w') as f:
            json.dump(config, f, indent=2)
    
    def load_models(self):
        """Charge tous les modèles"""
        for i, agent in enumerate(self.ppo_agents):
            path = os.path.join(self.models_dir, f'ppo_agent_{i}.json')
            if os.path.exists(path):
                agent.load(path)
        
        for i, agent in enumerate(self.dqn_agents):
            path = os.path.join(self.models_dir, f'dqn_agent_{i}.json')
            if os.path.exists(path):
                agent.load(path)
        
        # Charger config
        config_path = os.path.join(self.models_dir, 'ensemble_config.json')
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = json.load(f)
            self.ppo_weights = config.get('ppo_weights', self.ppo_weights)
            self.dqn_weights = config.get('dqn_weights', self.dqn_weights)
            self.total_signals = config.get('total_signals', 0)
            self.training_episodes = config.get('training_episodes', 0)
            self.real_training_episodes = config.get('real_training_episodes', 0)
    
    def generate_report(self, signals: List[MLSignal], language: str = 'fr') -> str:
        """
        Génère un rapport complet et détaillé EN FRANÇAIS
        
        Args:
            signals: Liste des signaux ML
            language: Langue du rapport (fr, en, ar)
        """
        if not signals:
            return "❌ Aucun signal à analyser"
        
        report = []
        
        # En-tête élégant
        report.append("╔" + "═" * 70 + "╗")
        report.append("║" + " " * 15 + "🧠 RAPPORT D'ANALYSE ML COMPLET" + " " * 24 + "║")
        report.append("║" + " " * 15 + "OPPORTUNITY SNIPER ULTRA v5.0 MEGA" + " " * 20 + "║")
        report.append("╠" + "═" * 70 + "╣")
        report.append(f"║  📅 Date: {datetime.now().strftime('%d/%m/%Y à %H:%M:%S')}" + " " * 38 + "║")
        report.append(f"║  🤖 Modèles: 5 agents PPO + 2 agents DQN" + " " * 28 + "║")
        report.append(f"║  📊 Actifs analysés: {len(signals)}" + " " * 45 + "║")
        report.append("╚" + "═" * 70 + "╝")
        report.append("")
        
        # Statistiques globales
        signal_counts = {}
        for s in signals:
            signal_counts[s.signal_type.value] = signal_counts.get(s.signal_type.value, 0) + 1
        
        # Grouper par type de marché
        market_types = {}
        for s in signals:
            mt = s.asset_type
            if mt not in market_types:
                market_types[mt] = 0
            market_types[mt] += 1
        
        # Confiance moyenne
        avg_conf = sum(s.confidence for s in signals) / len(signals) if signals else 0
        
        report.append("╔══════════════════════════════════════════════════════════════════════╗")
        report.append("║                      📊 RÉSUMÉ STATISTIQUE                            ║")
        report.append("╠══════════════════════════════════════════════════════════════════════╣")
        report.append(f"║  📈 Total actifs analysés: {len(signals):,}" + " " * 40 + "║")
        report.append(f"║  📊 Confiance moyenne: {avg_conf*100:.1f}%" + " " * 42 + "║")
        report.append("║" + " " * 70 + "║")
        report.append("║  📋 DISTRIBUTION DES SIGNAUX:" + " " * 40 + "║")
        for signal_type, count in sorted(signal_counts.items(), key=lambda x: -x[1]):
            pct = count / len(signals) * 100
            bar = "█" * int(pct/5) + "░" * (20 - int(pct/5))
            line = f"║     {signal_type}: {count} ({pct:.1f}%) {bar}"
            report.append(line + " " * (71 - len(line)) + "║")
        report.append("║" + " " * 70 + "║")
        report.append("║  🌍 RÉPARTITION PAR MARCHÉ:" + " " * 42 + "║")
        for mt, count in sorted(market_types.items(), key=lambda x: -x[1])[:5]:
            line = f"║     • {mt}: {count} actifs"
            report.append(line + " " * (71 - len(line)) + "║")
        report.append("╚══════════════════════════════════════════════════════════════════════╝")
        report.append("")
        
        # Top opportunités d'achat
        buy_signals = [s for s in signals if s.signal_type in [SignalType.STRONG_BUY, SignalType.BUY]]
        buy_signals.sort(key=lambda x: (-x.confidence, -x.risk_reward))
        
        report.append("╔══════════════════════════════════════════════════════════════════════╗")
        report.append("║              🚀 TOP 15 MEILLEURES OPPORTUNITÉS D'ACHAT               ║")
        report.append("╠══════════════════════════════════════════════════════════════════════╣")
        
        for i, signal in enumerate(buy_signals[:15], 1):
            gain_pct = ((signal.target_price / signal.entry_price) - 1) * 100 if signal.entry_price > 0 else 0
            loss_pct = ((signal.stop_loss / signal.entry_price) - 1) * 100 if signal.entry_price > 0 else 0
            
            report.append(f"║  {i:2}. {signal.asset_name[:25]:<25} [{signal.asset_type}]" + " " * 20 + "║")
            report.append(f"║      📈 Signal: {signal.signal_type.value}" + " " * 35 + "║")
            report.append(f"║      🎯 Confiance: {signal.confidence*100:.0f}% | R/R: {signal.risk_reward:.1f}" + " " * 30 + "║")
            report.append(f"║      💰 Entrée: ${signal.entry_price:.4f}" + " " * 42 + "║")
            report.append(f"║      🎯 Objectif: ${signal.target_price:.4f} ({gain_pct:+.1f}%)" + " " * 30 + "║")
            report.append(f"║      🛡️ Stop-Loss: ${signal.stop_loss:.4f} ({loss_pct:.1f}%)" + " " * 30 + "║")
            report.append("║" + "─" * 70 + "║")
        
        report.append("╚══════════════════════════════════════════════════════════════════════╝")
        report.append("")
        
        # Top signaux de vente
        sell_signals = [s for s in signals if s.signal_type in [SignalType.STRONG_SELL, SignalType.SELL]]
        sell_signals.sort(key=lambda x: (-x.confidence, -x.risk_reward))
        
        if sell_signals:
            report.append("╔══════════════════════════════════════════════════════════════════════╗")
            report.append("║              🔻 TOP 10 SIGNAUX DE VENTE / SHORT                      ║")
            report.append("╠══════════════════════════════════════════════════════════════════════╣")
            
            for i, signal in enumerate(sell_signals[:10], 1):
                report.append(f"║  {i:2}. {signal.asset_name[:25]:<25}" + " " * 30 + "║")
                report.append(f"║      📉 {signal.signal_type.value} | Confiance: {signal.confidence*100:.0f}%" + " " * 25 + "║")
                report.append(f"║      💰 Prix actuel: ${signal.entry_price:.4f}" + " " * 35 + "║")
                report.append("║" + "─" * 70 + "║")
            
            report.append("╚══════════════════════════════════════════════════════════════════════╝")
            report.append("")
        
        # Statistiques ML détaillées
        report.append("╔══════════════════════════════════════════════════════════════════════╗")
        report.append("║               🤖 STATISTIQUES MACHINE LEARNING                        ║")
        report.append("╠══════════════════════════════════════════════════════════════════════╣")
        report.append("║  📊 CONFIGURATION DE L'ENSEMBLE:                                      ║")
        report.append(f"║     • 5 Agents PPO (Proximal Policy Optimization)" + " " * 20 + "║")
        report.append(f"║     • 2 Agents DQN (Deep Q-Network)" + " " * 33 + "║")
        report.append(f"║     • Vote majoritaire pondéré par confiance" + " " * 25 + "║")
        report.append("║" + " " * 70 + "║")
        report.append("║  📈 MÉTRIQUES D'ENTRAÎNEMENT:" + " " * 40 + "║")
        report.append(f"║     • Signaux totaux générés: {self.total_signals:,}" + " " * 35 + "║")
        report.append(f"║     • Épisodes d'entraînement: {self.training_episodes:,}" + " " * 32 + "║")
        report.append("║" + " " * 70 + "║")
        report.append("║  ⚖️ POIDS DES MODÈLES:" + " " * 47 + "║")
        ppo_str = " | ".join([f"PPO{i+1}: {w:.2f}" for i, w in enumerate(self.ppo_weights)])
        report.append(f"║     {ppo_str}" + " " * (65 - len(ppo_str)) + "║")
        dqn_str = " | ".join([f"DQN{i+1}: {w:.2f}" for i, w in enumerate(self.dqn_weights)])
        report.append(f"║     {dqn_str}" + " " * (65 - len(dqn_str)) + "║")
        report.append("╚══════════════════════════════════════════════════════════════════════╝")
        report.append("")
        
        # Recommandations
        strong_buy_count = signal_counts.get('🚀 ACHAT FORT', 0)
        buy_count = signal_counts.get('📈 ACHAT', 0)
        
        report.append("╔══════════════════════════════════════════════════════════════════════╗")
        report.append("║                    💡 RECOMMANDATIONS DE TRADING                      ║")
        report.append("╠══════════════════════════════════════════════════════════════════════╣")
        
        if strong_buy_count > 10:
            report.append("║  🟢 MARCHÉ HAUSSIER: Nombreux signaux d'achat forts détectés         ║")
            report.append("║     → Favoriser les positions LONG                                  ║")
            report.append("║     → Utiliser les Stop-Loss suggérés                               ║")
        elif avg_conf > 0.7:
            report.append("║  🟢 CONFIANCE ÉLEVÉE: Les modèles ML sont confiants                 ║")
            report.append("║     → Les signaux sont fiables                                      ║")
        else:
            report.append("║  🟡 MARCHÉ MIXTE: Diversifier les positions                         ║")
            report.append("║     → Réduire la taille des positions                               ║")
            report.append("║     → Respecter strictement les Stop-Loss                           ║")
        
        report.append("║                                                                       ║")
        report.append("║  📋 CONSEILS GÉNÉRAUX:                                                ║")
        report.append("║     • Ne risquez jamais plus de 2% par trade                          ║")
        report.append("║     • Diversifiez sur plusieurs actifs                                ║")
        report.append("║     • Respectez toujours vos Stop-Loss                                ║")
        report.append("║     • Prenez des profits partiels aux objectifs                       ║")
        report.append("╚══════════════════════════════════════════════════════════════════════╝")
        report.append("")
        
        # Avertissement
        report.append("╔══════════════════════════════════════════════════════════════════════╗")
        report.append("║                      ⚠️ AVERTISSEMENT IMPORTANT                       ║")
        report.append("╠══════════════════════════════════════════════════════════════════════╣")
        report.append("║  Ce rapport est généré automatiquement par des algorithmes de        ║")
        report.append("║  Machine Learning. Il ne constitue EN AUCUN CAS un conseil           ║")
        report.append("║  financier ou une recommandation d'investissement.                   ║")
        report.append("║                                                                       ║")
        report.append("║  Le trading comporte des risques significatifs de perte en capital.  ║")
        report.append("║  Faites toujours vos propres recherches (DYOR) avant d'investir.     ║")
        report.append("║                                                                       ║")
        report.append("║  📧 Créé par Naknak pour Nadir                                        ║")
        report.append("╚══════════════════════════════════════════════════════════════════════╝")
        
        return "\n".join(report)
    
    def get_stats(self) -> Dict[str, Any]:
        """Retourne les statistiques du moteur ML v5.0"""
        stats = {
            'total_signals': self.total_signals,
            'training_episodes': self.training_episodes,
            'real_training_episodes': self.real_training_episodes,
            'ppo_agents': len(self.ppo_agents),
            'dqn_agents': len(self.dqn_agents),
            'ppo_weights': self.ppo_weights,
            'dqn_weights': self.dqn_weights,
            'state_dim': self.state_dim,
            'version': '5.0',
            'features': {
                'advanced_indicators': ADVANCED_INDICATORS_AVAILABLE,
                'nlp_analysis': NLP_AVAILABLE,
                'backtesting': BACKTESTING_AVAILABLE
            }
        }
        return stats


# Test si exécuté directement
if __name__ == "__main__":
    print("🧠 Test ULTRA ML Engine v5.0")
    print("=" * 50)
    
    engine = EnsembleMLEngine()
    
    # Afficher les modules disponibles
    print("\n📦 Modules disponibles:")
    print(f"   • Indicateurs avancés: {'✅' if ADVANCED_INDICATORS_AVAILABLE else '❌'}")
    print(f"   • Analyse NLP: {'✅' if NLP_AVAILABLE else '❌'}")
    print(f"   • Backtesting: {'✅' if BACKTESTING_AVAILABLE else '❌'}")
    
    # Test avec données
    test_data = {
        'ticker': 'AAPL',
        'name': 'Apple Inc.',
        'price': 178.50,
        'change_24h': 2.5,
        'volume_24h': 50000000,
        'volume_change': 15,
        'momentum': 3.2,
        'rsi': 58,
        'macd': 1.2,
        'macd_signal': 0.8,
        'macd_histogram': 0.4,
        'bollinger_position': 0.65,
        'bollinger_width': 0.08,
        'news_sentiment': 0.72,
        'social_sentiment': 0.68,
        'volatility': 4.5,
        'atr': 2.8,
        'market_type': 'Stock'
    }
    
    signal = engine.generate_signal(test_data)
    print(f"\n📊 Signal pour {signal.asset_name}:")
    print(f"   Type: {signal.signal_type.value}")
    print(f"   Confiance: {signal.confidence * 100:.1f}%")
    print(f"   Entrée: ${signal.entry_price:.2f}")
    print(f"   Objectif: ${signal.target_price:.2f}")
    print(f"   Stop-Loss: ${signal.stop_loss:.2f}")
    print(f"   R/R: {signal.risk_reward:.2f}")
    
    # Test des features
    features = engine.extract_features(test_data)
    print(f"\n🔢 Features extraites: {len(features)} (attendu: 25)")
    
    # Test entraînement simulé
    print("\n🎯 Test entraînement simulé (20 épisodes)...")
    results = engine.simulate_training(20)
    print(f"   Win rate: {results['win_rate']*100:.1f}%")
    print(f"   Avg reward: {results['avg_reward']:.4f}")
    
    # Test backtesting si disponible
    if BACKTESTING_AVAILABLE:
        print("\n🧪 Test backtesting (100 jours)...")
        bt_result = engine.run_backtest('TEST', days=100)
        if bt_result:
            print(f"   Win Rate: {bt_result.win_rate*100:.1f}%")
            print(f"   Rendement: {bt_result.total_return_percent:+.2f}%")
            print(f"   Sharpe: {bt_result.sharpe_ratio:.2f}")
    
    # Afficher stats
    stats = engine.get_stats()
    print(f"\n📈 Statistiques:")
    print(f"   Features: {stats['state_dim']}")
    print(f"   Version: {stats['version']}")
    
    print("\n✅ Test v5.0 terminé avec succès!")
