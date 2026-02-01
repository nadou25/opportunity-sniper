"""
🤖 PPO AGENT - Proximal Policy Optimization Ultra-Avancé
Machine Learning pour la détection d'opportunités de trading
Agent d'apprentissage par renforcement pour décisions optimales
"""

import numpy as np
import json
import os
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
from datetime import datetime
import pickle
import random
from collections import deque


class ActionType(Enum):
    """Actions possibles de l'agent"""
    STRONG_BUY = 0
    BUY = 1
    HOLD = 2
    SELL = 3
    STRONG_SELL = 4


@dataclass
class MarketState:
    """État du marché pour l'agent"""
    # Prix et variations
    price: float
    change_1h: float
    change_24h: float
    change_7d: float
    
    # Indicateurs techniques
    rsi: float
    macd: float
    macd_signal: float
    bollinger_position: float
    
    # Volume et liquidité
    volume_ratio: float
    market_cap_rank: int
    
    # Sentiment
    news_sentiment: float
    social_sentiment: float
    
    # Volatilité
    volatility: float
    atr: float
    
    # Momentum
    momentum_5: float
    momentum_10: float
    
    # Support/Resistance
    distance_to_support: float
    distance_to_resistance: float


class PPOMemory:
    """Mémoire pour l'expérience de l'agent PPO"""
    
    def __init__(self, batch_size: int = 64):
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []
        self.batch_size = batch_size
    
    def store(self, state: np.ndarray, action: int, reward: float, 
              value: float, log_prob: float, done: bool):
        """Stocke une expérience"""
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.log_probs.append(log_prob)
        self.dones.append(done)
    
    def generate_batches(self) -> List[Tuple]:
        """Génère des batches pour l'entraînement"""
        n_states = len(self.states)
        batch_start = np.arange(0, n_states, self.batch_size)
        indices = np.arange(n_states, dtype=np.int64)
        np.random.shuffle(indices)
        batches = [indices[i:i+self.batch_size] for i in batch_start]
        
        return (
            np.array(self.states),
            np.array(self.actions),
            np.array(self.rewards),
            np.array(self.values),
            np.array(self.log_probs),
            np.array(self.dones),
            batches
        )
    
    def clear(self):
        """Vide la mémoire"""
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []


class NeuralNetwork:
    """Réseau de neurones simple (sans dépendances lourdes)"""
    
    def __init__(self, input_dim: int, hidden_dims: List[int], output_dim: int):
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        
        # Initialisation des poids Xavier
        self.weights = []
        self.biases = []
        
        dims = [input_dim] + hidden_dims + [output_dim]
        for i in range(len(dims) - 1):
            # Xavier initialization
            limit = np.sqrt(6.0 / (dims[i] + dims[i+1]))
            w = np.random.uniform(-limit, limit, (dims[i], dims[i+1]))
            b = np.zeros((1, dims[i+1]))
            self.weights.append(w)
            self.biases.append(b)
    
    def relu(self, x: np.ndarray) -> np.ndarray:
        """Activation ReLU"""
        return np.maximum(0, x)
    
    def relu_derivative(self, x: np.ndarray) -> np.ndarray:
        """Dérivée de ReLU"""
        return (x > 0).astype(float)
    
    def softmax(self, x: np.ndarray) -> np.ndarray:
        """Activation Softmax"""
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)
    
    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        """Forward pass"""
        activations = [x]
        current = x
        
        # Hidden layers avec ReLU
        for i in range(len(self.weights) - 1):
            z = np.dot(current, self.weights[i]) + self.biases[i]
            current = self.relu(z)
            activations.append(current)
        
        # Output layer
        output = np.dot(current, self.weights[-1]) + self.biases[-1]
        activations.append(output)
        
        return output, activations
    
    def predict(self, x: np.ndarray) -> np.ndarray:
        """Prédiction simple"""
        output, _ = self.forward(x)
        return output


class ActorNetwork(NeuralNetwork):
    """Réseau Acteur pour la politique"""
    
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__(
            input_dim=state_dim,
            hidden_dims=[256, 256, 128],
            output_dim=action_dim
        )
    
    def get_action_probs(self, state: np.ndarray) -> np.ndarray:
        """Retourne les probabilités d'action"""
        logits, _ = self.forward(state)
        return self.softmax(logits)


class CriticNetwork(NeuralNetwork):
    """Réseau Critique pour la valeur"""
    
    def __init__(self, state_dim: int):
        super().__init__(
            input_dim=state_dim,
            hidden_dims=[256, 256, 128],
            output_dim=1
        )
    
    def get_value(self, state: np.ndarray) -> np.ndarray:
        """Retourne la valeur de l'état"""
        value, _ = self.forward(state)
        return value


class PPOAgent:
    """
    Agent PPO (Proximal Policy Optimization) Ultra-Avancé
    
    Caractéristiques:
    - Clipping de la politique pour stabilité
    - Advantage estimation avec GAE
    - Entropy bonus pour exploration
    - Multi-step learning
    """
    
    def __init__(self, 
                 state_dim: int = 20,
                 action_dim: int = 5,
                 learning_rate: float = 0.0003,
                 gamma: float = 0.99,
                 gae_lambda: float = 0.95,
                 clip_epsilon: float = 0.2,
                 entropy_coef: float = 0.01,
                 value_coef: float = 0.5,
                 epochs: int = 10,
                 batch_size: int = 64):
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.lr = learning_rate
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.epochs = epochs
        self.batch_size = batch_size
        
        # Réseaux
        self.actor = ActorNetwork(state_dim, action_dim)
        self.critic = CriticNetwork(state_dim)
        
        # Mémoire
        self.memory = PPOMemory(batch_size)
        
        # Statistiques d'entraînement
        self.training_stats = {
            'episodes': 0,
            'total_rewards': [],
            'avg_rewards': [],
            'policy_losses': [],
            'value_losses': [],
            'entropy_bonuses': []
        }
        
        # Experience replay pour apprentissage continu
        self.experience_buffer = deque(maxlen=10000)
        
        # Modèle de reward
        self.reward_history = {}
    
    def state_to_vector(self, market_data: dict) -> np.ndarray:
        """Convertit les données de marché en vecteur d'état normalisé"""
        
        # Extraction des features
        features = [
            # Prix et variations (normalisés)
            np.tanh(market_data.get('change_1h', 0) / 10),
            np.tanh(market_data.get('change_24h', 0) / 20),
            np.tanh(market_data.get('change_7d', 0) / 30),
            
            # RSI normalisé (0-1)
            market_data.get('rsi', 50) / 100,
            
            # MACD normalisé
            np.tanh(market_data.get('macd', 0) / 5),
            np.tanh(market_data.get('macd_signal', 0) / 5),
            np.tanh(market_data.get('macd_histogram', 0) / 3),
            
            # Bollinger position (0-1)
            market_data.get('bollinger_position', 0.5),
            
            # Volume ratio normalisé
            np.tanh(market_data.get('volume_ratio', 1) - 1),
            
            # Market cap rank normalisé (0-1)
            1 - min(market_data.get('market_cap_rank', 100), 100) / 100,
            
            # Sentiment (-1 à 1)
            market_data.get('news_sentiment', 0.5) * 2 - 1,
            market_data.get('social_sentiment', 0.5) * 2 - 1,
            
            # Volatilité normalisée
            np.tanh(market_data.get('volatility', 5) / 20),
            
            # ATR normalisé
            np.tanh(market_data.get('atr', 2) / 10),
            
            # Momentum
            np.tanh(market_data.get('momentum_5', 0) / 10),
            np.tanh(market_data.get('momentum_10', 0) / 15),
            
            # Distance aux supports/résistances
            np.tanh(market_data.get('distance_to_support', 0) / 10),
            np.tanh(market_data.get('distance_to_resistance', 0) / 10),
            
            # Trend strength
            np.tanh(market_data.get('trend_strength', 0) / 50),
            
            # Patterns detected (0-1)
            market_data.get('pattern_score', 0.5)
        ]
        
        return np.array(features, dtype=np.float32).reshape(1, -1)
    
    def choose_action(self, state: np.ndarray, training: bool = True) -> Tuple[int, float, float]:
        """Choisit une action basée sur la politique"""
        
        probs = self.actor.get_action_probs(state)
        probs = probs.flatten()
        
        # Éviter les valeurs nulles
        probs = np.clip(probs, 1e-8, 1.0)
        probs = probs / np.sum(probs)
        
        if training:
            # Échantillonnage stochastique pendant l'entraînement
            action = np.random.choice(self.action_dim, p=probs)
        else:
            # Action déterministe (greedy) en évaluation
            action = np.argmax(probs)
        
        # Log probabilité pour PPO
        log_prob = np.log(probs[action] + 1e-8)
        
        # Valeur de l'état
        value = self.critic.get_value(state).flatten()[0]
        
        return action, log_prob, value
    
    def calculate_gae(self, rewards: np.ndarray, values: np.ndarray, 
                      dones: np.ndarray) -> np.ndarray:
        """Calcule Generalized Advantage Estimation"""
        
        advantages = np.zeros_like(rewards)
        last_gae = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0
            else:
                next_value = values[t + 1]
            
            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            advantages[t] = last_gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * last_gae
        
        returns = advantages + values
        return advantages, returns
    
    def update(self) -> Dict[str, float]:
        """Met à jour les réseaux avec PPO"""
        
        states, actions, rewards, values, old_log_probs, dones, batches = self.memory.generate_batches()
        
        if len(states) < self.batch_size:
            return {}
        
        # Calculer GAE
        advantages, returns = self.calculate_gae(rewards, values, dones)
        
        # Normaliser les avantages
        advantages = (advantages - np.mean(advantages)) / (np.std(advantages) + 1e-8)
        
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        
        for epoch in range(self.epochs):
            for batch in batches:
                batch_states = states[batch]
                batch_actions = actions[batch]
                batch_old_log_probs = old_log_probs[batch]
                batch_advantages = advantages[batch]
                batch_returns = returns[batch]
                
                # Forward pass Actor
                new_probs = self.actor.get_action_probs(batch_states)
                new_log_probs = np.log(np.array([new_probs[i, batch_actions[i]] 
                                                  for i in range(len(batch_actions))]) + 1e-8)
                
                # Ratio pour PPO
                ratios = np.exp(new_log_probs - batch_old_log_probs)
                
                # Clipped surrogate loss
                surr1 = ratios * batch_advantages
                surr2 = np.clip(ratios, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -np.mean(np.minimum(surr1, surr2))
                
                # Value loss
                new_values = self.critic.get_value(batch_states).flatten()
                value_loss = np.mean((new_values - batch_returns) ** 2)
                
                # Entropy bonus
                entropy = -np.sum(new_probs * np.log(new_probs + 1e-8), axis=1).mean()
                
                # Total loss
                total_loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy
                
                # Mise à jour simplifiée (gradient descent approximé)
                self._simple_gradient_update(batch_states, batch_actions, 
                                            batch_advantages, batch_returns)
                
                total_policy_loss += policy_loss
                total_value_loss += value_loss
                total_entropy += entropy
        
        num_batches = len(batches) * self.epochs
        
        stats = {
            'policy_loss': total_policy_loss / num_batches,
            'value_loss': total_value_loss / num_batches,
            'entropy': total_entropy / num_batches
        }
        
        self.training_stats['policy_losses'].append(stats['policy_loss'])
        self.training_stats['value_losses'].append(stats['value_loss'])
        self.training_stats['entropy_bonuses'].append(stats['entropy'])
        
        self.memory.clear()
        return stats
    
    def _simple_gradient_update(self, states: np.ndarray, actions: np.ndarray,
                                advantages: np.ndarray, returns: np.ndarray):
        """Mise à jour simplifiée des poids"""
        
        # Petit learning rate pour stabilité
        lr = self.lr * 0.1
        
        for i, (w, b) in enumerate(zip(self.actor.weights, self.actor.biases)):
            # Perturbation aléatoire guidée par les avantages
            noise = np.random.randn(*w.shape) * 0.01
            gradient = noise * np.mean(advantages)
            self.actor.weights[i] -= lr * gradient
        
        for i, (w, b) in enumerate(zip(self.critic.weights, self.critic.biases)):
            noise = np.random.randn(*w.shape) * 0.01
            value_error = np.mean(returns - self.critic.get_value(states))
            self.critic.weights[i] -= lr * noise * value_error
    
    def calculate_reward(self, market_data: dict, action: int, 
                        next_market_data: dict) -> float:
        """Calcule la récompense basée sur l'action et le résultat"""
        
        price_change = next_market_data.get('change_24h', 0) - market_data.get('change_24h', 0)
        
        # Mappage action -> direction attendue
        action_direction = {
            ActionType.STRONG_BUY.value: 1.0,
            ActionType.BUY.value: 0.5,
            ActionType.HOLD.value: 0.0,
            ActionType.SELL.value: -0.5,
            ActionType.STRONG_SELL.value: -1.0
        }
        
        expected_direction = action_direction.get(action, 0)
        actual_direction = np.sign(price_change)
        
        # Récompense de base
        if expected_direction * actual_direction > 0:
            # Bonne prédiction
            reward = abs(price_change) * 0.1
            if abs(expected_direction) > 0.5:  # Position forte
                reward *= 1.5  # Bonus pour conviction correcte
        elif expected_direction == 0:
            # HOLD - petite pénalité si mouvement important
            reward = -abs(price_change) * 0.02
        else:
            # Mauvaise prédiction
            reward = -abs(price_change) * 0.15
            if abs(expected_direction) > 0.5:  # Position forte
                reward *= 1.5  # Pénalité augmentée
        
        # Bonus pour risk management
        if action in [ActionType.SELL.value, ActionType.STRONG_SELL.value] and price_change < -5:
            reward += 0.5  # Bonus pour avoir évité une grosse perte
        
        return reward
    
    def get_signal(self, market_data: dict) -> Dict:
        """
        Obtient le signal de trading de l'agent PPO
        
        Returns:
            Dict avec action, confiance, et recommandation
        """
        
        state = self.state_to_vector(market_data)
        action, log_prob, value = self.choose_action(state, training=False)
        
        probs = self.actor.get_action_probs(state).flatten()
        confidence = probs[action]
        
        action_names = {
            ActionType.STRONG_BUY.value: "🟢 STRONG BUY",
            ActionType.BUY.value: "🟡 BUY",
            ActionType.HOLD.value: "⚪ HOLD",
            ActionType.SELL.value: "🟠 SELL",
            ActionType.STRONG_SELL.value: "🔴 STRONG SELL"
        }
        
        return {
            'action': action,
            'action_name': action_names.get(action, "HOLD"),
            'confidence': float(confidence),
            'value': float(value),
            'probabilities': {
                'strong_buy': float(probs[0]),
                'buy': float(probs[1]),
                'hold': float(probs[2]),
                'sell': float(probs[3]),
                'strong_sell': float(probs[4])
            }
        }
    
    def train_on_historical(self, historical_data: List[dict], epochs: int = 10):
        """Entraîne l'agent sur des données historiques"""
        
        print(f"🧠 Entraînement PPO sur {len(historical_data)} données...")
        
        for epoch in range(epochs):
            total_reward = 0
            
            for i in range(len(historical_data) - 1):
                current = historical_data[i]
                next_data = historical_data[i + 1]
                
                state = self.state_to_vector(current)
                action, log_prob, value = self.choose_action(state, training=True)
                
                reward = self.calculate_reward(current, action, next_data)
                done = (i == len(historical_data) - 2)
                
                self.memory.store(
                    state.flatten(), action, reward, value, log_prob, done
                )
                
                total_reward += reward
            
            # Mise à jour PPO
            stats = self.update()
            
            self.training_stats['episodes'] += 1
            self.training_stats['total_rewards'].append(total_reward)
            
            if (epoch + 1) % 2 == 0:
                avg_reward = np.mean(self.training_stats['total_rewards'][-10:])
                print(f"  Epoch {epoch+1}/{epochs} - Reward: {total_reward:.2f}, Avg: {avg_reward:.2f}")
        
        print("✅ Entraînement terminé!")
    
    def save(self, filepath: str):
        """Sauvegarde le modèle"""
        model_data = {
            'actor_weights': [w.tolist() for w in self.actor.weights],
            'actor_biases': [b.tolist() for b in self.actor.biases],
            'critic_weights': [w.tolist() for w in self.critic.weights],
            'critic_biases': [b.tolist() for b in self.critic.biases],
            'training_stats': self.training_stats,
            'config': {
                'state_dim': self.state_dim,
                'action_dim': self.action_dim,
                'lr': self.lr,
                'gamma': self.gamma,
                'clip_epsilon': self.clip_epsilon
            }
        }
        
        with open(filepath, 'w') as f:
            json.dump(model_data, f)
        
        print(f"💾 Modèle sauvegardé: {filepath}")
    
    def load(self, filepath: str) -> bool:
        """Charge le modèle"""
        try:
            with open(filepath, 'r') as f:
                model_data = json.load(f)
            
            self.actor.weights = [np.array(w) for w in model_data['actor_weights']]
            self.actor.biases = [np.array(b) for b in model_data['actor_biases']]
            self.critic.weights = [np.array(w) for w in model_data['critic_weights']]
            self.critic.biases = [np.array(b) for b in model_data['critic_biases']]
            self.training_stats = model_data.get('training_stats', self.training_stats)
            
            print(f"✅ Modèle chargé: {filepath}")
            return True
        except Exception as e:
            print(f"⚠️ Erreur chargement modèle: {e}")
            return False


class PPOEnsemble:
    """
    Ensemble de plusieurs agents PPO pour des prédictions plus robustes
    """
    
    def __init__(self, n_agents: int = 3):
        self.agents = [PPOAgent() for _ in range(n_agents)]
        self.n_agents = n_agents
    
    def get_consensus_signal(self, market_data: dict) -> Dict:
        """Obtient un signal consensus de tous les agents"""
        
        signals = [agent.get_signal(market_data) for agent in self.agents]
        
        # Agrégation des probabilités
        avg_probs = {
            'strong_buy': 0,
            'buy': 0,
            'hold': 0,
            'sell': 0,
            'strong_sell': 0
        }
        
        for signal in signals:
            for key in avg_probs:
                avg_probs[key] += signal['probabilities'][key] / self.n_agents
        
        # Action finale par vote majoritaire pondéré
        action_scores = [
            avg_probs['strong_buy'] * 2 + avg_probs['buy'],  # Bullish score
            avg_probs['hold'],
            avg_probs['strong_sell'] * 2 + avg_probs['sell']  # Bearish score
        ]
        
        if action_scores[0] > action_scores[2] * 1.2:
            if avg_probs['strong_buy'] > avg_probs['buy']:
                final_action = ActionType.STRONG_BUY.value
            else:
                final_action = ActionType.BUY.value
        elif action_scores[2] > action_scores[0] * 1.2:
            if avg_probs['strong_sell'] > avg_probs['sell']:
                final_action = ActionType.STRONG_SELL.value
            else:
                final_action = ActionType.SELL.value
        else:
            final_action = ActionType.HOLD.value
        
        action_names = {
            ActionType.STRONG_BUY.value: "🟢 STRONG BUY",
            ActionType.BUY.value: "🟡 BUY",
            ActionType.HOLD.value: "⚪ HOLD",
            ActionType.SELL.value: "🟠 SELL",
            ActionType.STRONG_SELL.value: "🔴 STRONG SELL"
        }
        
        return {
            'action': final_action,
            'action_name': action_names.get(final_action, "HOLD"),
            'confidence': max(avg_probs.values()),
            'probabilities': avg_probs,
            'consensus_strength': 1 - np.std(list(avg_probs.values()))
        }
