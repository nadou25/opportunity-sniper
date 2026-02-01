"""
🎯 OPPORTUNITY SNIPER ULTRA v4.0 - Core Package
Yahoo Finance + ML Ensemble (PPO + DQN)
"""

# Core modules originaux
from .data_fetcher import DataFetcher, TechnicalAnalysis
from .scoring_engine import ScoringEngine, OpportunityScore, SignalType
from .news_analyzer import NewsAnalyzer
from .risk_manager import RiskManager, RiskLevel, PositionSize, PortfolioRisk

# Modules ML v3.0
try:
    from .ppo_agent import PPOAgent, PPOEnsemble, ActionType
    from .global_fetcher import GlobalDataFetcher
    from .advanced_scoring import AdvancedScoringEngine, SignalStrength, AdvancedOpportunityScore
    from .advanced_news import AdvancedNewsAnalyzer, AlertDetector as AdvancedAlertDetector
    ML_V3_AVAILABLE = True
except ImportError as e:
    ML_V3_AVAILABLE = False
    print(f"⚠️ Modules ML v3 non disponibles: {e}")

# Modules ULTRA v4.0
try:
    from .ultra_fetcher import UltraDataFetcher, MarketAsset
    from .ultra_ml import EnsembleMLEngine, MLSignal, SignalType as MLSignalType, PPOAgent as UltraPPOAgent, DQNAgent
    ULTRA_AVAILABLE = True
except ImportError as e:
    ULTRA_AVAILABLE = False
    print(f"⚠️ Modules ULTRA v4 non disponibles: {e}")

__version__ = "4.0.0"
__author__ = "Naknak pour Nadir"
