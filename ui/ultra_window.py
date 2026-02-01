"""
🖥️ ULTRA MAIN WINDOW v4.3 - Interface ML Complète
Affichage détaillé des 7 modèles ML (5 PPO + 2 DQN)
Tous les paramètres et scores visibles
"""

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QTableWidget, QTableWidgetItem, QPushButton, QLabel, QLineEdit,
    QComboBox, QSpinBox, QDoubleSpinBox, QGroupBox, QTabWidget,
    QProgressBar, QCheckBox, QTextEdit, QSplitter, QHeaderView,
    QFrame, QScrollArea, QMessageBox, QFileDialog, QStatusBar,
    QSlider, QListWidget, QListWidgetItem
)
from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal
from PyQt6.QtGui import QFont, QColor, QBrush, QPalette

import pandas as pd
import numpy as np
from datetime import datetime
import json
import os

# Imports des modules
from core.ultra_fetcher import UltraDataFetcher
from core.ultra_ml import EnsembleMLEngine, MLSignal, SignalType
from core.risk_manager import RiskManager, RiskLevel

# Import Telegram Bot
try:
    from core.telegram_bot import get_telegram_bot, TelegramBot
    TELEGRAM_AVAILABLE = True
except ImportError:
    TELEGRAM_AVAILABLE = False
    print("⚠️ Module Telegram non disponible")


class DataFetchWorker(QThread):
    """Worker pour récupération des données - v5.0 MEGA"""
    finished = pyqtSignal(pd.DataFrame)
    error = pyqtSignal(str)
    progress = pyqtSignal(int, str)
    
    def __init__(self, fetcher: UltraDataFetcher, markets: dict):
        super().__init__()
        self.fetcher = fetcher
        self.markets = markets
    
    def run(self):
        try:
            self.progress.emit(5, "🚀 Démarrage ULTRA FETCHER v5.0 MEGA...")
            
            df = self.fetcher.get_all_markets(
                # ===== PAYS =====
                include_usa=self.markets.get('usa', True),
                include_france=self.markets.get('france', True),
                include_uk=self.markets.get('uk', True),
                include_netherlands=self.markets.get('netherlands', True),
                include_germany=self.markets.get('germany', True),
                include_japan=self.markets.get('japan', True),
                include_china=self.markets.get('china', True),
                include_canada=self.markets.get('canada', True),
                include_australia=self.markets.get('australia', True),
                include_korea=self.markets.get('korea', True),
                include_india=self.markets.get('india', True),
                include_brazil=self.markets.get('brazil', True),
                include_spain=self.markets.get('spain', True),
                include_italy=self.markets.get('italy', True),
                include_switzerland=self.markets.get('switzerland', True),
                # ===== SECTEURS =====
                include_gaming=self.markets.get('gaming', True),
                include_ai_tech=self.markets.get('ai_tech', True),
                include_healthcare=self.markets.get('healthcare', True),
                include_defense=self.markets.get('defense', True),
                include_commodities_stocks=self.markets.get('commodities_stocks', True),
                # ===== MARCHÉS =====
                include_etfs=self.markets.get('etfs', True),
                include_indices=self.markets.get('indices', True),
                include_commodities=self.markets.get('commodities', True),
                include_forex=self.markets.get('forex', True),
                include_crypto=self.markets.get('crypto', True)
            )
            
            self.progress.emit(100, f"✅ {len(df)} actifs chargés!")
            self.finished.emit(df)
            
        except Exception as e:
            self.error.emit(str(e))


class MLAnalysisWorker(QThread):
    """Worker pour analyse ML - v5.0 avec TP/SL avancé"""
    finished = pyqtSignal(list)
    progress = pyqtSignal(int, str)
    error = pyqtSignal(str)
    
    def __init__(self, ml_engine: EnsembleMLEngine, df: pd.DataFrame):
        super().__init__()
        self.ml_engine = ml_engine
        self.df = df
        
        # Initialiser le modèle TP/SL avancé
        try:
            from core.advanced_tp_sl_model import AdvancedTPSLPredictor
            self.tp_sl_model = AdvancedTPSLPredictor()
        except:
            self.tp_sl_model = None
    
    def run(self):
        try:
            signals = []
            total = len(self.df)
            
            for i, (_, row) in enumerate(self.df.iterrows()):
                if i % 10 == 0:
                    self.progress.emit(int((i/total)*100), f"🧠 ML Analyse {i}/{total}...")
                
                market_data = row.to_dict()
                
                # Ajouter indicateurs techniques
                market_data['rsi'] = self._calculate_rsi(market_data)
                market_data['macd'] = market_data.get('momentum', 0) * 0.5
                market_data['macd_signal'] = market_data.get('momentum', 0) * 0.3
                market_data['macd_histogram'] = market_data['macd'] - market_data['macd_signal']
                market_data['bollinger_position'] = 0.5 + market_data.get('change_24h', 0) / 20
                market_data['bollinger_width'] = abs(market_data.get('volatility', 5)) / 10
                market_data['news_sentiment'] = 0.5 + market_data.get('momentum', 0) / 30
                market_data['social_sentiment'] = 0.5 + market_data.get('change_24h', 0) / 30
                market_data['atr'] = abs(market_data.get('volatility', 5)) * market_data.get('price', 1) / 100
                
                signal = self.ml_engine.generate_signal(market_data)
                
                # === UTILISER LE MODÈLE TP/SL AVANCÉ ===
                if self.tp_sl_model:
                    try:
                        signal_data = {
                            'signal_type': signal.signal_type.value if hasattr(signal.signal_type, 'value') else str(signal.signal_type),
                            'confidence': signal.confidence,
                            'rsi': market_data.get('rsi', 50),
                            'news_sentiment': market_data.get('news_sentiment', 0.5)
                        }
                        
                        tp_sl_pred = self.tp_sl_model.predict(market_data, signal_data)
                        
                        # Mettre à jour le signal avec les prédictions avancées
                        signal.target_price = tp_sl_pred.take_profit
                        signal.stop_loss = tp_sl_pred.stop_loss
                        
                        # Recalculer R:R
                        price = signal.entry_price
                        if price > 0 and signal.stop_loss > 0:
                            tp_gain = abs(signal.target_price - price)
                            sl_loss = abs(price - signal.stop_loss)
                            signal.risk_reward = tp_gain / sl_loss if sl_loss > 0 else 2.0
                        
                        # Ajouter info TP/SL dans analysis
                        signal.analysis['tp_sl_model'] = {
                            'holding_period': tp_sl_pred.holding_period,
                            'tp_percentage': tp_sl_pred.tp_percentage,
                            'sl_percentage': tp_sl_pred.sl_percentage,
                            'model_confidence': tp_sl_pred.confidence,
                            'reasoning': tp_sl_pred.reasoning
                        }
                    except Exception as e:
                        pass  # Garder les valeurs par défaut
                
                signals.append(signal)
            
            self.progress.emit(100, "✅ Analyse ML terminée!")
            self.finished.emit(signals)
            
        except Exception as e:
            import traceback
            self.error.emit(f"{str(e)}\n{traceback.format_exc()}")
    
    def _calculate_rsi(self, data: dict) -> float:
        change_24h = data.get('change_24h', 0)
        change_7d = data.get('change_7d', 0)
        avg_gain = max(0, change_24h) + max(0, change_7d) / 2
        avg_loss = abs(min(0, change_24h)) + abs(min(0, change_7d)) / 2
        if avg_loss == 0:
            return 70 + avg_gain
        rs = avg_gain / (avg_loss + 0.001)
        rsi = 100 - (100 / (1 + rs))
        return max(10, min(90, rsi))


class TrainingWorker(QThread):
    """Worker pour entraînement ML"""
    finished = pyqtSignal(dict)
    progress = pyqtSignal(int, str)
    error = pyqtSignal(str)
    
    def __init__(self, ml_engine: EnsembleMLEngine, episodes: int):
        super().__init__()
        self.ml_engine = ml_engine
        self.episodes = episodes
    
    def run(self):
        try:
            def progress_callback(value, message):
                self.progress.emit(value, message)
            
            results = self.ml_engine.simulate_training(
                n_episodes=self.episodes,
                progress_callback=progress_callback
            )
            
            self.progress.emit(100, "✅ Entraînement terminé!")
            self.finished.emit(results)
            
        except Exception as e:
            import traceback
            self.error.emit(f"{str(e)}\n{traceback.format_exc()}")


class UltraMainWindow(QMainWindow):
    """
    🎯 FENÊTRE PRINCIPALE ULTRA v4.3
    
    Affichage complet des modèles ML:
    - 5 agents PPO avec leurs scores individuels
    - 2 agents DQN avec leurs scores individuels
    - Paramètres de chaque modèle
    - Vote d'ensemble et confiance
    """
    
    def __init__(self):
        super().__init__()
        
        self.setWindowTitle("🎯 OPPORTUNITY SNIPER ULTRA v4.3 - ML Models Dashboard")
        self.setMinimumSize(1900, 1050)
        
        # Composants
        self.fetcher = UltraDataFetcher()
        self.ml_engine = EnsembleMLEngine()
        self.risk_manager = RiskManager()
        
        # Telegram Bot
        if TELEGRAM_AVAILABLE:
            self.telegram_bot = get_telegram_bot()
        else:
            self.telegram_bot = None
        
        # Données
        self.current_df = pd.DataFrame()
        self.current_signals: list = []
        
        # UI
        self._setup_ui()
        self._apply_style()
        
        # Timer pour auto-refresh
        self.refresh_timer = QTimer()
        self.refresh_timer.timeout.connect(self._auto_refresh)
        
        # Timer pour afficher le compte à rebours
        self.countdown_timer = QTimer()
        self.countdown_timer.timeout.connect(self._update_countdown)
        self.countdown_seconds = 0
        
        # Init stats
        self._update_ml_stats()
    
    def _setup_ui(self):
        """Configure l'interface"""
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        
        # Header avec stats ML
        header = self._create_header()
        layout.addWidget(header)
        
        # Panel ML Models (toujours visible)
        ml_panel = self._create_ml_models_panel()
        layout.addWidget(ml_panel)
        
        # Tabs
        tabs = QTabWidget()
        tabs.setFont(QFont("Segoe UI", 10))
        
        tabs.addTab(self._create_opportunities_tab(), "🎯 Opportunités ML")
        tabs.addTab(self._create_markets_tab(), "🌍 Marchés")
        tabs.addTab(self._create_training_tab(), "🧠 Entraînement")
        tabs.addTab(self._create_report_tab(), "📊 Rapports")
        tabs.addTab(self._create_telegram_tab(), "📱 Telegram")
        tabs.addTab(self._create_config_tab(), "⚙️ Config")
        
        layout.addWidget(tabs)
        
        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("🎯 Prêt - Cliquez sur 'Analyser' pour démarrer")
    
    def _create_header(self) -> QWidget:
        """Crée le header"""
        header = QFrame()
        header.setStyleSheet("background-color: #1a1a2e; border-radius: 10px; padding: 10px;")
        layout = QHBoxLayout(header)
        
        # Titre
        title = QLabel("🎯 OPPORTUNITY SNIPER ULTRA v4.3")
        title.setFont(QFont("Segoe UI", 16, QFont.Weight.Bold))
        title.setStyleSheet("color: #00ff88;")
        layout.addWidget(title)
        
        layout.addStretch()
        
        # Boutons
        self.btn_analyze = QPushButton("🔍 ANALYSER")
        self.btn_analyze.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
        self.btn_analyze.setStyleSheet("""
            QPushButton {
                background-color: #00ff88;
                color: #000;
                padding: 10px 25px;
                border-radius: 5px;
            }
            QPushButton:hover { background-color: #00cc6a; }
        """)
        self.btn_analyze.clicked.connect(self._start_analysis)
        layout.addWidget(self.btn_analyze)
        
        self.btn_stop = QPushButton("⏹️ STOP")
        self.btn_stop.setStyleSheet("background-color: #ff4444; color: white; padding: 10px;")
        self.btn_stop.setEnabled(False)
        layout.addWidget(self.btn_stop)
        
        # Progress
        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximumWidth(250)
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: 2px solid #333;
                border-radius: 5px;
                text-align: center;
                background-color: #222;
            }
            QProgressBar::chunk { background-color: #00ff88; }
        """)
        layout.addWidget(self.progress_bar)
        
        self.progress_label = QLabel("Prêt")
        self.progress_label.setStyleSheet("color: #888;")
        layout.addWidget(self.progress_label)
        
        return header
    
    def _create_ml_models_panel(self) -> QWidget:
        """Crée le panneau des modèles ML - TOUJOURS VISIBLE"""
        panel = QGroupBox("🤖 MODÈLES MACHINE LEARNING - 7 Agents (5 PPO + 2 DQN)")
        panel.setStyleSheet("""
            QGroupBox {
                background-color: #12122a;
                border: 2px solid #00ff88;
                border-radius: 8px;
                margin-top: 10px;
                padding: 15px;
                font-weight: bold;
                font-size: 13px;
            }
            QGroupBox::title {
                color: #00ff88;
                subcontrol-origin: margin;
                left: 15px;
            }
        """)
        layout = QHBoxLayout(panel)
        
        # PPO Agents
        ppo_frame = QFrame()
        ppo_frame.setStyleSheet("background-color: #1a1a35; border-radius: 5px; padding: 5px;")
        ppo_layout = QVBoxLayout(ppo_frame)
        
        ppo_title = QLabel("🧠 PPO AGENTS (Proximal Policy Optimization)")
        ppo_title.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
        ppo_title.setStyleSheet("color: #9966ff;")
        ppo_layout.addWidget(ppo_title)
        
        # Table PPO
        self.ppo_table = QTableWidget()
        self.ppo_table.setColumnCount(6)
        self.ppo_table.setHorizontalHeaderLabels([
            "Agent", "Poids", "γ (Gamma)", "ε (Epsilon)", "LR", "Score"
        ])
        self.ppo_table.setRowCount(5)
        self.ppo_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.ppo_table.setMaximumHeight(180)
        ppo_layout.addWidget(self.ppo_table)
        
        layout.addWidget(ppo_frame)
        
        # DQN Agents
        dqn_frame = QFrame()
        dqn_frame.setStyleSheet("background-color: #1a1a35; border-radius: 5px; padding: 5px;")
        dqn_layout = QVBoxLayout(dqn_frame)
        
        dqn_title = QLabel("🎯 DQN AGENTS (Deep Q-Network)")
        dqn_title.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
        dqn_title.setStyleSheet("color: #ff9933;")
        dqn_layout.addWidget(dqn_title)
        
        # Table DQN
        self.dqn_table = QTableWidget()
        self.dqn_table.setColumnCount(6)
        self.dqn_table.setHorizontalHeaderLabels([
            "Agent", "Poids", "γ (Gamma)", "ε (Epsilon)", "LR", "Score"
        ])
        self.dqn_table.setRowCount(2)
        self.dqn_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.dqn_table.setMaximumHeight(100)
        dqn_layout.addWidget(self.dqn_table)
        
        layout.addWidget(dqn_frame)
        
        # Stats Ensemble
        stats_frame = QFrame()
        stats_frame.setStyleSheet("background-color: #1a1a35; border-radius: 5px; padding: 10px;")
        stats_layout = QVBoxLayout(stats_frame)
        
        stats_title = QLabel("📊 ENSEMBLE STATS")
        stats_title.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
        stats_title.setStyleSheet("color: #00ff88;")
        stats_layout.addWidget(stats_title)
        
        self.ml_stats_labels = {}
        stats_items = [
            ("total_signals", "Signaux générés:"),
            ("training_episodes", "Épisodes entraînés:"),
            ("avg_confidence", "Confiance moyenne:"),
            ("best_model", "Meilleur modèle:"),
        ]
        
        for key, label in stats_items:
            row = QHBoxLayout()
            lbl = QLabel(label)
            lbl.setStyleSheet("color: #888;")
            row.addWidget(lbl)
            val = QLabel("0")
            val.setStyleSheet("color: #00ff88; font-weight: bold;")
            row.addWidget(val)
            self.ml_stats_labels[key] = val
            stats_layout.addLayout(row)
        
        stats_layout.addStretch()
        layout.addWidget(stats_frame)
        
        return panel
    
    def _create_opportunities_tab(self) -> QWidget:
        """Tab opportunités avec scores ML détaillés"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # Filtres - Ligne 1
        filters = QHBoxLayout()
        
        filters.addWidget(QLabel("Signal:"))
        self.filter_signal = QComboBox()
        self.filter_signal.addItems(["Tous", "🚀 ACHAT FORT", "📈 ACHAT", "📉 VENTE", "🔻 VENTE FORTE"])
        self.filter_signal.currentIndexChanged.connect(self._filter_opportunities)
        filters.addWidget(self.filter_signal)
        
        filters.addWidget(QLabel("Marché:"))
        self.filter_market = QComboBox()
        self.filter_market.addItems(["Tous", "STOCK", "ETF", "CRYPTO", "COMMODITY", "FOREX", "INDEX", "REIT"])
        self.filter_market.currentIndexChanged.connect(self._filter_opportunities)
        filters.addWidget(self.filter_market)
        
        filters.addWidget(QLabel("Secteur:"))
        self.filter_sector = QComboBox()
        self.filter_sector.addItems([
            "Tous", "Gaming", "AI/Technology", "Healthcare", "Defense", 
            "Commodities/Mining", "Finance", "Energy", "Automotive",
            "E-Commerce", "Food/Beverage", "Real Estate", "Media/Entertainment",
            "Layer 1", "DeFi", "AI Crypto", "Gaming/Metaverse", "Altcoin"
        ])
        self.filter_sector.currentIndexChanged.connect(self._filter_opportunities)
        filters.addWidget(self.filter_sector)
        
        filters.addWidget(QLabel("Région:"))
        self.filter_region = QComboBox()
        self.filter_region.addItems([
            "Toutes", "USA", "FRANCE", "UK", "NETHERLANDS", "GERMANY", "JAPAN",
            "CHINA", "CANADA", "AUSTRALIA", "KOREA", "INDIA", "BRAZIL",
            "SPAIN", "ITALY", "SWITZERLAND", "GLOBAL"
        ])
        self.filter_region.currentIndexChanged.connect(self._filter_opportunities)
        filters.addWidget(self.filter_region)
        
        filters.addWidget(QLabel("Confiance:"))
        self.filter_confidence = QSlider(Qt.Orientation.Horizontal)
        self.filter_confidence.setRange(0, 100)
        self.filter_confidence.setValue(50)
        # Utiliser sliderReleased au lieu de valueChanged pour éviter le freeze
        self.filter_confidence.sliderReleased.connect(self._filter_opportunities)
        self.filter_confidence.valueChanged.connect(self._update_conf_label_only)
        filters.addWidget(self.filter_confidence)
        self.conf_label = QLabel("50%")
        filters.addWidget(self.conf_label)
        
        # Timer debounce pour les filtres
        self._filter_timer = QTimer()
        self._filter_timer.setSingleShot(True)
        self._filter_timer.timeout.connect(self._filter_opportunities)
        
        filters.addStretch()
        layout.addLayout(filters)
        
        # Splitter horizontal
        splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # Table opportunités avec scores ML
        table_widget = QWidget()
        table_layout = QVBoxLayout(table_widget)
        
        self.opportunities_table = QTableWidget()
        self.opportunities_table.setColumnCount(17)
        self.opportunities_table.setHorizontalHeaderLabels([
            "Nom", "Type", "Secteur", "Région", "Signal", "Confiance", "Prix", 
            "Target", "Stop", "R/R",
            "PPO1", "PPO2", "PPO3", "PPO4", "PPO5",
            "DQN1", "DQN2"
        ])
        self.opportunities_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.opportunities_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.opportunities_table.itemSelectionChanged.connect(self._on_opportunity_selected)
        table_layout.addWidget(self.opportunities_table)
        
        splitter.addWidget(table_widget)
        
        # Détails ML
        details_widget = QWidget()
        details_layout = QVBoxLayout(details_widget)
        
        details_group = QGroupBox("📋 Analyse ML Détaillée")
        details_inner = QVBoxLayout(details_group)
        self.details_text = QTextEdit()
        self.details_text.setReadOnly(True)
        self.details_text.setFont(QFont("Consolas", 9))
        details_inner.addWidget(self.details_text)
        details_layout.addWidget(details_group)
        
        splitter.addWidget(details_widget)
        splitter.setSizes([900, 400])
        
        layout.addWidget(splitter)
        
        return tab
    
    def _create_markets_tab(self) -> QWidget:
        """Tab marchés"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # Stats par marché
        stats_layout = QHBoxLayout()
        
        markets_info = [
            ("🇺🇸 USA", "usa_count"),
            ("🇫🇷 France", "france_count"),
            ("🇬🇧 UK", "uk_count"),
            ("🇳🇱 NL", "nl_count"),
            ("🇩🇪 DE", "de_count"),
            ("🇯🇵 JP", "jp_count"),
            ("📈 ETF", "etf_count"),
            ("🪙 Crypto", "crypto_count"),
            ("🥇 Commod", "commodity_count"),
            ("💱 Forex", "forex_count")
        ]
        
        self.market_labels = {}
        for name, key in markets_info:
            box = QFrame()
            box.setStyleSheet("background-color: #1a1a2e; border-radius: 5px; padding: 8px;")
            box_layout = QVBoxLayout(box)
            
            lbl_name = QLabel(name)
            lbl_name.setStyleSheet("color: #888; font-size: 10px;")
            lbl_name.setAlignment(Qt.AlignmentFlag.AlignCenter)
            box_layout.addWidget(lbl_name)
            
            lbl_count = QLabel("0")
            lbl_count.setFont(QFont("Segoe UI", 14, QFont.Weight.Bold))
            lbl_count.setStyleSheet("color: #00ff88;")
            lbl_count.setAlignment(Qt.AlignmentFlag.AlignCenter)
            box_layout.addWidget(lbl_count)
            self.market_labels[key] = lbl_count
            
            stats_layout.addWidget(box)
        
        layout.addLayout(stats_layout)
        
        # Table
        self.markets_table = QTableWidget()
        self.markets_table.setColumnCount(10)
        self.markets_table.setHorizontalHeaderLabels([
            "Ticker", "Nom", "Prix", "Δ24h", "Δ7j", 
            "Volume", "Cap", "Marché", "Région", "Momentum"
        ])
        self.markets_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.markets_table)
        
        return tab
    
    def _create_training_tab(self) -> QWidget:
        """Tab entraînement ML"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # Config
        config_group = QGroupBox("⚙️ Configuration Entraînement")
        config_layout = QGridLayout(config_group)
        
        config_layout.addWidget(QLabel("Épisodes:"), 0, 0)
        self.training_episodes = QSpinBox()
        self.training_episodes.setRange(10, 1000)
        self.training_episodes.setValue(100)
        self.training_episodes.setSingleStep(10)
        config_layout.addWidget(self.training_episodes, 0, 1)
        
        self.btn_train = QPushButton("🧠 ENTRAÎNER LES 7 MODÈLES")
        self.btn_train.setStyleSheet("background-color: #9933ff; color: white; padding: 15px; font-size: 13px;")
        self.btn_train.clicked.connect(self._start_training)
        config_layout.addWidget(self.btn_train, 1, 0, 1, 2)
        
        btn_row = QHBoxLayout()
        self.btn_save_model = QPushButton("💾 Sauvegarder")
        self.btn_save_model.clicked.connect(self._save_model)
        btn_row.addWidget(self.btn_save_model)
        
        self.btn_load_model = QPushButton("📂 Charger")
        self.btn_load_model.clicked.connect(self._load_model)
        btn_row.addWidget(self.btn_load_model)
        config_layout.addLayout(btn_row, 2, 0, 1, 2)
        
        layout.addWidget(config_group)
        
        # Stats détaillées par modèle
        models_group = QGroupBox("📊 Performance des Modèles")
        models_layout = QVBoxLayout(models_group)
        
        self.training_models_table = QTableWidget()
        self.training_models_table.setColumnCount(7)
        self.training_models_table.setHorizontalHeaderLabels([
            "Modèle", "Type", "Poids", "Loss", "Entropy/Q", "Episodes", "Status"
        ])
        self.training_models_table.setRowCount(7)
        self.training_models_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        models_layout.addWidget(self.training_models_table)
        
        layout.addWidget(models_group)
        
        # Log
        log_group = QGroupBox("📝 Log Entraînement")
        log_layout = QVBoxLayout(log_group)
        self.training_log = QTextEdit()
        self.training_log.setReadOnly(True)
        self.training_log.setFont(QFont("Consolas", 9))
        log_layout.addWidget(self.training_log)
        layout.addWidget(log_group)
        
        return tab
    
    def _create_report_tab(self) -> QWidget:
        """Tab rapports avec scores ML"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # Boutons - Ligne 1
        btn_layout = QHBoxLayout()
        
        btn_generate = QPushButton("📊 Rapport ML Complet")
        btn_generate.setStyleSheet("background-color: #00ff88; color: #000; padding: 10px;")
        btn_generate.clicked.connect(self._generate_report)
        btn_layout.addWidget(btn_generate)
        
        btn_models = QPushButton("🤖 Rapport Modèles")
        btn_models.clicked.connect(self._generate_models_report)
        btn_layout.addWidget(btn_models)
        
        btn_export = QPushButton("💾 Export CSV")
        btn_export.clicked.connect(self._export_csv)
        btn_layout.addWidget(btn_export)
        
        btn_export_report = QPushButton("📄 Export TXT")
        btn_export_report.clicked.connect(self._export_report)
        btn_layout.addWidget(btn_export_report)
        
        btn_layout.addStretch()
        layout.addLayout(btn_layout)
        
        # Boutons - Ligne 2 (Nouvelles fonctionnalités)
        btn_layout2 = QHBoxLayout()
        
        btn_pdf_guide = QPushButton("📕 Guide PDF (عربي)")
        btn_pdf_guide.setStyleSheet("background-color: #4CAF50; color: white; padding: 10px; font-weight: bold;")
        btn_pdf_guide.clicked.connect(self._generate_pdf_guide)
        btn_layout2.addWidget(btn_pdf_guide)
        
        btn_pdf_signals = QPushButton("📄 PDF Signaux")
        btn_pdf_signals.setStyleSheet("background-color: #2196F3; color: white; padding: 10px;")
        btn_pdf_signals.clicked.connect(self._generate_pdf_signals)
        btn_layout2.addWidget(btn_pdf_signals)
        
        btn_news = QPushButton("📰 Analyser News")
        btn_news.setStyleSheet("background-color: #FF9800; color: white; padding: 10px;")
        btn_news.clicked.connect(self._analyze_selected_news)
        btn_layout2.addWidget(btn_news)
        
        btn_layout2.addStretch()
        layout.addLayout(btn_layout2)
        
        # Rapport
        self.report_text = QTextEdit()
        self.report_text.setReadOnly(True)
        self.report_text.setFont(QFont("Consolas", 10))
        layout.addWidget(self.report_text)
        
        return tab
    
    def _create_config_tab(self) -> QWidget:
        """Tab configuration"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # Scroll pour tout le contenu
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_content = QWidget()
        scroll_layout = QVBoxLayout(scroll_content)
        
        # ========== SECTEURS ==========
        sectors_group = QGroupBox("📊 SECTEURS (Tous les secteurs couverts)")
        sectors_layout = QGridLayout(sectors_group)
        
        self.sector_checks = {}
        sectors = [
            ('gaming', '🎮 Gaming', True),
            ('ai_tech', '🤖 IA & Tech', True),
            ('healthcare', '💊 Santé', True),
            ('defense', '🛡️ Défense/Armement', True),
            ('commodities_stocks', '⛏️ Matières Premières', True),
        ]
        
        for i, (key, label, default) in enumerate(sectors):
            cb = QCheckBox(label)
            cb.setChecked(default)
            self.sector_checks[key] = cb
            sectors_layout.addWidget(cb, i // 3, i % 3)
        
        scroll_layout.addWidget(sectors_group)
        
        # ========== PAYS ==========
        countries_group = QGroupBox("🌍 PAYS (15 pays couverts)")
        countries_layout = QGridLayout(countries_group)
        
        self.country_checks = {}
        countries = [
            ('usa', '🇺🇸 USA', True),
            ('france', '🇫🇷 France', True),
            ('uk', '🇬🇧 UK', True),
            ('germany', '🇩🇪 Allemagne', True),
            ('netherlands', '🇳🇱 Pays-Bas', True),
            ('japan', '🇯🇵 Japon', True),
            ('china', '🇨🇳 Chine', True),
            ('canada', '🇨🇦 Canada', True),
            ('australia', '🇦🇺 Australie', True),
            ('korea', '🇰🇷 Corée du Sud', True),
            ('india', '🇮🇳 Inde', True),
            ('brazil', '🇧🇷 Brésil', True),
            ('spain', '🇪🇸 Espagne', True),
            ('italy', '🇮🇹 Italie', True),
            ('switzerland', '🇨🇭 Suisse', True),
        ]
        
        for i, (key, label, default) in enumerate(countries):
            cb = QCheckBox(label)
            cb.setChecked(default)
            self.country_checks[key] = cb
            countries_layout.addWidget(cb, i // 5, i % 5)
        
        scroll_layout.addWidget(countries_group)
        
        # ========== MARCHÉS ==========
        markets_group = QGroupBox("📈 TYPES DE MARCHÉS")
        markets_layout = QGridLayout(markets_group)
        
        self.market_checks = {}
        markets = [
            ('etfs', '📈 ETFs (100+)', True),
            ('indices', '📊 Indices Mondiaux', True),
            ('commodities', '🥇 Commodités Futures', True),
            ('forex', '💱 Forex (40+ paires)', True),
            ('crypto', '🪙 Crypto (250+ coins)', True),
        ]
        
        for i, (key, label, default) in enumerate(markets):
            cb = QCheckBox(label)
            cb.setChecked(default)
            self.market_checks[key] = cb
            markets_layout.addWidget(cb, i // 3, i % 3)
        
        scroll_layout.addWidget(markets_group)
        
        # ML Config
        ml_group = QGroupBox("🧠 Paramètres ML")
        ml_layout = QGridLayout(ml_group)
        
        ml_layout.addWidget(QLabel("Confiance min:"), 0, 0)
        self.min_confidence = QDoubleSpinBox()
        self.min_confidence.setRange(0, 1)
        self.min_confidence.setValue(0.5)
        self.min_confidence.setSingleStep(0.05)
        ml_layout.addWidget(self.min_confidence, 0, 1)
        
        scroll_layout.addWidget(ml_group)
        
        # Auto-refresh
        refresh_group = QGroupBox("🔄 Auto-refresh")
        refresh_layout = QHBoxLayout(refresh_group)
        
        refresh_layout.addWidget(QLabel("Intervalle (min):"))
        self.refresh_interval = QSpinBox()
        self.refresh_interval.setRange(1, 60)
        self.refresh_interval.setValue(5)
        refresh_layout.addWidget(self.refresh_interval)
        
        self.btn_toggle_refresh = QPushButton("▶ Démarrer")
        self.btn_toggle_refresh.setStyleSheet("background-color: #00aa55; color: white; font-weight: bold;")
        self.btn_toggle_refresh.clicked.connect(self._toggle_auto_refresh)
        refresh_layout.addWidget(self.btn_toggle_refresh)
        
        self.refresh_status_label = QLabel("⏸ Arrêté")
        self.refresh_status_label.setStyleSheet("color: #ff6666;")
        refresh_layout.addWidget(self.refresh_status_label)
        
        scroll_layout.addWidget(refresh_group)
        
        # ========== Résumé couverture ==========
        coverage_group = QGroupBox("📊 RÉSUMÉ COUVERTURE DATA v5.0 MEGA")
        coverage_layout = QVBoxLayout(coverage_group)
        
        coverage_text = QTextEdit()
        coverage_text.setReadOnly(True)
        coverage_text.setMaximumHeight(250)
        coverage_text.setFont(QFont("Consolas", 9))
        coverage_text.setHtml("""
        <div style='color: #00ff88;'>
        <b>🚀 ULTRA DATA FETCHER v5.0 MEGA</b><br><br>
        <b>📊 SECTEURS (12):</b><br>
        • 🎮 Gaming (EA, Activision, Nintendo, Ubisoft...)<br>
        • 🤖 IA & Tech (NVDA, AMD, GOOGL, MSFT, META, PLTR...)<br>
        • 💊 Santé (JNJ, PFE, ABBV, MRK, MRNA, BNTX...)<br>
        • 🛡️ Défense (LMT, RTX, NOC, GD, BA, Thales...)<br>
        • ⛏️ Matières Premières (NEM, GOLD, FCX, VALE, MP...)<br>
        • 🏦 Finance (JPM, BAC, GS, V, MA, COIN...)<br>
        • ⚡ Énergie (XOM, CVX, NEE, ENPH, FSLR, PLUG...)<br>
        • 🚗 Auto (TSLA, GM, F, RIVN, NIO, LCID...)<br>
        • 📦 E-Commerce (AMZN, SHOP, EBAY, BABA, JD...)<br>
        • 🍔 Food (KO, PEP, MCD, SBUX, CMG...)<br>
        • 🏠 REITs (AMT, PLD, SPG, O, EQIX...)<br>
        • 🎬 Média (DIS, NFLX, CMCSA, SPOT...)<br><br>
        
        <b>🌍 PAYS (15):</b><br>
        🇺🇸 USA (500+) | 🇫🇷 France (50+) | 🇬🇧 UK (50+) | 🇩🇪 Allemagne (40+) |<br>
        🇳🇱 Pays-Bas (25+) | 🇯🇵 Japon (50+) | 🇨🇳 Chine (50+) | 🇨🇦 Canada (30+) |<br>
        🇦🇺 Australie (25+) | 🇰🇷 Corée (20+) | 🇮🇳 Inde (20+) | 🇧🇷 Brésil (15+) |<br>
        🇪🇸 Espagne (20+) | 🇮🇹 Italie (20+) | 🇨🇭 Suisse (25+)<br><br>
        
        <b>📈 MARCHÉS:</b><br>
        • 📈 100+ ETFs (SPY, QQQ, Sectoriels, Gaming, IA, Santé, Défense...)<br>
        • 📊 25+ Indices mondiaux (S&P500, Nasdaq, DAX, CAC40, Nikkei...)<br>
        • 🥇 25+ Commodités (Or, Argent, Pétrole WTI/Brent, Gaz, Café, Blé...)<br>
        • 💱 40+ paires Forex (Majors, Cross, Émergents)<br>
        • 🪙 250+ Crypto (BTC, ETH, SOL, et tous les altcoins via CoinGecko)<br><br>
        
        <b style='color: #ffaa00;'>TOTAL: 1200+ ACTIFS UNIQUES</b>
        </div>
        """)
        coverage_layout.addWidget(coverage_text)
        
        scroll_layout.addWidget(coverage_group)
        scroll_layout.addStretch()
        
        scroll.setWidget(scroll_content)
        layout.addWidget(scroll)
        
        return tab
    
    def _create_telegram_tab(self) -> QWidget:
        """Tab Telegram pour envoi des opportunités"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # ========== CONFIGURATION ==========
        config_group = QGroupBox("📱 Configuration Telegram")
        config_group.setStyleSheet("""
            QGroupBox {
                background-color: #1a1a35;
                border: 2px solid #0088cc;
                border-radius: 8px;
                font-weight: bold;
                font-size: 13px;
            }
            QGroupBox::title { color: #0088cc; }
        """)
        config_layout = QGridLayout(config_group)
        
        # Bot Token
        config_layout.addWidget(QLabel("🔑 Bot Token:"), 0, 0)
        self.telegram_token = QLineEdit()
        self.telegram_token.setPlaceholderText("Entrez votre Bot Token Telegram...")
        self.telegram_token.setEchoMode(QLineEdit.EchoMode.Password)
        if self.telegram_bot:
            self.telegram_token.setText(self.telegram_bot.config.bot_token)
        config_layout.addWidget(self.telegram_token, 0, 1, 1, 2)
        
        # Chat ID
        config_layout.addWidget(QLabel("💬 Chat ID:"), 1, 0)
        self.telegram_chat_id = QLineEdit()
        self.telegram_chat_id.setPlaceholderText("Entrez votre Chat ID...")
        if self.telegram_bot:
            self.telegram_chat_id.setText(self.telegram_bot.config.chat_id)
        config_layout.addWidget(self.telegram_chat_id, 1, 1)
        
        # Bouton pour récupérer automatiquement le Chat ID
        btn_auto_chat_id = QPushButton("🔍 Auto-Détection")
        btn_auto_chat_id.setToolTip("Récupère automatiquement votre Chat ID.\nEnvoyez d'abord /start à votre bot sur Telegram!")
        btn_auto_chat_id.setStyleSheet("background-color: #9b59b6; color: white;")
        btn_auto_chat_id.clicked.connect(self._auto_detect_chat_id)
        config_layout.addWidget(btn_auto_chat_id, 1, 2)
        
        # Boutons de configuration
        btn_save_config = QPushButton("💾 Sauvegarder Config")
        btn_save_config.clicked.connect(self._save_telegram_config)
        config_layout.addWidget(btn_save_config, 2, 0)
        
        btn_test = QPushButton("🔌 Tester Connexion")
        btn_test.setStyleSheet("background-color: #0088cc; color: white;")
        btn_test.clicked.connect(self._test_telegram)
        config_layout.addWidget(btn_test, 2, 1)
        
        self.telegram_status = QLabel("⚪ Non configuré")
        self.telegram_status.setStyleSheet("color: #888; font-weight: bold;")
        config_layout.addWidget(self.telegram_status, 2, 2)
        
        layout.addWidget(config_group)
        
        # ========== OPTIONS D'ENVOI ==========
        options_group = QGroupBox("📤 Options d'Envoi")
        options_layout = QGridLayout(options_group)
        
        # Types de signaux à envoyer
        options_layout.addWidget(QLabel("📊 Types de signaux à envoyer:"), 0, 0, 1, 4)
        
        self.tg_send_strong_buy = QCheckBox("🚀 Achats Forts")
        self.tg_send_strong_buy.setChecked(True)
        options_layout.addWidget(self.tg_send_strong_buy, 1, 0)
        
        self.tg_send_buy = QCheckBox("📈 Achats")
        self.tg_send_buy.setChecked(True)
        options_layout.addWidget(self.tg_send_buy, 1, 1)
        
        self.tg_send_sell = QCheckBox("📉 Ventes")
        self.tg_send_sell.setChecked(False)
        options_layout.addWidget(self.tg_send_sell, 1, 2)
        
        self.tg_send_strong_sell = QCheckBox("🔻 Ventes Fortes")
        self.tg_send_strong_sell.setChecked(False)
        options_layout.addWidget(self.tg_send_strong_sell, 1, 3)
        
        # Confiance minimum
        options_layout.addWidget(QLabel("📈 Confiance minimum:"), 2, 0)
        self.tg_min_confidence = QSlider(Qt.Orientation.Horizontal)
        self.tg_min_confidence.setRange(0, 100)
        self.tg_min_confidence.setValue(60)
        self.tg_min_confidence.valueChanged.connect(self._update_tg_conf_label)
        options_layout.addWidget(self.tg_min_confidence, 2, 1, 1, 2)
        self.tg_conf_label = QLabel("60%")
        options_layout.addWidget(self.tg_conf_label, 2, 3)
        
        # Options supplémentaires
        self.tg_group_messages = QCheckBox("📦 Grouper les messages")
        self.tg_group_messages.setChecked(True)
        options_layout.addWidget(self.tg_group_messages, 3, 0, 1, 2)
        
        self.tg_send_reports = QCheckBox("📊 Envoyer les rapports")
        self.tg_send_reports.setChecked(True)
        options_layout.addWidget(self.tg_send_reports, 3, 2, 1, 2)
        
        # ========== ENVOI AUTOMATIQUE ==========
        self.tg_auto_send = QCheckBox("🚀 ENVOI AUTOMATIQUE après analyse")
        self.tg_auto_send.setChecked(True)
        self.tg_auto_send.setStyleSheet("color: #00ff88; font-weight: bold; font-size: 12px;")
        self.tg_auto_send.setToolTip("Envoie automatiquement les opportunités sur Telegram après chaque analyse")
        options_layout.addWidget(self.tg_auto_send, 4, 0, 1, 4)
        
        layout.addWidget(options_group)
        
        # ========== ACTIONS ==========
        actions_group = QGroupBox("⚡ Actions Rapides")
        actions_layout = QHBoxLayout(actions_group)
        
        btn_send_all = QPushButton("📤 Envoyer Toutes les Opportunités")
        btn_send_all.setStyleSheet("background-color: #00ff88; color: #000; padding: 15px; font-size: 14px; font-weight: bold;")
        btn_send_all.clicked.connect(self._send_all_to_telegram)
        actions_layout.addWidget(btn_send_all)
        
        btn_send_top = QPushButton("🏆 Envoyer TOP 10")
        btn_send_top.setStyleSheet("background-color: #9933ff; color: white; padding: 15px;")
        btn_send_top.clicked.connect(self._send_top_to_telegram)
        actions_layout.addWidget(btn_send_top)
        
        btn_send_report = QPushButton("📊 Envoyer Rapport")
        btn_send_report.setStyleSheet("background-color: #ff9800; color: white; padding: 15px;")
        btn_send_report.clicked.connect(self._send_report_to_telegram)
        actions_layout.addWidget(btn_send_report)
        
        layout.addWidget(actions_group)
        
        # ========== HISTORIQUE ==========
        history_group = QGroupBox("📝 Historique des Envois")
        history_layout = QVBoxLayout(history_group)
        
        self.telegram_log = QTextEdit()
        self.telegram_log.setReadOnly(True)
        self.telegram_log.setFont(QFont("Consolas", 9))
        self.telegram_log.setMaximumHeight(200)
        self.telegram_log.append("📱 Bot Telegram prêt à l'emploi")
        self.telegram_log.append("1. Configurez votre Bot Token et Chat ID")
        self.telegram_log.append("2. Testez la connexion")
        self.telegram_log.append("3. Lancez une analyse puis envoyez les opportunités!")
        history_layout.addWidget(self.telegram_log)
        
        layout.addWidget(history_group)
        
        # ========== AIDE ==========
        help_group = QGroupBox("❓ Comment configurer Telegram")
        help_layout = QVBoxLayout(help_group)
        
        help_text = QTextEdit()
        help_text.setReadOnly(True)
        help_text.setMaximumHeight(150)
        help_text.setHtml("""
        <div style='color: #aaa; font-size: 11px;'>
        <b style='color: #0088cc;'>📱 ÉTAPES DE CONFIGURATION:</b><br><br>
        <b>1. Créer un Bot Telegram:</b><br>
        &nbsp;&nbsp;&nbsp;• Ouvrez Telegram et cherchez @BotFather<br>
        &nbsp;&nbsp;&nbsp;• Envoyez /newbot et suivez les instructions<br>
        &nbsp;&nbsp;&nbsp;• Copiez le TOKEN fourni<br><br>
        <b>2. Obtenir votre Chat ID:</b><br>
        &nbsp;&nbsp;&nbsp;• Cherchez @userinfobot sur Telegram<br>
        &nbsp;&nbsp;&nbsp;• Envoyez /start<br>
        &nbsp;&nbsp;&nbsp;• Copiez votre ID<br><br>
        <b>3. Pour un groupe:</b><br>
        &nbsp;&nbsp;&nbsp;• Ajoutez votre bot au groupe<br>
        &nbsp;&nbsp;&nbsp;• Cherchez @getidsbot et ajoutez-le au groupe<br>
        &nbsp;&nbsp;&nbsp;• Le Chat ID du groupe sera affiché (commence par -)<br>
        </div>
        """)
        help_layout.addWidget(help_text)
        
        layout.addWidget(help_group)
        layout.addStretch()
        
        # Charger config si disponible
        self._load_telegram_config()
        
        return tab
    
    def _update_tg_conf_label(self, value):
        self.tg_conf_label.setText(f"{value}%")
    
    def _save_telegram_config(self):
        """Sauvegarde la configuration Telegram"""
        if not self.telegram_bot:
            QMessageBox.warning(self, "Erreur", "Module Telegram non disponible!")
            return
        
        token = self.telegram_token.text().strip()
        chat_id = self.telegram_chat_id.text().strip()
        
        self.telegram_bot.configure(token, chat_id)
        
        # Options
        self.telegram_bot.config.send_strong_buy = self.tg_send_strong_buy.isChecked()
        self.telegram_bot.config.send_buy = self.tg_send_buy.isChecked()
        self.telegram_bot.config.send_sell = self.tg_send_sell.isChecked()
        self.telegram_bot.config.send_strong_sell = self.tg_send_strong_sell.isChecked()
        self.telegram_bot.config.min_confidence = self.tg_min_confidence.value() / 100
        self.telegram_bot.config.group_messages = self.tg_group_messages.isChecked()
        self.telegram_bot.config.send_reports = self.tg_send_reports.isChecked()
        
        self.telegram_bot.save_config()
        
        self.telegram_log.append(f"✅ Configuration sauvegardée!")
        QMessageBox.information(self, "OK", "Configuration Telegram sauvegardée!")
    
    def _load_telegram_config(self):
        """Charge la configuration Telegram"""
        if not self.telegram_bot:
            return
        
        if self.telegram_bot.config.bot_token:
            self.telegram_token.setText(self.telegram_bot.config.bot_token)
        if self.telegram_bot.config.chat_id:
            self.telegram_chat_id.setText(self.telegram_bot.config.chat_id)
        
        self.tg_send_strong_buy.setChecked(self.telegram_bot.config.send_strong_buy)
        self.tg_send_buy.setChecked(self.telegram_bot.config.send_buy)
        self.tg_send_sell.setChecked(self.telegram_bot.config.send_sell)
        self.tg_send_strong_sell.setChecked(self.telegram_bot.config.send_strong_sell)
        self.tg_min_confidence.setValue(int(self.telegram_bot.config.min_confidence * 100))
        self.tg_group_messages.setChecked(self.telegram_bot.config.group_messages)
        self.tg_send_reports.setChecked(self.telegram_bot.config.send_reports)
        
        if self.telegram_bot.is_configured():
            self.telegram_status.setText("🟢 Configuré")
            self.telegram_status.setStyleSheet("color: #00ff88; font-weight: bold;")
    
    def _auto_detect_chat_id(self):
        """Récupère automatiquement le Chat ID depuis Telegram"""
        if not self.telegram_bot:
            QMessageBox.warning(self, "Erreur", "Module Telegram non disponible!")
            return
        
        # Récupérer le token actuel
        token = self.telegram_token.text().strip()
        
        if not token:
            QMessageBox.warning(
                self, "Token Requis", 
                "📝 Entrez d'abord votre Bot Token!\n\n"
                "Pour obtenir un token:\n"
                "1. Ouvrez Telegram et cherchez @BotFather\n"
                "2. Envoyez /newbot et suivez les instructions\n"
                "3. Copiez le token fourni ici"
            )
            return
        
        self.telegram_log.append("🔍 Recherche automatique du Chat ID...")
        self.telegram_status.setText("🔄 Recherche...")
        self.telegram_status.setStyleSheet("color: #f39c12; font-weight: bold;")
        
        # Appeler la méthode d'auto-détection
        result = self.telegram_bot.get_chat_id_auto(token)
        
        if result.get('success'):
            chat_id = result.get('chat_id', '')
            self.telegram_chat_id.setText(chat_id)
            
            # Afficher les infos
            user_info = f"{result.get('first_name', '')} {result.get('last_name', '')}".strip()
            username = result.get('username', '')
            chat_type = result.get('type', 'private')
            
            self.telegram_log.append(f"✅ Chat ID trouvé: {chat_id}")
            self.telegram_log.append(f"👤 Utilisateur: {user_info}")
            if username:
                self.telegram_log.append(f"📱 Username: @{username}")
            self.telegram_log.append(f"📋 Type: {chat_type}")
            
            self.telegram_status.setText("🟢 Chat ID détecté!")
            self.telegram_status.setStyleSheet("color: #00ff88; font-weight: bold;")
            
            # Si plusieurs chats trouvés, les afficher
            all_chats = result.get('all_chats', [])
            if len(all_chats) > 1:
                self.telegram_log.append(f"\n📋 {len(all_chats)} chats trouvés:")
                for i, chat in enumerate(all_chats, 1):
                    name = chat.get('first_name') or chat.get('title', 'Chat')
                    self.telegram_log.append(f"  {i}. {name} (ID: {chat['chat_id']})")
                self.telegram_log.append("💡 Le plus récent a été sélectionné.")
            
            QMessageBox.information(
                self, "Chat ID Trouvé! ✅",
                f"Chat ID: {chat_id}\n"
                f"Utilisateur: {user_info}\n"
                f"Username: @{username}\n\n"
                "Cliquez sur 'Sauvegarder Config' puis 'Tester Connexion'"
            )
        else:
            error = result.get('error', 'Erreur inconnue')
            instruction = result.get('instruction', '')
            
            self.telegram_log.append(f"❌ Erreur: {error}")
            if instruction:
                self.telegram_log.append(f"💡 {instruction}")
            
            self.telegram_status.setText("⚠️ Chat ID non trouvé")
            self.telegram_status.setStyleSheet("color: #f39c12; font-weight: bold;")
            
            msg = f"❌ {error}\n\n"
            if instruction:
                msg += f"📝 Instructions:\n{instruction}"
            else:
                msg += ("📝 Instructions:\n"
                       "1. Ouvrez Telegram\n"
                       "2. Cherchez votre bot\n"
                       "3. Cliquez START ou envoyez /start\n"
                       "4. Revenez ici et réessayez")
            
            QMessageBox.warning(self, "Chat ID Non Trouvé", msg)
    
    def _test_telegram(self):
        """Teste la connexion Telegram"""
        if not self.telegram_bot:
            QMessageBox.warning(self, "Erreur", "Module Telegram non disponible!")
            return
        
        # Sauvegarder d'abord
        self._save_telegram_config()
        
        if not self.telegram_bot.is_configured():
            QMessageBox.warning(self, "Erreur", "Configurez d'abord le Token et Chat ID!")
            return
        
        self.telegram_log.append("🔌 Test de connexion en cours...")
        result = self.telegram_bot.test_connection()
        
        if result['success']:
            self.telegram_status.setText(f"🟢 Connecté ({result.get('bot_username', '')})")
            self.telegram_status.setStyleSheet("color: #00ff88; font-weight: bold;")
            self.telegram_log.append(f"✅ Connexion réussie! Bot: @{result.get('bot_username', 'Unknown')}")
            
            # Envoyer un message de test
            success = self.telegram_bot.send_alert(
                "🔌 Test de Connexion",
                "✅ Connexion réussie!\n\nOpportunity Sniper ULTRA v5.0 est prêt à envoyer des opportunités."
            )
            if success:
                self.telegram_log.append("📤 Message de test envoyé!")
                QMessageBox.information(self, "Succès", 
                    f"Connexion réussie!\nBot: @{result.get('bot_username', '')}\n\nUn message de test a été envoyé sur Telegram.")
        else:
            self.telegram_status.setText("🔴 Erreur")
            self.telegram_status.setStyleSheet("color: #ff4444; font-weight: bold;")
            self.telegram_log.append(f"❌ Erreur: {result.get('error', 'Inconnue')}")
            QMessageBox.warning(self, "Erreur", f"Échec de connexion:\n{result.get('error', 'Erreur inconnue')}")
    
    def _auto_send_to_telegram(self, signals: list):
        """
        🚀 ENVOI AUTOMATIQUE des opportunités sur Telegram après analyse
        Envoie automatiquement les signaux STRONG_BUY et BUY si configuré
        """
        # Vérifier si l'envoi automatique est activé
        if not hasattr(self, 'tg_auto_send') or not self.tg_auto_send.isChecked():
            return
        
        # Vérifier si Telegram est configuré
        if not self.telegram_bot or not self.telegram_bot.is_configured():
            return
        
        if not signals:
            return
        
        # Filtrer les signaux selon les préférences
        min_conf = self.tg_min_confidence.value() / 100.0
        
        filtered_signals = []
        for sig in signals:
            # Vérifier la confiance minimum
            if sig.confidence < min_conf:
                continue
            
            # Vérifier le type de signal
            if sig.signal_type == SignalType.STRONG_BUY and self.tg_send_strong_buy.isChecked():
                filtered_signals.append(sig)
            elif sig.signal_type == SignalType.BUY and self.tg_send_buy.isChecked():
                filtered_signals.append(sig)
            elif sig.signal_type == SignalType.SELL and self.tg_send_sell.isChecked():
                filtered_signals.append(sig)
            elif sig.signal_type == SignalType.STRONG_SELL and self.tg_send_strong_sell.isChecked():
                filtered_signals.append(sig)
        
        if not filtered_signals:
            self.telegram_log.append("⚠️ Auto-envoi: Aucun signal correspondant aux critères")
            return
        
        # Préparer les données
        signals_data = []
        for sig in filtered_signals:
            market_data = sig.analysis.get('market_data', {})
            ml_details = sig.analysis.get('ml_details', {})
            agent_preds = ml_details.get('agent_predictions', [])
            
            # Extraire les scores PPO et DQN
            ppo_scores = []
            dqn_scores = []
            for pred in agent_preds:
                if pred.get('type') == 'PPO':
                    ppo_scores.append(pred.get('confidence', 0) * 100)
                elif pred.get('type') == 'DQN':
                    dqn_scores.append(pred.get('confidence', 0) * 100)
            
            signal_data = {
                'asset': sig.asset_name,
                'type': sig.asset_type,
                'signal': sig.signal_type.value,
                'confidence': sig.confidence * 100,
                'entry_price': sig.entry_price,
                'target_price': sig.target_price,
                'stop_loss': sig.stop_loss,
                'risk_reward': sig.risk_reward,
                'price': market_data.get('price', sig.entry_price),
                'change_24h': market_data.get('change_24h', 0),
                'volume': market_data.get('volume', 0),
                'region': market_data.get('region', ''),
                'sector': market_data.get('sector', ''),
                'ppo_scores': ppo_scores,
                'dqn_scores': dqn_scores,
                'ml_score': ml_details.get('ml_score', 0),
                'consensus': ml_details.get('consensus', ''),
            }
            signals_data.append(signal_data)
        
        # Envoyer sur Telegram
        try:
            self.telegram_log.append(f"🚀 Auto-envoi: {len(signals_data)} signaux...")
            sent = self.telegram_bot.send_opportunities_batch(signals_data)
            self.telegram_log.append(f"✅ Auto-envoi: {sent} messages envoyés!")
            
            # Envoyer un rapport si l'option est activée
            if self.tg_send_reports.isChecked():
                strong_buys = len([s for s in filtered_signals if s.signal_type == SignalType.STRONG_BUY])
                buys = len([s for s in filtered_signals if s.signal_type == SignalType.BUY])
                avg_conf = np.mean([s.confidence for s in filtered_signals]) * 100
                
                stats = {
                    'total': len(filtered_signals),
                    'strong_buys': strong_buys,
                    'buys': buys,
                    'avg_confidence': avg_conf,
                }
                self.telegram_bot.send_report(filtered_signals, stats)
                self.telegram_log.append("📊 Rapport automatique envoyé!")
                
        except Exception as e:
            self.telegram_log.append(f"❌ Auto-envoi erreur: {str(e)}")
    
    def _send_all_to_telegram(self):
        """Envoie toutes les opportunités sur Telegram avec scores ML"""
        if not self.telegram_bot:
            QMessageBox.warning(self, "Erreur", "Module Telegram non disponible!")
            return
        
        if not self.telegram_bot.is_configured():
            QMessageBox.warning(self, "Erreur", "Configurez d'abord Telegram!")
            return
        
        if not self.current_signals:
            QMessageBox.warning(self, "Erreur", "Aucun signal! Lancez d'abord une analyse.")
            return
        
        # Préparer les signaux avec scores ML
        signals_data = []
        for sig in self.current_signals:
            market_data = sig.analysis.get('market_data', {})
            ml_details = sig.analysis.get('ml_details', {})
            agent_preds = ml_details.get('agent_predictions', [])
            
            # Extraire les scores PPO et DQN
            ppo_scores = []
            dqn_scores = []
            for pred in agent_preds:
                if pred.get('type') == 'PPO':
                    ppo_scores.append(pred.get('confidence', 0) * 100)
                elif pred.get('type') == 'DQN':
                    dqn_scores.append(pred.get('confidence', 0) * 100)
            
            signals_data.append({
                'name': sig.asset_name,
                'type': sig.asset_type,
                'signal': sig.signal_type.value if hasattr(sig.signal_type, 'value') else str(sig.signal_type),
                'confidence': sig.confidence,
                'price': sig.entry_price,
                'target': sig.target_price,
                'stop_loss': sig.stop_loss,
                'risk_reward': sig.risk_reward,
                'sector': market_data.get('sector', ''),
                'region': market_data.get('region', ''),
                'ml_scores': {
                    'ppo': ppo_scores,
                    'dqn': dqn_scores
                }
            })
        
        self.telegram_log.append(f"📤 Envoi de {len(signals_data)} signaux avec scores ML...")
        
        sent = self.telegram_bot.send_opportunities_batch(signals_data)
        
        self.telegram_log.append(f"✅ {sent} opportunités envoyées sur Telegram!")
        self.status_bar.showMessage(f"📱 {sent} opportunités envoyées sur Telegram")
        
        QMessageBox.information(self, "Envoyé", f"{sent} opportunités envoyées sur Telegram!")
    
    def _send_top_to_telegram(self):
        """Envoie le TOP 10 sur Telegram avec scores ML"""
        if not self.telegram_bot or not self.telegram_bot.is_configured():
            QMessageBox.warning(self, "Erreur", "Configurez d'abord Telegram!")
            return
        
        if not self.current_signals:
            QMessageBox.warning(self, "Erreur", "Aucun signal! Lancez d'abord une analyse.")
            return
        
        # TOP 10 par confiance
        buy_signals = [s for s in self.current_signals 
                      if s.signal_type in [SignalType.STRONG_BUY, SignalType.BUY]]
        buy_signals.sort(key=lambda x: x.confidence, reverse=True)
        top_10 = buy_signals[:10]
        
        signals_data = []
        for sig in top_10:
            market_data = sig.analysis.get('market_data', {})
            ml_details = sig.analysis.get('ml_details', {})
            agent_preds = ml_details.get('agent_predictions', [])
            
            # Extraire les scores PPO et DQN
            ppo_scores = []
            dqn_scores = []
            for pred in agent_preds:
                if pred.get('type') == 'PPO':
                    ppo_scores.append(pred.get('confidence', 0) * 100)
                elif pred.get('type') == 'DQN':
                    dqn_scores.append(pred.get('confidence', 0) * 100)
            
            signals_data.append({
                'name': sig.asset_name,
                'type': sig.asset_type,
                'signal': sig.signal_type.value,
                'confidence': sig.confidence,
                'price': sig.entry_price,
                'target': sig.target_price,
                'stop_loss': sig.stop_loss,
                'risk_reward': sig.risk_reward,
                'sector': market_data.get('sector', ''),
                'region': market_data.get('region', ''),
                'ml_scores': {
                    'ppo': ppo_scores,
                    'dqn': dqn_scores
                }
            })
        
        self.telegram_log.append("🏆 Envoi du TOP 10...")
        sent = self.telegram_bot.send_opportunities_batch(signals_data)
        self.telegram_log.append(f"✅ TOP {sent} envoyé!")
        
        QMessageBox.information(self, "Envoyé", f"TOP {sent} opportunités envoyées!")
    
    def _send_report_to_telegram(self):
        """Envoie le rapport sur Telegram"""
        if not self.telegram_bot or not self.telegram_bot.is_configured():
            QMessageBox.warning(self, "Erreur", "Configurez d'abord Telegram!")
            return
        
        if not self.current_signals:
            QMessageBox.warning(self, "Erreur", "Aucun signal! Lancez d'abord une analyse.")
            return
        
        self.telegram_log.append("📊 Envoi du rapport...")
        
        stats = self.ml_engine.get_stats()
        success = self.telegram_bot.send_report(self.current_signals, stats)
        
        if success:
            self.telegram_log.append("✅ Rapport envoyé!")
            QMessageBox.information(self, "Envoyé", "Rapport envoyé sur Telegram!")
        else:
            self.telegram_log.append("❌ Erreur d'envoi")
            QMessageBox.warning(self, "Erreur", "Échec d'envoi du rapport")
    
    def _apply_style(self):
        """Style sombre"""
        self.setStyleSheet("""
            QMainWindow { background-color: #0d0d1a; }
            QWidget { background-color: #0d0d1a; color: #ffffff; }
            QGroupBox {
                border: 1px solid #333;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 10px;
                font-weight: bold;
            }
            QGroupBox::title { color: #00ff88; }
            QTableWidget {
                background-color: #1a1a2e;
                gridline-color: #333;
                border: none;
                border-radius: 5px;
            }
            QTableWidget::item { padding: 3px; }
            QTableWidget::item:selected {
                background-color: #00ff88;
                color: #000;
            }
            QHeaderView::section {
                background-color: #252540;
                padding: 6px;
                border: none;
                font-weight: bold;
                font-size: 10px;
            }
            QPushButton {
                background-color: #252540;
                border: 1px solid #333;
                padding: 8px 15px;
                border-radius: 5px;
            }
            QPushButton:hover { background-color: #333355; }
            QComboBox, QSpinBox, QDoubleSpinBox {
                background-color: #252540;
                border: 1px solid #333;
                padding: 5px;
                border-radius: 3px;
            }
            QTextEdit {
                background-color: #1a1a2e;
                border: 1px solid #333;
                border-radius: 5px;
            }
            QTabWidget::pane { border: 1px solid #333; border-radius: 5px; }
            QTabBar::tab {
                background-color: #1a1a2e;
                padding: 10px 20px;
                margin-right: 2px;
            }
            QTabBar::tab:selected { background-color: #00ff88; color: #000; }
            QSlider::groove:horizontal { height: 8px; background: #333; border-radius: 4px; }
            QSlider::handle:horizontal { background: #00ff88; width: 18px; margin: -5px 0; border-radius: 9px; }
        """)
    
    # ==================== ML STATS ====================
    
    def _update_ml_stats(self):
        """Met à jour tous les affichages ML"""
        stats = self.ml_engine.get_stats()
        
        # Update PPO table
        for i, agent in enumerate(self.ml_engine.ppo_agents):
            self.ppo_table.setItem(i, 0, QTableWidgetItem(f"PPO-{i+1}"))
            
            weight_item = QTableWidgetItem(f"{self.ml_engine.ppo_weights[i]:.2f}")
            weight_item.setForeground(QBrush(QColor('#00ff88')))
            self.ppo_table.setItem(i, 1, weight_item)
            
            self.ppo_table.setItem(i, 2, QTableWidgetItem(f"{agent.gamma:.2f}"))
            self.ppo_table.setItem(i, 3, QTableWidgetItem(f"{agent.epsilon:.2f}"))
            self.ppo_table.setItem(i, 4, QTableWidgetItem(f"{agent.learning_rate:.4f}"))
            
            # Score basé sur historique
            if agent.training_history:
                last_loss = agent.training_history[-1].get('loss', 0)
                score = max(0, 100 - last_loss * 10)
            else:
                score = 50
            
            score_item = QTableWidgetItem(f"{score:.0f}%")
            color = '#00ff88' if score > 70 else '#ffaa00' if score > 50 else '#ff4444'
            score_item.setForeground(QBrush(QColor(color)))
            self.ppo_table.setItem(i, 5, score_item)
        
        # Update DQN table
        for i, agent in enumerate(self.ml_engine.dqn_agents):
            self.dqn_table.setItem(i, 0, QTableWidgetItem(f"DQN-{i+1}"))
            
            weight_item = QTableWidgetItem(f"{self.ml_engine.dqn_weights[i]:.2f}")
            weight_item.setForeground(QBrush(QColor('#ff9933')))
            self.dqn_table.setItem(i, 1, weight_item)
            
            self.dqn_table.setItem(i, 2, QTableWidgetItem(f"{agent.gamma:.2f}"))
            self.dqn_table.setItem(i, 3, QTableWidgetItem(f"{agent.epsilon:.2f}"))
            self.dqn_table.setItem(i, 4, QTableWidgetItem(f"{agent.learning_rate:.4f}"))
            
            if agent.training_history:
                last_q = agent.training_history[-1].get('avg_q', 0)
                score = min(100, 50 + last_q * 5)
            else:
                score = 50
            
            score_item = QTableWidgetItem(f"{score:.0f}%")
            color = '#00ff88' if score > 70 else '#ffaa00' if score > 50 else '#ff4444'
            score_item.setForeground(QBrush(QColor(color)))
            self.dqn_table.setItem(i, 5, score_item)
        
        # Update ensemble stats
        self.ml_stats_labels['total_signals'].setText(str(stats['total_signals']))
        self.ml_stats_labels['training_episodes'].setText(str(stats['training_episodes']))
        
        # Meilleur modèle
        best_ppo = max(range(5), key=lambda i: self.ml_engine.ppo_weights[i])
        best_dqn = max(range(2), key=lambda i: self.ml_engine.dqn_weights[i])
        
        if self.ml_engine.ppo_weights[best_ppo] > self.ml_engine.dqn_weights[best_dqn]:
            self.ml_stats_labels['best_model'].setText(f"PPO-{best_ppo+1}")
        else:
            self.ml_stats_labels['best_model'].setText(f"DQN-{best_dqn+1}")
        
        # Update training models table
        self._update_training_models_table()
    
    def _update_training_models_table(self):
        """Met à jour la table des modèles en entraînement"""
        row = 0
        
        # PPO agents
        for i, agent in enumerate(self.ml_engine.ppo_agents):
            self.training_models_table.setItem(row, 0, QTableWidgetItem(f"PPO-{i+1}"))
            
            type_item = QTableWidgetItem("Policy Gradient")
            type_item.setForeground(QBrush(QColor('#9966ff')))
            self.training_models_table.setItem(row, 1, type_item)
            
            self.training_models_table.setItem(row, 2, QTableWidgetItem(f"{self.ml_engine.ppo_weights[i]:.2f}"))
            
            if agent.training_history:
                self.training_models_table.setItem(row, 3, QTableWidgetItem(f"{agent.training_history[-1].get('loss', 0):.4f}"))
                self.training_models_table.setItem(row, 4, QTableWidgetItem(f"{agent.training_history[-1].get('entropy', 0):.4f}"))
            else:
                self.training_models_table.setItem(row, 3, QTableWidgetItem("-"))
                self.training_models_table.setItem(row, 4, QTableWidgetItem("-"))
            
            self.training_models_table.setItem(row, 5, QTableWidgetItem(str(len(agent.training_history))))
            
            status = "✅ OK" if len(agent.training_history) > 0 else "⏳ En attente"
            self.training_models_table.setItem(row, 6, QTableWidgetItem(status))
            
            row += 1
        
        # DQN agents
        for i, agent in enumerate(self.ml_engine.dqn_agents):
            self.training_models_table.setItem(row, 0, QTableWidgetItem(f"DQN-{i+1}"))
            
            type_item = QTableWidgetItem("Value-Based")
            type_item.setForeground(QBrush(QColor('#ff9933')))
            self.training_models_table.setItem(row, 1, type_item)
            
            self.training_models_table.setItem(row, 2, QTableWidgetItem(f"{self.ml_engine.dqn_weights[i]:.2f}"))
            
            if agent.training_history:
                self.training_models_table.setItem(row, 3, QTableWidgetItem(f"{agent.training_history[-1].get('loss', 0):.4f}"))
                self.training_models_table.setItem(row, 4, QTableWidgetItem(f"{agent.training_history[-1].get('avg_q', 0):.4f}"))
            else:
                self.training_models_table.setItem(row, 3, QTableWidgetItem("-"))
                self.training_models_table.setItem(row, 4, QTableWidgetItem("-"))
            
            self.training_models_table.setItem(row, 5, QTableWidgetItem(str(len(agent.training_history))))
            
            status = "✅ OK" if len(agent.training_history) > 0 else "⏳ En attente"
            self.training_models_table.setItem(row, 6, QTableWidgetItem(status))
            
            row += 1
    
    # ==================== ACTIONS ====================
    
    def _start_analysis(self):
        """Démarre l'analyse"""
        self.btn_analyze.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.progress_bar.setValue(0)
        
        # Récupérer les marchés (types)
        markets = {key: cb.isChecked() for key, cb in self.market_checks.items()}
        
        # Récupérer les secteurs
        sectors = {}
        if hasattr(self, 'sector_checks'):
            sectors = {key: cb.isChecked() for key, cb in self.sector_checks.items()}
        
        # Récupérer les pays
        countries = {}
        if hasattr(self, 'country_checks'):
            countries = {key: cb.isChecked() for key, cb in self.country_checks.items()}
        
        # Fusionner tout dans markets pour compatibilité
        all_markets = {**markets, **sectors, **countries}
        
        self.fetch_worker = DataFetchWorker(self.fetcher, all_markets)
        self.fetch_worker.progress.connect(self._on_fetch_progress)
        self.fetch_worker.finished.connect(self._on_fetch_complete)
        self.fetch_worker.error.connect(self._on_error)
        self.fetch_worker.start()
    
    def _on_fetch_progress(self, value: int, message: str):
        self.progress_bar.setValue(value)
        self.progress_label.setText(message)
        self.status_bar.showMessage(message)
    
    def _on_fetch_complete(self, df: pd.DataFrame):
        self.current_df = df
        self._update_markets_table()
        self._update_market_stats()
        
        self.progress_label.setText("🧠 Analyse ML...")
        self.ml_worker = MLAnalysisWorker(self.ml_engine, df)
        self.ml_worker.progress.connect(self._on_ml_progress)
        self.ml_worker.finished.connect(self._on_ml_complete)
        self.ml_worker.error.connect(self._on_error)
        self.ml_worker.start()
    
    def _on_ml_progress(self, value: int, message: str):
        self.progress_bar.setValue(value)
        self.progress_label.setText(message)
    
    def _on_ml_complete(self, signals: list):
        self.current_signals = signals
        self._update_opportunities_table()
        self._update_ml_stats()
        
        self.btn_analyze.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.progress_bar.setValue(100)
        self.progress_label.setText("✅ Terminé!")
        
        strong_buys = len([s for s in signals if s.signal_type == SignalType.STRONG_BUY])
        buys = len([s for s in signals if s.signal_type == SignalType.BUY])
        
        # Confiance moyenne
        avg_conf = np.mean([s.confidence for s in signals]) if signals else 0
        self.ml_stats_labels['avg_confidence'].setText(f"{avg_conf*100:.1f}%")
        
        self.status_bar.showMessage(
            f"✅ {len(signals)} actifs analysés | 🚀 {strong_buys} STRONG BUY | 📈 {buys} BUY | Confiance moy: {avg_conf*100:.1f}%"
        )
        
        # ========== ENVOI AUTOMATIQUE TELEGRAM ==========
        self._auto_send_to_telegram(signals)
    
    def _on_error(self, error: str):
        self.btn_analyze.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.status_bar.showMessage(f"❌ Erreur")
        QMessageBox.warning(self, "Erreur", error)
    
    def _update_markets_table(self):
        """Met à jour la table des marchés - OPTIMISÉ"""
        df = self.current_df
        
        # Désactiver les mises à jour pour accélérer
        self.markets_table.setUpdatesEnabled(False)
        self.markets_table.setSortingEnabled(False)
        self.markets_table.setRowCount(len(df))
        
        for i, (_, row) in enumerate(df.iterrows()):
            self.markets_table.setItem(i, 0, QTableWidgetItem(str(row.get('ticker', ''))))
            self.markets_table.setItem(i, 1, QTableWidgetItem(str(row.get('name', ''))[:25]))
            self.markets_table.setItem(i, 2, QTableWidgetItem(f"${row.get('price', 0):.4f}"))
            
            val_24h = row.get('change_24h', 0)
            item_24h = QTableWidgetItem(f"{val_24h:+.2f}%")
            item_24h.setForeground(QBrush(QColor('#00ff88' if val_24h >= 0 else '#ff4444')))
            self.markets_table.setItem(i, 3, item_24h)
            
            val_7d = row.get('change_7d', 0)
            item_7d = QTableWidgetItem(f"{val_7d:+.2f}%")
            item_7d.setForeground(QBrush(QColor('#00ff88' if val_7d >= 0 else '#ff4444')))
            self.markets_table.setItem(i, 4, item_7d)
            
            self.markets_table.setItem(i, 5, QTableWidgetItem(f"{row.get('volume_24h', 0):,.0f}"))
            self.markets_table.setItem(i, 6, QTableWidgetItem(f"{row.get('market_cap', 0):,.0f}"))
            self.markets_table.setItem(i, 7, QTableWidgetItem(str(row.get('market_type', ''))))
            self.markets_table.setItem(i, 8, QTableWidgetItem(str(row.get('region', ''))))
            self.markets_table.setItem(i, 9, QTableWidgetItem(f"{row.get('momentum', 0):+.2f}"))
        
        # Réactiver les mises à jour
        self.markets_table.setUpdatesEnabled(True)
        self.markets_table.setSortingEnabled(True)
    
    def _update_market_stats(self):
        df = self.current_df
        counts = {
            'usa_count': len(df[df['region'] == 'USA']),
            'france_count': len(df[df['region'] == 'FRANCE']),
            'uk_count': len(df[df['region'] == 'UK']),
            'nl_count': len(df[df['region'] == 'NETHERLANDS']),
            'de_count': len(df[df['region'] == 'GERMANY']),
            'jp_count': len(df[df['region'] == 'JAPAN']),
            'etf_count': len(df[df['market_type'] == 'ETF']),
            'crypto_count': len(df[df['market_type'] == 'CRYPTO']),
            'commodity_count': len(df[df['market_type'] == 'COMMODITY']),
            'forex_count': len(df[df['market_type'] == 'FOREX']),
        }
        for key, label in self.market_labels.items():
            label.setText(str(counts.get(key, 0)))
    
    def _update_opportunities_table(self):
        """Met à jour la table avec scores ML de chaque agent - OPTIMISÉ"""
        signals = self._get_filtered_signals()
        signals.sort(key=lambda x: x.confidence, reverse=True)
        
        # Désactiver les mises à jour pour accélérer
        self.opportunities_table.setUpdatesEnabled(False)
        self.opportunities_table.setSortingEnabled(False)
        self.opportunities_table.setRowCount(len(signals))
        
        actions_map = {0: "🚀", 1: "📈", 2: "⏸️", 3: "📉", 4: "🔻"}
        
        for i, sig in enumerate(signals):
            market_data = sig.analysis.get('market_data', {})
            
            self.opportunities_table.setItem(i, 0, QTableWidgetItem(sig.asset_name[:20]))
            self.opportunities_table.setItem(i, 1, QTableWidgetItem(sig.asset_type[:8]))
            
            # Secteur
            sector = market_data.get('sector', '')[:15] if market_data.get('sector') else ''
            sector_item = QTableWidgetItem(sector)
            sector_item.setForeground(QBrush(QColor('#9966ff')))
            self.opportunities_table.setItem(i, 2, sector_item)
            
            # Région
            region = market_data.get('region', '')
            region_item = QTableWidgetItem(region[:8])
            region_item.setForeground(QBrush(QColor('#66ccff')))
            self.opportunities_table.setItem(i, 3, region_item)
            
            # Signal coloré
            signal_item = QTableWidgetItem(sig.signal_type.value)
            if sig.signal_type in [SignalType.STRONG_BUY, SignalType.BUY]:
                signal_item.setForeground(QBrush(QColor('#00ff88')))
            elif sig.signal_type in [SignalType.STRONG_SELL, SignalType.SELL]:
                signal_item.setForeground(QBrush(QColor('#ff4444')))
            else:
                signal_item.setForeground(QBrush(QColor('#ffaa00')))
            self.opportunities_table.setItem(i, 4, signal_item)
            
            # Confiance
            conf_item = QTableWidgetItem(f"{sig.confidence*100:.0f}%")
            if sig.confidence > 0.7:
                conf_item.setForeground(QBrush(QColor('#00ff88')))
            elif sig.confidence > 0.5:
                conf_item.setForeground(QBrush(QColor('#ffaa00')))
            self.opportunities_table.setItem(i, 5, conf_item)
            
            self.opportunities_table.setItem(i, 6, QTableWidgetItem(f"${sig.entry_price:.2f}"))
            self.opportunities_table.setItem(i, 7, QTableWidgetItem(f"${sig.target_price:.2f}"))
            self.opportunities_table.setItem(i, 8, QTableWidgetItem(f"${sig.stop_loss:.2f}"))
            self.opportunities_table.setItem(i, 9, QTableWidgetItem(f"{sig.risk_reward:.1f}"))
            
            # Scores de chaque agent (PPO1-5, DQN1-2)
            agent_preds = sig.analysis.get('ml_details', {}).get('agent_predictions', [])
            
            actions_map = {0: "🚀", 1: "📈", 2: "⏸️", 3: "📉", 4: "🔻"}
            
            for j, pred in enumerate(agent_preds):
                if j < 5:  # PPO
                    col = 10 + j
                else:  # DQN
                    col = 15 + (j - 5)
                
                action_icon = actions_map.get(pred['action'], "?")
                conf_str = f"{pred['confidence']*100:.0f}%"
                item = QTableWidgetItem(f"{action_icon}{conf_str}")
                
                if pred['action'] <= 1:
                    item.setForeground(QBrush(QColor('#00ff88')))
                elif pred['action'] >= 3:
                    item.setForeground(QBrush(QColor('#ff4444')))
                else:
                    item.setForeground(QBrush(QColor('#ffaa00')))
                
                self.opportunities_table.setItem(i, col, item)
        
        # Réactiver les mises à jour
        self.opportunities_table.setUpdatesEnabled(True)
        self.opportunities_table.setSortingEnabled(True)
    
    def _get_filtered_signals(self) -> list:
        """Filtre les signaux - version optimisée"""
        if not self.current_signals:
            return []
        
        signals = self.current_signals.copy()
        
        signal_filter = self.filter_signal.currentText()
        if signal_filter != "Tous":
            signals = [s for s in signals if signal_filter in s.signal_type.value]
        
        min_conf = self.filter_confidence.value() / 100
        signals = [s for s in signals if s.confidence >= min_conf]
        
        market_filter = self.filter_market.currentText()
        region_filter = self.filter_region.currentText()
        
        # Nouveau filtre secteur
        sector_filter = self.filter_sector.currentText() if hasattr(self, 'filter_sector') else "Tous"
        
        if market_filter != "Tous":
            signals = [s for s in signals 
                      if s.analysis.get('market_data', {}).get('market_type', '') == market_filter]
        
        if region_filter != "Toutes":
            signals = [s for s in signals 
                      if s.analysis.get('market_data', {}).get('region', '') == region_filter]
        
        if sector_filter != "Tous":
            signals = [s for s in signals 
                      if sector_filter.lower() in s.analysis.get('market_data', {}).get('sector', '').lower()]
        
        return signals
    
    def _update_conf_label_only(self):
        """Met à jour uniquement le label de confiance sans rafraîchir la table"""
        min_conf = self.filter_confidence.value()
        self.conf_label.setText(f"{min_conf}%")
    
    def _filter_opportunities(self):
        """Filtre les opportunités - version optimisée"""
        if not self.current_signals:
            return
        self._update_opportunities_table()
    
    def _on_opportunity_selected(self):
        """Affiche les détails ML de l'opportunité"""
        rows = self.opportunities_table.selectedItems()
        if not rows:
            return
        
        row_idx = rows[0].row()
        signals = self._get_filtered_signals()
        
        if row_idx < len(signals):
            sig = signals[row_idx]
            
            gain_pct = ((sig.target_price / sig.entry_price) - 1) * 100 if sig.entry_price > 0 else 0
            loss_pct = ((sig.stop_loss / sig.entry_price) - 1) * 100 if sig.entry_price > 0 else 0
            
            ml_details = sig.analysis.get('ml_details', {})
            votes = ml_details.get('votes', [0]*5)
            agent_preds = ml_details.get('agent_predictions', [])
            
            details = f"""
╔══════════════════════════════════════════════════════════════════════╗
║  🎯 {sig.asset_name}
╠══════════════════════════════════════════════════════════════════════╣
║  SIGNAL: {sig.signal_type.value}
║  CONFIANCE ENSEMBLE: {sig.confidence*100:.1f}%
╠══════════════════════════════════════════════════════════════════════╣
║  💰 PRIX
║     Entrée: ${sig.entry_price:.4f}
║     Target: ${sig.target_price:.4f} ({gain_pct:+.1f}%)
║     Stop:   ${sig.stop_loss:.4f} ({loss_pct:.1f}%)
║     R/R:    {sig.risk_reward:.2f}
╠══════════════════════════════════════════════════════════════════════╣
║  🤖 VOTES DES MODÈLES ML
║     
║     STRONG_BUY: {votes[0]:.2f} votes
║     BUY:        {votes[1]:.2f} votes
║     HOLD:       {votes[2]:.2f} votes
║     SELL:       {votes[3]:.2f} votes
║     STRONG_SELL:{votes[4]:.2f} votes
║
╠══════════════════════════════════════════════════════════════════════╣
║  🧠 DÉTAILS PAR AGENT
║"""
            actions_names = ["STRONG_BUY", "BUY", "HOLD", "SELL", "STRONG_SELL"]
            
            for pred in agent_preds:
                agent_type = pred['type']
                agent_id = pred['id']
                action = actions_names[pred['action']]
                conf = pred['confidence'] * 100
                
                details += f"\n║     {agent_type}-{agent_id+1}: {action} ({conf:.1f}%)"
            
            details += f"""
║
╠══════════════════════════════════════════════════════════════════════╣
║  📊 ACCORD AGENTS: {ml_details.get('agreement', 0)*100:.0f}%
║  📅 {sig.timestamp.strftime('%Y-%m-%d %H:%M:%S')}
╚══════════════════════════════════════════════════════════════════════╝
"""
            self.details_text.setText(details)
    
    def _start_training(self):
        """Démarre l'entraînement"""
        episodes = self.training_episodes.value()
        
        self.btn_train.setEnabled(False)
        self.training_log.append(f"\n🧠 Entraînement: {episodes} épisodes sur 7 modèles...")
        
        self.train_worker = TrainingWorker(self.ml_engine, episodes)
        self.train_worker.progress.connect(self._on_training_progress)
        self.train_worker.finished.connect(self._on_training_complete)
        self.train_worker.error.connect(self._on_training_error)
        self.train_worker.start()
    
    def _on_training_progress(self, value: int, message: str):
        self.progress_bar.setValue(value)
        self.progress_label.setText(message)
    
    def _on_training_complete(self, results: dict):
        self.btn_train.setEnabled(True)
        
        self.training_log.append(f"\n✅ Entraînement terminé!")
        self.training_log.append(f"   Episodes: {results['total_episodes']}")
        self.training_log.append(f"   Win Rate: {results['win_rate']*100:.1f}%")
        self.training_log.append(f"   Avg Reward: {results['avg_reward']:.4f}")
        self.training_log.append(f"   PPO Weights: {[f'{w:.2f}' for w in results['final_ppo_weights']]}")
        self.training_log.append(f"   DQN Weights: {[f'{w:.2f}' for w in results['final_dqn_weights']]}")
        
        self._update_ml_stats()
        self.ml_engine.save_models()
        self.training_log.append("💾 Modèles sauvegardés")
    
    def _on_training_error(self, error: str):
        self.btn_train.setEnabled(True)
        self.training_log.append(f"\n❌ Erreur: {error}")
    
    def _save_model(self):
        self.ml_engine.save_models()
        QMessageBox.information(self, "OK", "Modèles sauvegardés!")
    
    def _load_model(self):
        self.ml_engine.load_models()
        self._update_ml_stats()
        QMessageBox.information(self, "OK", "Modèles chargés!")
    
    def _generate_report(self):
        """Génère le rapport ML complet"""
        if not self.current_signals:
            QMessageBox.warning(self, "Erreur", "Lancez d'abord une analyse!")
            return
        
        report = self.ml_engine.generate_report(self.current_signals)
        
        # Ajouter détails des modèles
        report += "\n\n" + "=" * 60
        report += "\n🤖 DÉTAILS DES MODÈLES ML\n"
        report += "=" * 60
        
        report += "\n\n📊 PPO AGENTS (Proximal Policy Optimization):"
        report += "\n" + "-" * 40
        for i, agent in enumerate(self.ml_engine.ppo_agents):
            report += f"\n  PPO-{i+1}:"
            report += f"\n    • Poids: {self.ml_engine.ppo_weights[i]:.3f}"
            report += f"\n    • Gamma (discount): {agent.gamma}"
            report += f"\n    • Epsilon (clip): {agent.epsilon}"
            report += f"\n    • Learning Rate: {agent.learning_rate}"
            report += f"\n    • Episodes entraînés: {len(agent.training_history)}"
            if agent.training_history:
                report += f"\n    • Dernière Loss: {agent.training_history[-1].get('loss', 0):.4f}"
                report += f"\n    • Dernière Entropy: {agent.training_history[-1].get('entropy', 0):.4f}"
        
        report += "\n\n🎯 DQN AGENTS (Deep Q-Network):"
        report += "\n" + "-" * 40
        for i, agent in enumerate(self.ml_engine.dqn_agents):
            report += f"\n  DQN-{i+1}:"
            report += f"\n    • Poids: {self.ml_engine.dqn_weights[i]:.3f}"
            report += f"\n    • Gamma (discount): {agent.gamma}"
            report += f"\n    • Epsilon (exploration): {agent.epsilon}"
            report += f"\n    • Learning Rate: {agent.learning_rate}"
            report += f"\n    • Hidden dim: {agent.hidden_dim}"
            report += f"\n    • Replay buffer: {len(agent.replay_buffer)}"
            report += f"\n    • Episodes entraînés: {len(agent.training_history)}"
            if agent.training_history:
                report += f"\n    • Dernière Loss: {agent.training_history[-1].get('loss', 0):.4f}"
                report += f"\n    • Dernier Avg Q: {agent.training_history[-1].get('avg_q', 0):.4f}"
        
        self.report_text.setText(report)
    
    def _generate_models_report(self):
        """Génère un rapport spécifique aux modèles"""
        report = """
╔══════════════════════════════════════════════════════════════════════╗
║           🤖 RAPPORT DÉTAILLÉ DES MODÈLES ML v4.3                    ║
╚══════════════════════════════════════════════════════════════════════╝

📅 Généré le: """ + datetime.now().strftime('%Y-%m-%d %H:%M:%S') + """

═══════════════════════════════════════════════════════════════════════
                    🧠 PPO AGENTS (5 modèles)
═══════════════════════════════════════════════════════════════════════

PPO = Proximal Policy Optimization
- Algorithme de Policy Gradient avec clipping
- Optimise directement la politique (actions)
- Stable et efficace pour les environnements continus

"""
        for i, agent in enumerate(self.ml_engine.ppo_agents):
            score = 50
            if agent.training_history:
                last_loss = agent.training_history[-1].get('loss', 0)
                score = max(0, 100 - last_loss * 10)
            
            report += f"""
┌─────────────────────────────────────┐
│  PPO Agent #{i+1}                       │
├─────────────────────────────────────┤
│  Poids dans l'ensemble: {self.ml_engine.ppo_weights[i]:.3f}       │
│  Gamma (discount):      {agent.gamma:.3f}       │
│  Epsilon (clip):        {agent.epsilon:.3f}       │
│  Learning Rate:         {agent.learning_rate:.5f}   │
│  State Dimension:       {agent.state_dim}            │
│  Action Dimension:      {agent.action_dim}             │
│  Episodes entraînés:    {len(agent.training_history)}           │
│  Score estimé:          {score:.0f}%           │
└─────────────────────────────────────┘
"""

        report += """

═══════════════════════════════════════════════════════════════════════
                    🎯 DQN AGENTS (2 modèles)
═══════════════════════════════════════════════════════════════════════

DQN = Deep Q-Network
- Algorithme Value-Based
- Apprend la Q-function (valeur des actions)
- Utilise Experience Replay et Target Network

"""
        for i, agent in enumerate(self.ml_engine.dqn_agents):
            score = 50
            if agent.training_history:
                last_q = agent.training_history[-1].get('avg_q', 0)
                score = min(100, 50 + last_q * 5)
            
            report += f"""
┌─────────────────────────────────────┐
│  DQN Agent #{i+1}                       │
├─────────────────────────────────────┤
│  Poids dans l'ensemble: {self.ml_engine.dqn_weights[i]:.3f}       │
│  Gamma (discount):      {agent.gamma:.3f}       │
│  Epsilon (exploration): {agent.epsilon:.3f}       │
│  Learning Rate:         {agent.learning_rate:.5f}   │
│  Hidden Dimension:      {agent.hidden_dim}            │
│  Buffer Size:           {agent.buffer_size}          │
│  Replay Buffer actuel:  {len(agent.replay_buffer)}           │
│  Episodes entraînés:    {len(agent.training_history)}           │
│  Score estimé:          {score:.0f}%           │
└─────────────────────────────────────┘
"""

        report += """

═══════════════════════════════════════════════════════════════════════
                    📊 STATISTIQUES ENSEMBLE
═══════════════════════════════════════════════════════════════════════

Méthode de vote: Vote pondéré par les poids des agents
- Chaque agent vote pour une action (STRONG_BUY, BUY, HOLD, SELL, STRONG_SELL)
- Les votes sont pondérés par le poids de chaque agent
- La confiance finale = proportion de votes pour l'action gagnante

"""
        stats = self.ml_engine.get_stats()
        report += f"""
Total signaux générés:    {stats['total_signals']}
Épisodes d'entraînement:  {stats['training_episodes']}
Poids PPO: {[f'{w:.2f}' for w in stats['ppo_weights']]}
Poids DQN: {[f'{w:.2f}' for w in stats['dqn_weights']]}

═══════════════════════════════════════════════════════════════════════
"""
        
        self.report_text.setText(report)
    
    def _export_csv(self):
        if self.current_df.empty:
            QMessageBox.warning(self, "Erreur", "Aucune donnée!")
            return
        
        path, _ = QFileDialog.getSaveFileName(self, "Exporter rapport maître Excel", "rapport_maitre_ml.xlsx", "Excel (*.xlsx)")
        if path:
            export_data = []
            for sig in self.current_signals:
                agent_preds = sig.analysis.get('ml_details', {}).get('agent_predictions', [])
                # Indicateurs principaux
                row = {
                    'Nom': sig.asset_name,
                    'Type': sig.asset_type,
                    'Secteur': getattr(sig, 'sector', ''),
                    'Région': getattr(sig, 'region', ''),
                    'Signal': sig.signal_type.value if hasattr(sig.signal_type, 'value') else str(sig.signal_type),
                    'Confiance (%)': round(sig.confidence*100, 1),
                    'Prix': sig.entry_price,
                    'TP (Objectif)': sig.target_price,
                    'SL (Stop)': sig.stop_loss,
                    'Risque/Rendement': round(sig.risk_reward, 2),
                    'RSI': sig.analysis.get('rsi', ''),
                    'Momentum': sig.analysis.get('momentum', ''),
                    'Volatilité': sig.analysis.get('volatility', ''),
                    'Sentiment News': sig.analysis.get('news_sentiment', ''),
                }
                # Scores ML agents
                for j, pred in enumerate(agent_preds):
                    agent_name = f"{pred['type']}{pred['id']+1}"
                    row[f'{agent_name}_Action'] = pred['action']
                    row[f'{agent_name}_Score (%)'] = round(pred['confidence']*100, 1)
                # TP/SL modèle avancé
                if 'tp_sl_model' in sig.analysis:
                    tp_sl = sig.analysis['tp_sl_model']
                    row['TP avancé (%)'] = round(tp_sl.get('tp_percentage', 0), 2)
                    row['SL avancé (%)'] = round(tp_sl.get('sl_percentage', 0), 2)
                    row['Confiance modèle TP/SL'] = round(tp_sl.get('model_confidence', 0), 2)
                    row['Période détention'] = tp_sl.get('holding_period', '')
                export_data.append(row)
            # Export Excel
            df = pd.DataFrame(export_data)
            df.to_excel(path, index=False)
            QMessageBox.information(self, "OK", f"Rapport maître exporté: {path}")
    
    def _export_report(self):
        if not self.report_text.toPlainText():
            self._generate_report()
        
        path, _ = QFileDialog.getSaveFileName(self, "Export", "rapport_ml.txt", "Text (*.txt)")
        if path:
            with open(path, 'w', encoding='utf-8') as f:
                f.write(self.report_text.toPlainText())
            QMessageBox.information(self, "OK", f"Exporté: {path}")
    
    def _toggle_auto_refresh(self):
        """Active/désactive le rafraîchissement automatique"""
        if self.refresh_timer.isActive():
            self.refresh_timer.stop()
            self.countdown_timer.stop()
            self.btn_toggle_refresh.setText("▶ Démarrer")
            self.btn_toggle_refresh.setStyleSheet("background-color: #00aa55; color: white; font-weight: bold;")
            self.refresh_status_label.setText("⏸ Arrêté")
            self.refresh_status_label.setStyleSheet("color: #ff6666;")
            self.status_bar.showMessage("🔄 Auto-refresh désactivé")
        else:
            interval_min = self.refresh_interval.value()
            interval_ms = interval_min * 60 * 1000
            self.countdown_seconds = interval_min * 60
            self.refresh_timer.start(interval_ms)
            self.countdown_timer.start(1000)  # Chaque seconde
            self.btn_toggle_refresh.setText("⏹ Arrêter")
            self.btn_toggle_refresh.setStyleSheet("background-color: #ff4444; color: white; font-weight: bold;")
            self._update_countdown()
            self.status_bar.showMessage(f"🔄 Auto-refresh activé: analyse toutes les {interval_min} minutes")
            # Première analyse immédiate
            QTimer.singleShot(500, self._auto_refresh)
    
    def _update_countdown(self):
        """Met à jour le compte à rebours"""
        if self.countdown_seconds > 0:
            self.countdown_seconds -= 1
            mins = self.countdown_seconds // 60
            secs = self.countdown_seconds % 60
            self.refresh_status_label.setText(f"🔄 Prochain: {mins:02d}:{secs:02d}")
            self.refresh_status_label.setStyleSheet("color: #00ff88;")
        else:
            # Réinitialiser le compteur
            interval_min = self.refresh_interval.value()
            self.countdown_seconds = interval_min * 60
    
    def _auto_refresh(self):
        """Exécute l'analyse automatique - version sécurisée"""
        try:
            # Vérifier si une analyse n'est pas déjà en cours
            if not self.btn_analyze.isEnabled():
                self.status_bar.showMessage("🔄 Auto-refresh: analyse déjà en cours, attente...")
                return
            
            # Vérifier si le timer est toujours actif
            if not self.refresh_timer.isActive():
                return
            
            # Réinitialiser le countdown
            interval_min = self.refresh_interval.value()
            self.countdown_seconds = interval_min * 60
            
            self.status_bar.showMessage("🔄 Auto-refresh: lancement analyse...")
            self._start_analysis()
            
        except Exception as e:
            self.status_bar.showMessage(f"❌ Erreur auto-refresh: {str(e)[:50]}")
    
    # ==================== NOUVELLES FONCTIONNALITÉS ====================
    
    def _generate_pdf_guide(self):
        """Génère le guide PDF en arabe"""
        try:
            from core.pdf_report_generator import get_pdf_generator
            
            self.status_bar.showMessage("📕 Génération du guide PDF en arabe...")
            
            gen = get_pdf_generator()
            path = gen.generate_guide()
            
            QMessageBox.information(
                self, 
                "✅ Guide PDF Généré",
                f"Le guide a été généré avec succès!\n\n"
                f"Fichier: {path}\n\n"
                f"Ce guide contient:\n"
                f"• Introduction à l'application\n"
                f"• Guide d'utilisation\n"
                f"• Explication des modèles ML\n"
                f"• Comment lire les signaux\n"
                f"• Stratégies de trading\n"
                f"• Gestion des risques"
            )
            
            self.status_bar.showMessage(f"✅ Guide PDF généré: {path}")
            
            # Ouvrir le fichier
            import subprocess
            subprocess.Popen(['start', '', path], shell=True)
            
        except Exception as e:
            QMessageBox.warning(self, "Erreur", f"Erreur génération PDF:\n{str(e)}")
            self.status_bar.showMessage(f"❌ Erreur: {str(e)}")
    
    def _generate_pdf_signals(self):
        """Génère un PDF des signaux actuels"""
        try:
            from core.pdf_report_generator import get_pdf_generator
            
            if not self.current_signals:
                QMessageBox.warning(self, "Erreur", "Aucun signal! Lancez d'abord une analyse.")
                return
            
            self.status_bar.showMessage("📄 Génération du rapport de signaux...")
            
            # Préparer les données
            signals_data = []
            for sig in self.current_signals:
                signals_data.append({
                    'symbol': sig.asset_name,
                    'type': sig.asset_type,
                    'signal': sig.signal_type.value if hasattr(sig.signal_type, 'value') else str(sig.signal_type),
                    'confidence': sig.confidence,
                    'price': sig.entry_price,
                    'tp': sig.target_price,
                    'sl': sig.stop_loss,
                    'rr': sig.risk_reward
                })
            
            gen = get_pdf_generator()
            path = gen.generate_signal_report(signals_data)
            
            QMessageBox.information(
                self,
                "✅ Rapport PDF Généré",
                f"Rapport des signaux généré!\n\n"
                f"Fichier: {path}\n"
                f"Signaux: {len(signals_data)}"
            )
            
            # Ouvrir le fichier
            import subprocess
            subprocess.Popen(['start', '', path], shell=True)
            
        except Exception as e:
            QMessageBox.warning(self, "Erreur", f"Erreur:\n{str(e)}")
    
    def _analyze_selected_news(self):
        """Analyse les news pour l'actif sélectionné"""
        try:
            from core.news_scraper import get_news_scraper
            
            # Vérifier sélection
            selected = self.opportunities_table.selectedItems()
            if not selected:
                QMessageBox.warning(self, "Sélection", "Sélectionnez d'abord un actif dans la table!")
                return
            
            row = selected[0].row()
            symbol = self.opportunities_table.item(row, 0).text()
            
            self.status_bar.showMessage(f"📰 Récupération des news pour {symbol}...")
            
            scraper = get_news_scraper()
            news_list = scraper.get_news(symbol)
            sentiment = scraper.get_aggregate_sentiment(symbol)
            
            # Construire le rapport
            report = f"""
═══════════════════════════════════════════════════════════════════════
                    📰 ANALYSE NEWS - {symbol}
═══════════════════════════════════════════════════════════════════════

📊 SENTIMENT GLOBAL
─────────────────────────────────────────────────────────────────────
Sentiment: {sentiment['overall_sentiment']}
Score: {sentiment['sentiment_score']:.2f}
Nombre de news: {sentiment['news_count']}
├── Positives: {sentiment['positive_count']}
├── Négatives: {sentiment['negative_count']}
└── Neutres: {sentiment['neutral_count']}

═══════════════════════════════════════════════════════════════════════
                    📋 DERNIÈRES NEWS
═══════════════════════════════════════════════════════════════════════
"""
            
            for i, news in enumerate(news_list[:10]):
                emoji_sentiment = {
                    'VERY_POSITIVE': '🟢🟢',
                    'POSITIVE': '🟢',
                    'NEUTRAL': '⚪',
                    'NEGATIVE': '🔴',
                    'VERY_NEGATIVE': '🔴🔴'
                }.get(news.sentiment.name, '⚪')
                
                report += f"""
{i+1}. {news.title[:80]}...
   📅 {news.published.strftime('%Y-%m-%d %H:%M')}
   📰 Source: {news.source}
   📊 Type: {news.news_type.value}
   💹 Sentiment: {emoji_sentiment} {news.sentiment.name} ({news.sentiment_score:.2f})
   🔑 Keywords: {', '.join(news.keywords[:5])}
   🔗 {news.url[:60]}...
"""
            
            if not news_list:
                report += "\n❌ Aucune news récente trouvée pour cet actif.\n"
            
            report += """
═══════════════════════════════════════════════════════════════════════
💡 IMPACT SUR LE TRADING:
───────────────────────────────────────────────────────────────────────
"""
            if sentiment['sentiment_score'] > 0.3:
                report += """
🟢 SENTIMENT POSITIF FORT
   → Les news sont majoritairement positives
   → Peut supporter une position LONG
   → TP peut être ajusté plus haut
   → SL peut être plus serré
"""
            elif sentiment['sentiment_score'] < -0.3:
                report += """
🔴 SENTIMENT NÉGATIF FORT
   → Les news sont majoritairement négatives
   → Prudence sur les positions LONG
   → Considérer une position SHORT
   → SL plus large recommandé
"""
            else:
                report += """
⚪ SENTIMENT NEUTRE
   → Pas d'impact significatif des news
   → Se fier principalement à l'analyse technique
   → TP/SL standards
"""
            
            self.report_text.setText(report)
            self.status_bar.showMessage(f"✅ News analysées pour {symbol}")
            
        except Exception as e:
            QMessageBox.warning(self, "Erreur", f"Erreur scraping news:\n{str(e)}")
            self.status_bar.showMessage(f"❌ Erreur: {str(e)}")

