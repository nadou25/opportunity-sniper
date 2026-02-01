"""
🖥️ MAIN WINDOW v3.0 - Interface Ultra-Avancée avec ML PPO
Interface utilisateur avancée avec Intelligence Artificielle
"""

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QTableWidget, QTableWidgetItem, QPushButton, QLabel, QLineEdit,
    QComboBox, QSpinBox, QDoubleSpinBox, QGroupBox, QTabWidget,
    QProgressBar, QCheckBox, QTextEdit, QSplitter, QHeaderView,
    QFrame, QScrollArea, QMessageBox, QFileDialog, QStatusBar
)
from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal
from PyQt6.QtGui import QFont, QColor, QBrush

import pandas as pd
from datetime import datetime
import json
import os

from core.global_fetcher import GlobalDataFetcher
from core.advanced_scoring import AdvancedScoringEngine, SignalStrength
from core.advanced_news import AdvancedNewsAnalyzer, AlertDetector
from core.risk_manager import RiskManager, RiskLevel
from core.ppo_agent import PPOAgent, PPOEnsemble


class GlobalDataWorker(QThread):
    """Thread worker pour récupérer les données mondiales"""
    finished = pyqtSignal(pd.DataFrame)
    error = pyqtSignal(str)
    progress = pyqtSignal(int, str)
    
    def __init__(self, fetcher: GlobalDataFetcher, regions: dict):
        super().__init__()
        self.fetcher = fetcher
        self.regions = regions
    
    def run(self):
        try:
            self.progress.emit(10, "Chargement crypto...")
            df = self.fetcher.get_all_global_markets(
                include_crypto=self.regions.get('crypto', True),
                include_usa=self.regions.get('usa', True),
                include_france=self.regions.get('france', True),
                include_uk=self.regions.get('uk', True),
                include_netherlands=self.regions.get('netherlands', True),
                include_commodities=self.regions.get('commodities', True),
                include_forex=self.regions.get('forex', False)
            )
            self.progress.emit(100, "Terminé!")
            self.finished.emit(df)
        except Exception as e:
            self.error.emit(str(e))


class MLScoringWorker(QThread):
    """Thread worker pour le scoring ML"""
    finished = pyqtSignal(list)
    progress = pyqtSignal(int, str)
    error = pyqtSignal(str)
    
    def __init__(self, scorer: AdvancedScoringEngine, df: pd.DataFrame, 
                 news_sentiments: dict, social_sentiments: dict):
        super().__init__()
        self.scorer = scorer
        self.df = df
        self.news_sentiments = news_sentiments
        self.social_sentiments = social_sentiments
    
    def run(self):
        try:
            self.progress.emit(0, "Analyse ML en cours...")
            results = self.scorer.score_all(
                self.df, 
                self.news_sentiments, 
                self.social_sentiments
            )
            self.progress.emit(100, "Scoring terminé!")
            self.finished.emit(results)
        except Exception as e:
            self.error.emit(str(e))


class MainWindowV3(QMainWindow):
    """Fenêtre principale ultra-avancée avec ML PPO"""
    
    def __init__(self):
        super().__init__()
        
        self.setWindowTitle("🎯 OPPORTUNITY SNIPER PRO v3.0 - ML PPO Edition")
        self.setMinimumSize(1600, 1000)
        
        # Composants ML
        self.fetcher = GlobalDataFetcher()
        self.scorer = AdvancedScoringEngine()
        self.news_analyzer = AdvancedNewsAnalyzer()
        self.alert_detector = AlertDetector()
        self.risk_manager = RiskManager()
        self.ppo_ensemble = PPOEnsemble(n_agents=3)
        
        # Données
        self.current_data = pd.DataFrame()
        self.scored_data = []
        self.news_sentiments = {}
        self.social_sentiments = {}
        self.global_news = []
        
        # Configuration utilisateur
        self.user_config = {
            'capital': 10000,
            'risk_level': RiskLevel.MODERATE,
            'min_score': 60,
            'regions': {
                'crypto': True,
                'usa': True,
                'france': True,
                'uk': True,
                'netherlands': True,
                'commodities': True,
                'forex': False
            },
            'auto_refresh': True,
            'refresh_interval': 60
        }
        
        # Timer pour refresh auto
        self.refresh_timer = QTimer()
        self.refresh_timer.timeout.connect(self.refresh_data)
        
        # Setup UI
        self._setup_ui()
        
        # Charger les données initiales
        QTimer.singleShot(500, self.refresh_data)
    
    def _setup_ui(self):
        """Configure l'interface utilisateur"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QVBoxLayout(central_widget)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(15, 15, 15, 15)
        
        # Header avec stats
        self._create_header(main_layout)
        
        # Tabs principales
        tabs = QTabWidget()
        
        # Tab 1: Opportunités
        tab_opportunities = QWidget()
        self._create_opportunities_tab(tab_opportunities)
        tabs.addTab(tab_opportunities, "🎯 Opportunités ML")
        
        # Tab 2: Configuration Régions
        tab_regions = QWidget()
        self._create_regions_tab(tab_regions)
        tabs.addTab(tab_regions, "🌍 Marchés Mondiaux")
        
        # Tab 3: Configuration
        tab_config = QWidget()
        self._create_config_tab(tab_config)
        tabs.addTab(tab_config, "⚙️ Configuration")
        
        # Tab 4: Analyse Risque
        tab_risk = QWidget()
        self._create_risk_tab(tab_risk)
        tabs.addTab(tab_risk, "🛡️ Risk Manager")
        
        # Tab 5: News & Sentiment
        tab_news = QWidget()
        self._create_news_tab(tab_news)
        tabs.addTab(tab_news, "📰 News & Sentiment")
        
        # Tab 6: ML Analytics
        tab_ml = QWidget()
        self._create_ml_tab(tab_ml)
        tabs.addTab(tab_ml, "🤖 ML Analytics")
        
        main_layout.addWidget(tabs)
        
        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("🚀 Prêt - En attente de données...")
    
    def _create_header(self, parent_layout):
        """Crée le header avec les statistiques clés"""
        header_frame = QFrame()
        header_frame.setObjectName("headerFrame")
        header_frame.setStyleSheet("""
            #headerFrame {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #0f3460, stop:0.5 #16213e, stop:1 #0f3460);
                border-radius: 12px;
                padding: 12px;
            }
        """)
        
        header_layout = QHBoxLayout(header_frame)
        
        # Logo/Titre
        title_widget = QWidget()
        title_layout = QVBoxLayout(title_widget)
        title_layout.setSpacing(2)
        
        title_label = QLabel("🎯 OPPORTUNITY SNIPER PRO")
        title_label.setFont(QFont("Segoe UI", 20, QFont.Weight.Bold))
        title_label.setStyleSheet("color: #00d9ff;")
        title_layout.addWidget(title_label)
        
        subtitle_label = QLabel("v3.0 - Machine Learning PPO Edition")
        subtitle_label.setStyleSheet("color: #888; font-size: 11px;")
        title_layout.addWidget(subtitle_label)
        
        header_layout.addWidget(title_widget)
        header_layout.addStretch()
        
        # Stats cards
        self.stat_opportunities = self._create_stat_card("🎯 Opportunités", "0", "#00bf63")
        self.stat_avg_score = self._create_stat_card("📊 Score Moyen", "0", "#f39c12")
        self.stat_ml_confidence = self._create_stat_card("🤖 ML Confiance", "0%", "#9b59b6")
        self.stat_fear_greed = self._create_stat_card("😰 Fear/Greed", "50", "#00d9ff")
        self.stat_markets = self._create_stat_card("🌍 Marchés", "0", "#3498db")
        self.stat_last_update = self._create_stat_card("🕐 MAJ", "--:--", "#888")
        
        header_layout.addWidget(self.stat_opportunities)
        header_layout.addWidget(self.stat_avg_score)
        header_layout.addWidget(self.stat_ml_confidence)
        header_layout.addWidget(self.stat_fear_greed)
        header_layout.addWidget(self.stat_markets)
        header_layout.addWidget(self.stat_last_update)
        
        # Boutons d'action
        buttons_widget = QWidget()
        buttons_layout = QVBoxLayout(buttons_widget)
        buttons_layout.setSpacing(5)
        
        self.btn_refresh = QPushButton("🔄 Actualiser")
        self.btn_refresh.setObjectName("startBtn")
        self.btn_refresh.clicked.connect(self.refresh_data)
        buttons_layout.addWidget(self.btn_refresh)
        
        self.btn_export = QPushButton("📊 Export Excel")
        self.btn_export.setObjectName("exportBtn")
        self.btn_export.clicked.connect(self.export_to_excel)
        buttons_layout.addWidget(self.btn_export)
        
        header_layout.addWidget(buttons_widget)
        
        parent_layout.addWidget(header_frame)
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: none;
                border-radius: 5px;
                background-color: #16213e;
                height: 20px;
                text-align: center;
            }
            QProgressBar::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #00bf63, stop:1 #00d9ff);
                border-radius: 5px;
            }
        """)
        parent_layout.addWidget(self.progress_bar)
        
        self.progress_label = QLabel("")
        self.progress_label.setStyleSheet("color: #888; font-size: 11px;")
        self.progress_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        parent_layout.addWidget(self.progress_label)
    
    def _create_stat_card(self, title: str, value: str, color: str) -> QFrame:
        """Crée une carte de statistique"""
        card = QFrame()
        card.setStyleSheet(f"""
            QFrame {{
                background-color: #16213e;
                border-radius: 10px;
                padding: 5px;
                min-width: 130px;
                border: 1px solid #2d3a4f;
            }}
            QFrame:hover {{
                border: 1px solid {color};
            }}
        """)
        
        layout = QVBoxLayout(card)
        layout.setSpacing(3)
        layout.setContentsMargins(10, 8, 10, 8)
        
        title_lbl = QLabel(title)
        title_lbl.setStyleSheet("color: #888; font-size: 10px;")
        title_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title_lbl)
        
        value_lbl = QLabel(value)
        value_lbl.setStyleSheet(f"color: {color}; font-size: 18px; font-weight: bold;")
        value_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        value_lbl.setObjectName("statValue")
        layout.addWidget(value_lbl)
        
        return card
    
    def _create_opportunities_tab(self, parent):
        """Crée l'onglet des opportunités"""
        layout = QVBoxLayout(parent)
        
        # Filtres
        filter_frame = QFrame()
        filter_frame.setStyleSheet("""
            QFrame { background-color: #16213e; border-radius: 8px; padding: 10px; }
        """)
        filter_layout = QHBoxLayout(filter_frame)
        
        filter_layout.addWidget(QLabel("📊 Marchés:"))
        
        self.cb_crypto = QCheckBox("Crypto")
        self.cb_crypto.setChecked(True)
        self.cb_stock = QCheckBox("Actions")
        self.cb_stock.setChecked(True)
        self.cb_etf = QCheckBox("ETF")
        self.cb_etf.setChecked(True)
        self.cb_commodity = QCheckBox("Commodities")
        self.cb_commodity.setChecked(True)
        self.cb_forex = QCheckBox("Forex")
        self.cb_forex.setChecked(False)
        
        for cb in [self.cb_crypto, self.cb_stock, self.cb_etf, self.cb_commodity, self.cb_forex]:
            cb.stateChanged.connect(self.filter_table)
            filter_layout.addWidget(cb)
        
        filter_layout.addWidget(QLabel("🌍 Région:"))
        self.combo_region = QComboBox()
        self.combo_region.addItems(["Toutes", "USA", "FRANCE", "UK", "NETHERLANDS", "GLOBAL"])
        self.combo_region.currentTextChanged.connect(self.filter_table)
        filter_layout.addWidget(self.combo_region)
        
        filter_layout.addWidget(QLabel("📈 Score min:"))
        self.spin_min_score = QSpinBox()
        self.spin_min_score.setRange(0, 100)
        self.spin_min_score.setValue(60)
        self.spin_min_score.valueChanged.connect(self.filter_table)
        filter_layout.addWidget(self.spin_min_score)
        
        filter_layout.addWidget(QLabel("🎯 Signal:"))
        self.combo_signal = QComboBox()
        self.combo_signal.addItems(["Tous", "EXTREME BUY", "STRONG BUY", "BUY", "HOLD", "SELL"])
        self.combo_signal.currentTextChanged.connect(self.filter_table)
        filter_layout.addWidget(self.combo_signal)
        
        filter_layout.addStretch()
        
        layout.addWidget(filter_frame)
        
        # Splitter pour table + détails
        splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # Table des opportunités
        self.table_opportunities = QTableWidget()
        self.table_opportunities.setColumnCount(14)
        self.table_opportunities.setHorizontalHeaderLabels([
            "Ticker", "Nom", "Marché", "Région", "Prix", "Δ24h", 
            "Score", "ML", "Signal", "R:R", "SL", "TP1", "Prob↑", "Actions"
        ])
        
        header = self.table_opportunities.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        
        self.table_opportunities.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table_opportunities.setAlternatingRowColors(True)
        self.table_opportunities.itemSelectionChanged.connect(self.on_selection_changed)
        
        splitter.addWidget(self.table_opportunities)
        
        # Panel de détails
        details_widget = QWidget()
        details_layout = QVBoxLayout(details_widget)
        
        details_title = QLabel("📋 Analyse Détaillée")
        details_title.setFont(QFont("Segoe UI", 14, QFont.Weight.Bold))
        details_title.setStyleSheet("color: #00d9ff;")
        details_layout.addWidget(details_title)
        
        self.details_text = QTextEdit()
        self.details_text.setReadOnly(True)
        self.details_text.setStyleSheet("""
            QTextEdit {
                background-color: #16213e;
                border: 1px solid #2d3a4f;
                border-radius: 10px;
                padding: 15px;
                font-family: 'Consolas', 'Courier New', monospace;
                font-size: 12px;
            }
        """)
        details_layout.addWidget(self.details_text)
        
        splitter.addWidget(details_widget)
        splitter.setSizes([1000, 500])
        
        layout.addWidget(splitter)
    
    def _create_regions_tab(self, parent):
        """Crée l'onglet des régions/marchés mondiaux"""
        layout = QVBoxLayout(parent)
        
        info_label = QLabel("""
        <h2 style='color: #00d9ff;'>🌍 Marchés Mondiaux</h2>
        <p>Sélectionnez les marchés à analyser. Plus de marchés = plus d'opportunités mais temps de chargement plus long.</p>
        """)
        info_label.setWordWrap(True)
        layout.addWidget(info_label)
        
        # Grille de régions
        regions_frame = QFrame()
        regions_frame.setStyleSheet("QFrame { background-color: #16213e; border-radius: 10px; padding: 20px; }")
        regions_layout = QGridLayout(regions_frame)
        
        regions = [
            ("🇺🇸 USA", "usa", "NYSE, NASDAQ, S&P 500", True),
            ("🇫🇷 France", "france", "Euronext Paris, CAC 40", True),
            ("🇬🇧 UK", "uk", "London Stock Exchange, FTSE 100", True),
            ("🇳🇱 Pays-Bas", "netherlands", "Euronext Amsterdam, AEX", True),
            ("🪙 Crypto", "crypto", "Bitcoin, Ethereum, Altcoins", True),
            ("🏭 Commodities", "commodities", "Or, Pétrole, Métaux", True),
            ("💱 Forex", "forex", "EUR/USD, GBP/USD, etc.", False),
        ]
        
        self.region_checkboxes = {}
        
        for i, (name, key, desc, default) in enumerate(regions):
            row = i // 2
            col = (i % 2) * 2
            
            cb = QCheckBox(name)
            cb.setChecked(default)
            cb.setStyleSheet("QCheckBox { font-size: 14px; font-weight: bold; }")
            self.region_checkboxes[key] = cb
            regions_layout.addWidget(cb, row, col)
            
            desc_label = QLabel(desc)
            desc_label.setStyleSheet("color: #888; font-size: 11px;")
            regions_layout.addWidget(desc_label, row, col + 1)
        
        layout.addWidget(regions_frame)
        
        # Statistiques par région
        stats_group = QGroupBox("📊 Statistiques par Région")
        stats_layout = QVBoxLayout(stats_group)
        
        self.region_stats_text = QTextEdit()
        self.region_stats_text.setReadOnly(True)
        self.region_stats_text.setMaximumHeight(200)
        stats_layout.addWidget(self.region_stats_text)
        
        layout.addWidget(stats_group)
        
        layout.addStretch()
    
    def _create_config_tab(self, parent):
        """Crée l'onglet de configuration"""
        layout = QVBoxLayout(parent)
        
        # Configuration du capital
        capital_group = QGroupBox("💰 Capital & Risque")
        capital_layout = QGridLayout(capital_group)
        
        capital_layout.addWidget(QLabel("Capital disponible:"), 0, 0)
        self.spin_capital = QDoubleSpinBox()
        self.spin_capital.setRange(100, 100000000)
        self.spin_capital.setValue(10000)
        self.spin_capital.setPrefix("$ ")
        self.spin_capital.setGroupSeparatorShown(True)
        capital_layout.addWidget(self.spin_capital, 0, 1)
        
        capital_layout.addWidget(QLabel("Niveau de risque:"), 1, 0)
        self.combo_risk_level = QComboBox()
        self.combo_risk_level.addItems(["Conservative", "Moderate", "Aggressive"])
        self.combo_risk_level.setCurrentIndex(1)
        capital_layout.addWidget(self.combo_risk_level, 1, 1)
        
        capital_layout.addWidget(QLabel("Risque max par trade:"), 2, 0)
        self.spin_risk_per_trade = QDoubleSpinBox()
        self.spin_risk_per_trade.setRange(0.5, 10)
        self.spin_risk_per_trade.setValue(2)
        self.spin_risk_per_trade.setSuffix(" %")
        capital_layout.addWidget(self.spin_risk_per_trade, 2, 1)
        
        layout.addWidget(capital_group)
        
        # Configuration ML
        ml_group = QGroupBox("🤖 Configuration Machine Learning")
        ml_layout = QGridLayout(ml_group)
        
        ml_layout.addWidget(QLabel("Poids ML dans le score:"), 0, 0)
        self.spin_ml_weight = QSpinBox()
        self.spin_ml_weight.setRange(0, 50)
        self.spin_ml_weight.setValue(20)
        self.spin_ml_weight.setSuffix(" %")
        ml_layout.addWidget(self.spin_ml_weight, 0, 1)
        
        ml_layout.addWidget(QLabel("Nombre d'agents PPO:"), 1, 0)
        self.spin_ppo_agents = QSpinBox()
        self.spin_ppo_agents.setRange(1, 5)
        self.spin_ppo_agents.setValue(3)
        ml_layout.addWidget(self.spin_ppo_agents, 1, 1)
        
        btn_train_ml = QPushButton("🧠 Entraîner le modèle ML")
        btn_train_ml.clicked.connect(self.train_ml_model)
        ml_layout.addWidget(btn_train_ml, 2, 0, 1, 2)
        
        layout.addWidget(ml_group)
        
        # Refresh automatique
        refresh_group = QGroupBox("🔄 Actualisation")
        refresh_layout = QHBoxLayout(refresh_group)
        
        self.cb_auto_refresh = QCheckBox("Actualisation automatique")
        self.cb_auto_refresh.setChecked(True)
        self.cb_auto_refresh.stateChanged.connect(self.toggle_auto_refresh)
        refresh_layout.addWidget(self.cb_auto_refresh)
        
        refresh_layout.addWidget(QLabel("Intervalle:"))
        self.spin_refresh_interval = QSpinBox()
        self.spin_refresh_interval.setRange(30, 600)
        self.spin_refresh_interval.setValue(60)
        self.spin_refresh_interval.setSuffix(" sec")
        refresh_layout.addWidget(self.spin_refresh_interval)
        
        layout.addWidget(refresh_group)
        
        # Bouton appliquer
        btn_apply = QPushButton("✅ Appliquer la configuration")
        btn_apply.setStyleSheet("background-color: #00bf63; font-size: 14px; padding: 15px;")
        btn_apply.clicked.connect(self.apply_config)
        layout.addWidget(btn_apply)
        
        layout.addStretch()
    
    def _create_risk_tab(self, parent):
        """Crée l'onglet de gestion du risque"""
        layout = QVBoxLayout(parent)
        
        # Calculateur de position
        calc_group = QGroupBox("🧮 Calculateur de Position Optimal")
        calc_layout = QGridLayout(calc_group)
        
        calc_layout.addWidget(QLabel("Prix d'entrée:"), 0, 0)
        self.spin_entry_price = QDoubleSpinBox()
        self.spin_entry_price.setRange(0.00000001, 1000000)
        self.spin_entry_price.setDecimals(8)
        calc_layout.addWidget(self.spin_entry_price, 0, 1)
        
        calc_layout.addWidget(QLabel("Stop Loss:"), 1, 0)
        self.spin_stop_loss = QDoubleSpinBox()
        self.spin_stop_loss.setRange(0.00000001, 1000000)
        self.spin_stop_loss.setDecimals(8)
        calc_layout.addWidget(self.spin_stop_loss, 1, 1)
        
        calc_layout.addWidget(QLabel("Take Profit 1:"), 2, 0)
        self.spin_tp1 = QDoubleSpinBox()
        self.spin_tp1.setRange(0.00000001, 1000000)
        self.spin_tp1.setDecimals(8)
        calc_layout.addWidget(self.spin_tp1, 2, 1)
        
        btn_calc = QPushButton("📊 Calculer Position Optimale")
        btn_calc.clicked.connect(self.calculate_position)
        calc_layout.addWidget(btn_calc, 3, 0, 1, 2)
        
        self.label_position_result = QTextEdit()
        self.label_position_result.setReadOnly(True)
        self.label_position_result.setMaximumHeight(200)
        calc_layout.addWidget(self.label_position_result, 4, 0, 1, 2)
        
        layout.addWidget(calc_group)
        
        # Kelly Criterion
        kelly_group = QGroupBox("📐 Kelly Criterion")
        kelly_layout = QGridLayout(kelly_group)
        
        kelly_layout.addWidget(QLabel("Win Rate:"), 0, 0)
        self.spin_win_rate = QDoubleSpinBox()
        self.spin_win_rate.setRange(1, 99)
        self.spin_win_rate.setValue(55)
        self.spin_win_rate.setSuffix(" %")
        kelly_layout.addWidget(self.spin_win_rate, 0, 1)
        
        kelly_layout.addWidget(QLabel("Avg Win:"), 1, 0)
        self.spin_avg_win = QDoubleSpinBox()
        self.spin_avg_win.setRange(1, 100000)
        self.spin_avg_win.setValue(200)
        self.spin_avg_win.setPrefix("$ ")
        kelly_layout.addWidget(self.spin_avg_win, 1, 1)
        
        kelly_layout.addWidget(QLabel("Avg Loss:"), 2, 0)
        self.spin_avg_loss = QDoubleSpinBox()
        self.spin_avg_loss.setRange(1, 100000)
        self.spin_avg_loss.setValue(100)
        self.spin_avg_loss.setPrefix("$ ")
        kelly_layout.addWidget(self.spin_avg_loss, 2, 1)
        
        btn_kelly = QPushButton("📐 Calculer Kelly")
        btn_kelly.clicked.connect(self.calculate_kelly)
        kelly_layout.addWidget(btn_kelly, 3, 0, 1, 2)
        
        self.label_kelly_result = QLabel("")
        self.label_kelly_result.setStyleSheet("color: #00d9ff; font-size: 14px; padding: 10px;")
        kelly_layout.addWidget(self.label_kelly_result, 4, 0, 1, 2)
        
        layout.addWidget(kelly_group)
        
        layout.addStretch()
    
    def _create_news_tab(self, parent):
        """Crée l'onglet des news"""
        layout = QVBoxLayout(parent)
        
        # Filtres news
        filter_frame = QFrame()
        filter_layout = QHBoxLayout(filter_frame)
        
        filter_layout.addWidget(QLabel("🔍 Rechercher:"))
        self.input_news_search = QLineEdit()
        self.input_news_search.setPlaceholderText("Ticker, mot-clé, ou entreprise...")
        filter_layout.addWidget(self.input_news_search)
        
        filter_layout.addWidget(QLabel("Région:"))
        self.combo_news_region = QComboBox()
        self.combo_news_region.addItems(["Toutes", "USA", "FRANCE", "UK", "GLOBAL"])
        filter_layout.addWidget(self.combo_news_region)
        
        btn_search_news = QPushButton("🔍 Rechercher")
        btn_search_news.clicked.connect(self.search_news)
        filter_layout.addWidget(btn_search_news)
        
        layout.addWidget(filter_frame)
        
        # Table des news
        self.table_news = QTableWidget()
        self.table_news.setColumnCount(6)
        self.table_news.setHorizontalHeaderLabels([
            "Source", "Région", "Titre", "Sentiment", "Score", "Date"
        ])
        
        header = self.table_news.horizontalHeader()
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        
        layout.addWidget(self.table_news)
        
        # Alertes
        alerts_group = QGroupBox("🚨 Alertes High Impact")
        alerts_layout = QVBoxLayout(alerts_group)
        
        self.alerts_text = QTextEdit()
        self.alerts_text.setReadOnly(True)
        self.alerts_text.setMaximumHeight(150)
        alerts_layout.addWidget(self.alerts_text)
        
        layout.addWidget(alerts_group)
    
    def _create_ml_tab(self, parent):
        """Crée l'onglet ML Analytics"""
        layout = QVBoxLayout(parent)
        
        # Info ML
        info_frame = QFrame()
        info_frame.setStyleSheet("QFrame { background-color: #16213e; border-radius: 10px; padding: 15px; }")
        info_layout = QVBoxLayout(info_frame)
        
        title = QLabel("🤖 Machine Learning PPO (Proximal Policy Optimization)")
        title.setFont(QFont("Segoe UI", 16, QFont.Weight.Bold))
        title.setStyleSheet("color: #00d9ff;")
        info_layout.addWidget(title)
        
        desc = QLabel("""
        <p>Le modèle PPO est un algorithme d'apprentissage par renforcement state-of-the-art utilisé par OpenAI.</p>
        <p>Notre ensemble de 3 agents PPO analyse chaque opportunité et fournit:</p>
        <ul>
            <li><b>Signal de trading</b> (BUY/SELL/HOLD)</li>
            <li><b>Niveau de confiance</b> basé sur le consensus des agents</li>
            <li><b>Probabilité de mouvement</b> à 24h et 7 jours</li>
        </ul>
        """)
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #aaa;")
        info_layout.addWidget(desc)
        
        layout.addWidget(info_frame)
        
        # Statistiques ML
        stats_group = QGroupBox("📊 Statistiques du Modèle")
        stats_layout = QGridLayout(stats_group)
        
        self.ml_stats_labels = {}
        stats_items = [
            ("Episodes entraînés", "episodes", "0"),
            ("Reward moyen", "avg_reward", "0.00"),
            ("Policy Loss", "policy_loss", "0.00"),
            ("Value Loss", "value_loss", "0.00"),
        ]
        
        for i, (name, key, default) in enumerate(stats_items):
            stats_layout.addWidget(QLabel(f"{name}:"), i, 0)
            label = QLabel(default)
            label.setStyleSheet("color: #00d9ff; font-weight: bold;")
            self.ml_stats_labels[key] = label
            stats_layout.addWidget(label, i, 1)
        
        layout.addWidget(stats_group)
        
        # Top prédictions ML
        predictions_group = QGroupBox("🎯 Top Prédictions ML")
        predictions_layout = QVBoxLayout(predictions_group)
        
        self.ml_predictions_text = QTextEdit()
        self.ml_predictions_text.setReadOnly(True)
        predictions_layout.addWidget(self.ml_predictions_text)
        
        layout.addWidget(predictions_group)
    
    def refresh_data(self):
        """Actualise toutes les données"""
        self.btn_refresh.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.progress_label.setText("Démarrage du chargement...")
        self.status_bar.showMessage("🔄 Chargement des données mondiales...")
        
        # Récupérer les régions sélectionnées
        regions = {}
        for key, cb in self.region_checkboxes.items():
            regions[key] = cb.isChecked()
        
        # Lancer le worker de données
        self.data_worker = GlobalDataWorker(self.fetcher, regions)
        self.data_worker.progress.connect(self.on_data_progress)
        self.data_worker.finished.connect(self.on_data_received)
        self.data_worker.error.connect(self.on_data_error)
        self.data_worker.start()
    
    def on_data_progress(self, value: int, message: str):
        """Mise à jour de la progression"""
        self.progress_bar.setValue(value)
        self.progress_label.setText(message)
    
    def on_data_received(self, df: pd.DataFrame):
        """Callback quand les données sont reçues"""
        self.current_data = df
        self.progress_bar.setValue(50)
        self.progress_label.setText("Analyse des sentiments...")
        
        # Récupérer les news et sentiments
        try:
            self.global_news = self.news_analyzer.scrape_all_news()
            
            # Calculer les sentiments par ticker
            for ticker in df['ticker'].unique()[:50]:
                sentiment = self.news_analyzer.get_ticker_sentiment(ticker, self.global_news)
                self.news_sentiments[ticker] = sentiment.get('sentiment_score', 0.5)
            
            # Fear & Greed Index
            fg = self.fetcher.get_fear_greed_index()
            self.stat_fear_greed.findChild(QLabel, "statValue").setText(
                f"{fg['value']} ({fg['classification']})"
            )
        except Exception as e:
            print(f"Erreur news: {e}")
        
        self.progress_bar.setValue(70)
        self.progress_label.setText("Scoring ML en cours...")
        
        # Lancer le scoring ML
        self.scoring_worker = MLScoringWorker(
            self.scorer, df, self.news_sentiments, self.social_sentiments
        )
        self.scoring_worker.progress.connect(self.on_data_progress)
        self.scoring_worker.finished.connect(self.on_scoring_complete)
        self.scoring_worker.error.connect(self.on_data_error)
        self.scoring_worker.start()
    
    def on_scoring_complete(self, results: list):
        """Callback quand le scoring est terminé"""
        self.scored_data = results
        
        self.progress_bar.setValue(100)
        self.progress_label.setText("Terminé!")
        
        # Mettre à jour l'affichage
        self.update_table()
        self.update_stats()
        self.update_ml_analytics()
        self.update_region_stats()
        
        self.progress_bar.setVisible(False)
        self.progress_label.setText("")
        self.btn_refresh.setEnabled(True)
        
        # Timestamp
        now = datetime.now().strftime("%H:%M:%S")
        self.stat_last_update.findChild(QLabel, "statValue").setText(now)
        
        self.status_bar.showMessage(
            f"✅ {len(self.scored_data)} actifs analysés de {len(self.current_data['region'].unique()) if not self.current_data.empty else 0} régions"
        )
        
        # Redémarrer le timer
        if self.cb_auto_refresh.isChecked():
            self.refresh_timer.start(self.spin_refresh_interval.value() * 1000)
    
    def on_data_error(self, error: str):
        """Callback en cas d'erreur"""
        self.progress_bar.setVisible(False)
        self.progress_label.setText("")
        self.btn_refresh.setEnabled(True)
        self.status_bar.showMessage(f"❌ Erreur: {error}")
        QMessageBox.warning(self, "Erreur", f"Impossible de charger les données:\n{error}")
    
    def update_table(self):
        """Met à jour la table des opportunités"""
        self.table_opportunities.setRowCount(0)
        
        min_score = self.spin_min_score.value()
        signal_filter = self.combo_signal.currentText()
        region_filter = self.combo_region.currentText()
        
        # Filtrer par marché
        markets = []
        if self.cb_crypto.isChecked():
            markets.append('CRYPTO')
        if self.cb_stock.isChecked():
            markets.append('STOCK')
        if self.cb_etf.isChecked():
            markets.append('ETF')
        if self.cb_commodity.isChecked():
            markets.append('COMMODITY')
        if self.cb_forex.isChecked():
            markets.append('FOREX')
        
        for score in self.scored_data:
            # Filtres
            if score.total_score < min_score:
                continue
            if score.market not in markets:
                continue
            if region_filter != "Toutes" and score.region != region_filter:
                continue
            if signal_filter != "Tous" and signal_filter not in score.signal.value:
                continue
            
            row = self.table_opportunities.rowCount()
            self.table_opportunities.insertRow(row)
            
            # Ticker
            ticker_item = QTableWidgetItem(score.ticker)
            ticker_item.setFont(QFont("Consolas", 10, QFont.Weight.Bold))
            self.table_opportunities.setItem(row, 0, ticker_item)
            
            # Nom
            self.table_opportunities.setItem(row, 1, QTableWidgetItem(score.name[:25]))
            
            # Marché
            market_colors = {
                'CRYPTO': '#f39c12',
                'STOCK': '#3498db',
                'ETF': '#9b59b6',
                'COMMODITY': '#e74c3c',
                'FOREX': '#1abc9c'
            }
            market_item = QTableWidgetItem(score.market)
            market_item.setForeground(QBrush(QColor(market_colors.get(score.market, '#888'))))
            self.table_opportunities.setItem(row, 2, market_item)
            
            # Région
            region_item = QTableWidgetItem(score.region)
            region_item.setForeground(QBrush(QColor('#888')))
            self.table_opportunities.setItem(row, 3, region_item)
            
            # Prix
            self.table_opportunities.setItem(row, 4, QTableWidgetItem(f"{score.currency} {score.price:,.6g}"))
            
            # Change 24h
            change_val = score.momentum_score - 50
            change_item = QTableWidgetItem(f"{change_val:+.1f}")
            change_item.setForeground(QBrush(QColor('#00bf63' if change_val > 0 else '#e74c3c')))
            self.table_opportunities.setItem(row, 5, change_item)
            
            # Score total
            score_item = QTableWidgetItem(f"{score.total_score:.0f}")
            if score.total_score >= 80:
                score_item.setBackground(QBrush(QColor('#1e5631')))
                score_item.setForeground(QBrush(QColor('#00bf63')))
            elif score.total_score >= 65:
                score_item.setBackground(QBrush(QColor('#4a3f00')))
                score_item.setForeground(QBrush(QColor('#f39c12')))
            self.table_opportunities.setItem(row, 6, score_item)
            
            # ML Score
            ml_item = QTableWidgetItem(f"{score.ppo_score:.0f}")
            ml_item.setForeground(QBrush(QColor('#9b59b6')))
            self.table_opportunities.setItem(row, 7, ml_item)
            
            # Signal
            signal_colors = {
                SignalStrength.EXTREME_BULLISH: '#00ff00',
                SignalStrength.STRONG_BULLISH: '#00bf63',
                SignalStrength.BULLISH: '#7dcea0',
                SignalStrength.WEAK_BULLISH: '#a8d5ba',
                SignalStrength.NEUTRAL: '#888',
                SignalStrength.WEAK_BEARISH: '#f5b041',
                SignalStrength.BEARISH: '#f39c12',
                SignalStrength.STRONG_BEARISH: '#e74c3c',
                SignalStrength.EXTREME_BEARISH: '#ff0000'
            }
            signal_item = QTableWidgetItem(score.signal.value.split()[0])  # Juste l'emoji
            signal_item.setForeground(QBrush(QColor(signal_colors.get(score.signal, '#888'))))
            signal_item.setToolTip(score.signal.value)
            self.table_opportunities.setItem(row, 8, signal_item)
            
            # R:R
            rr_item = QTableWidgetItem(f"{score.risk_reward_ratio:.1f}")
            rr_item.setForeground(QBrush(QColor('#00bf63' if score.risk_reward_ratio >= 2 else '#888')))
            self.table_opportunities.setItem(row, 9, rr_item)
            
            # Stop Loss
            self.table_opportunities.setItem(row, 10, QTableWidgetItem(f"{score.stop_loss_pct:.1f}%"))
            
            # TP1
            self.table_opportunities.setItem(row, 11, QTableWidgetItem(f"{score.take_profit_1:,.4g}"))
            
            # Prob Up
            prob_item = QTableWidgetItem(f"{score.prob_up_24h:.0f}%")
            prob_item.setForeground(QBrush(QColor('#00bf63' if score.prob_up_24h > 55 else '#e74c3c')))
            self.table_opportunities.setItem(row, 12, prob_item)
            
            # Bouton détails
            btn_details = QPushButton("📋")
            btn_details.setMaximumWidth(35)
            btn_details.clicked.connect(lambda checked, s=score: self.show_details(s))
            self.table_opportunities.setCellWidget(row, 13, btn_details)
    
    def update_stats(self):
        """Met à jour les statistiques du header"""
        if not self.scored_data:
            return
        
        # Opportunités (score >= 70)
        opportunities = len([s for s in self.scored_data if s.total_score >= 70])
        self.stat_opportunities.findChild(QLabel, "statValue").setText(str(opportunities))
        
        # Score moyen
        avg_score = sum(s.total_score for s in self.scored_data) / len(self.scored_data)
        self.stat_avg_score.findChild(QLabel, "statValue").setText(f"{avg_score:.0f}")
        
        # ML Confiance moyenne
        avg_ml_conf = sum(s.ppo_confidence for s in self.scored_data) / len(self.scored_data)
        self.stat_ml_confidence.findChild(QLabel, "statValue").setText(f"{avg_ml_conf:.0f}%")
        
        # Nombre de marchés
        if not self.current_data.empty:
            n_markets = len(self.current_data['region'].unique())
            self.stat_markets.findChild(QLabel, "statValue").setText(str(n_markets))
    
    def update_ml_analytics(self):
        """Met à jour l'onglet ML Analytics"""
        # Stats du modèle
        stats = self.scorer.ppo_agent.training_stats
        self.ml_stats_labels['episodes'].setText(str(stats.get('episodes', 0)))
        
        if stats.get('total_rewards'):
            avg_reward = sum(stats['total_rewards'][-10:]) / min(10, len(stats['total_rewards']))
            self.ml_stats_labels['avg_reward'].setText(f"{avg_reward:.2f}")
        
        if stats.get('policy_losses'):
            self.ml_stats_labels['policy_loss'].setText(f"{stats['policy_losses'][-1]:.4f}")
        
        if stats.get('value_losses'):
            self.ml_stats_labels['value_loss'].setText(f"{stats['value_losses'][-1]:.4f}")
        
        # Top prédictions
        top_ml = sorted(self.scored_data, key=lambda x: x.ppo_score, reverse=True)[:10]
        
        html = "<table style='width: 100%;'>"
        html += "<tr style='color: #00d9ff;'><th>Ticker</th><th>ML Score</th><th>Signal</th><th>Confiance</th><th>Prob ↑</th></tr>"
        
        for s in top_ml:
            color = '#00bf63' if s.ppo_score > 70 else '#f39c12' if s.ppo_score > 50 else '#e74c3c'
            html += f"""
            <tr>
                <td><b>{s.ticker}</b></td>
                <td style='color: {color};'>{s.ppo_score:.0f}</td>
                <td>{s.ml_signal}</td>
                <td>{s.ppo_confidence:.0f}%</td>
                <td>{s.prob_up_24h:.0f}%</td>
            </tr>
            """
        
        html += "</table>"
        self.ml_predictions_text.setHtml(html)
    
    def update_region_stats(self):
        """Met à jour les statistiques par région"""
        if not self.scored_data:
            return
        
        region_data = {}
        for s in self.scored_data:
            if s.region not in region_data:
                region_data[s.region] = {'count': 0, 'scores': [], 'opportunities': 0}
            region_data[s.region]['count'] += 1
            region_data[s.region]['scores'].append(s.total_score)
            if s.total_score >= 70:
                region_data[s.region]['opportunities'] += 1
        
        html = "<table style='width: 100%;'>"
        html += "<tr style='color: #00d9ff;'><th>Région</th><th>Actifs</th><th>Score Moy</th><th>Opportunités</th></tr>"
        
        for region, data in sorted(region_data.items()):
            avg = sum(data['scores']) / len(data['scores'])
            html += f"""
            <tr>
                <td><b>{region}</b></td>
                <td>{data['count']}</td>
                <td>{avg:.0f}</td>
                <td style='color: #00bf63;'>{data['opportunities']}</td>
            </tr>
            """
        
        html += "</table>"
        self.region_stats_text.setHtml(html)
    
    def on_selection_changed(self):
        """Quand une ligne est sélectionnée"""
        rows = self.table_opportunities.selectionModel().selectedRows()
        if rows:
            row = rows[0].row()
            ticker = self.table_opportunities.item(row, 0).text()
            
            for score in self.scored_data:
                if score.ticker == ticker:
                    self.show_details(score)
                    break
    
    def show_details(self, score):
        """Affiche les détails d'une opportunité"""
        
        # Couleur du signal
        signal_color = '#00bf63' if 'BUY' in score.signal.value else '#e74c3c' if 'SELL' in score.signal.value else '#888'
        
        details = f"""
<div style='font-family: Segoe UI, Arial;'>
<h2 style='color: #00d9ff; margin-bottom: 5px;'>{score.ticker} - {score.name}</h2>
<p style='color: #888;'>{score.market} | {score.region} | {score.currency} {score.price:,.6g}</p>

<hr style='border-color: #2d3a4f;'>

<h3 style='color: {signal_color};'>🎯 {score.signal.value}</h3>

<table style='width: 100%; margin: 10px 0;'>
<tr><td style='color: #888;'>Score Total:</td><td style='color: #00d9ff; font-size: 20px;'><b>{score.total_score:.0f}/100</b></td></tr>
<tr><td style='color: #888;'>Score ML PPO:</td><td style='color: #9b59b6;'><b>{score.ppo_score:.0f}</b> (Confiance: {score.ppo_confidence:.0f}%)</td></tr>
<tr><td style='color: #888;'>Probabilité ↑ 24h:</td><td style='color: {"#00bf63" if score.prob_up_24h > 55 else "#e74c3c"};'>{score.prob_up_24h:.0f}%</td></tr>
<tr><td style='color: #888;'>Probabilité ↑ 7j:</td><td style='color: {"#00bf63" if score.prob_up_7d > 55 else "#e74c3c"};'>{score.prob_up_7d:.0f}%</td></tr>
</table>

<h3 style='color: #f39c12;'>📊 Détail des Scores</h3>
<table style='width: 100%;'>
<tr><td>Momentum:</td><td style='color: {"#00bf63" if score.momentum_score > 60 else "#e74c3c"};'>{score.momentum_score:.0f}</td>
<td>Volatilité:</td><td>{score.volatility_score:.0f}</td></tr>
<tr><td>Volume:</td><td>{score.volume_score:.0f}</td>
<td>Tendance:</td><td>{score.trend_score:.0f}</td></tr>
<tr><td>Technique:</td><td>{score.technical_score:.0f}</td>
<td>Sentiment:</td><td>{score.sentiment_score:.0f}</td></tr>
<tr><td>Risque:</td><td>{score.risk_score:.0f}</td>
<td>VAR 1j:</td><td>{score.var_1d:.2f}%</td></tr>
</table>

<h3 style='color: #00bf63;'>💰 Risk Management</h3>
<table style='width: 100%;'>
<tr><td>Stop Loss:</td><td style='color: #e74c3c;'>{score.currency} {score.stop_loss:,.6g} (-{score.stop_loss_pct:.1f}%)</td></tr>
<tr><td>Take Profit 1:</td><td style='color: #00bf63;'>{score.currency} {score.take_profit_1:,.6g}</td></tr>
<tr><td>Take Profit 2:</td><td style='color: #00bf63;'>{score.currency} {score.take_profit_2:,.6g}</td></tr>
<tr><td>Take Profit 3:</td><td style='color: #00bf63;'>{score.currency} {score.take_profit_3:,.6g}</td></tr>
<tr><td>Ratio R:R:</td><td style='color: #00d9ff;'><b>1:{score.risk_reward_ratio:.1f}</b></td></tr>
</table>

<h3 style='color: #9b59b6;'>🤖 Signal ML: {score.ml_signal}</h3>

<h3 style='color: #f39c12;'>📝 Analyse</h3>
<ul style='color: #aaa;'>
{''.join(f"<li>{r}</li>" for r in score.reasoning[:6])}
</ul>

<h3 style='color: #00d9ff;'>🔑 Facteurs Clés</h3>
<p style='color: #00bf63;'>{' | '.join(score.key_factors[:5]) if score.key_factors else 'Aucun facteur notable'}</p>

<p style='color: #555; font-size: 10px; margin-top: 20px;'>Analysé le {score.timestamp.strftime('%Y-%m-%d %H:%M:%S')}</p>
</div>
"""
        self.details_text.setHtml(details)
        
        # Préremplir le calculateur
        self.spin_entry_price.setValue(score.price)
        self.spin_stop_loss.setValue(score.stop_loss)
        self.spin_tp1.setValue(score.take_profit_1)
    
    def filter_table(self):
        """Filtre la table"""
        self.update_table()
    
    def calculate_position(self):
        """Calcule la taille de position"""
        capital = self.spin_capital.value()
        entry = self.spin_entry_price.value()
        stop = self.spin_stop_loss.value()
        tp1 = self.spin_tp1.value()
        
        risk_level = RiskLevel[self.combo_risk_level.currentText().upper()]
        
        position = self.risk_manager.calculate_position_size(
            capital, entry, stop, tp1, risk_level=risk_level
        )
        
        html = f"""
<h3 style='color: #00d9ff;'>📊 Résultat du Calcul</h3>
<table style='width: 100%;'>
<tr><td>Taille de position:</td><td style='color: #00bf63;'><b>{position.units:.6f} unités</b></td></tr>
<tr><td>Valeur totale:</td><td><b>${position.value:,.2f}</b></td></tr>
<tr><td>Risque:</td><td style='color: #e74c3c;'>${position.max_loss:.2f} ({position.risk_percent}%)</td></tr>
</table>

<h4 style='color: #00bf63;'>Gains Potentiels:</h4>
<ul>
<li>TP1: <span style='color: #00bf63;'>+${position.potential_gain_tp1:,.2f}</span></li>
<li>TP2: <span style='color: #00bf63;'>+${position.potential_gain_tp2:,.2f}</span></li>
<li>TP3: <span style='color: #00bf63;'>+${position.potential_gain_tp3:,.2f}</span></li>
</ul>

<p>Ratio R:R: <span style='color: #00d9ff; font-size: 16px;'><b>1:{position.risk_reward_ratio}</b></span></p>
"""
        self.label_position_result.setHtml(html)
    
    def calculate_kelly(self):
        """Calcule le Kelly Criterion"""
        win_rate = self.spin_win_rate.value() / 100
        avg_win = self.spin_avg_win.value()
        avg_loss = self.spin_avg_loss.value()
        
        kelly = self.risk_manager.kelly_criterion(win_rate, avg_win, avg_loss)
        
        self.label_kelly_result.setText(
            f"📐 Kelly Criterion: {kelly:.2f}% du capital par trade\n"
            f"Half-Kelly (recommandé): {kelly/2:.2f}%"
        )
    
    def search_news(self):
        """Recherche des news"""
        query = self.input_news_search.text()
        region = self.combo_news_region.currentText()
        
        # Filtrer les news
        news = self.global_news
        if query:
            news = [n for n in news if query.lower() in n.get('title', '').lower()]
        if region != "Toutes":
            news = [n for n in news if n.get('region') == region]
        
        # Mettre à jour la table
        self.table_news.setRowCount(0)
        
        for article in news[:50]:
            row = self.table_news.rowCount()
            self.table_news.insertRow(row)
            
            self.table_news.setItem(row, 0, QTableWidgetItem(article.get('source', 'N/A')[:20]))
            self.table_news.setItem(row, 1, QTableWidgetItem(article.get('region', 'N/A')))
            self.table_news.setItem(row, 2, QTableWidgetItem(article.get('title', '')[:80]))
            
            sentiment = article.get('sentiment', {})
            label = sentiment.get('label', 'NEUTRAL')
            score_val = sentiment.get('score', 0.5)
            
            colors = {
                'VERY_POSITIVE': '#00ff00',
                'POSITIVE': '#00bf63',
                'NEGATIVE': '#e74c3c',
                'VERY_NEGATIVE': '#ff0000',
                'NEUTRAL': '#888'
            }
            
            sentiment_item = QTableWidgetItem(label)
            sentiment_item.setForeground(QBrush(QColor(colors.get(label, '#888'))))
            self.table_news.setItem(row, 3, sentiment_item)
            
            self.table_news.setItem(row, 4, QTableWidgetItem(f"{score_val:.2f}"))
            self.table_news.setItem(row, 5, QTableWidgetItem(article.get('published', '')[:16]))
        
        # Alertes
        alerts = self.alert_detector.get_high_impact_events(news)
        if alerts:
            html = "<ul>"
            for alert in alerts[:10]:
                color = '#00bf63' if alert['impact_direction'] == 'BULLISH' else '#e74c3c' if alert['impact_direction'] == 'BEARISH' else '#f39c12'
                html += f"<li style='color: {color};'><b>[{', '.join(alert['categories'][:2])}]</b> {alert['title'][:60]}... <span style='color: #888;'>({alert['time_ago']})</span></li>"
            html += "</ul>"
            self.alerts_text.setHtml(html)
        else:
            self.alerts_text.setHtml("<p style='color: #888;'>Aucune alerte high impact détectée</p>")
    
    def train_ml_model(self):
        """Entraîne le modèle ML sur les données historiques"""
        if self.current_data.empty:
            QMessageBox.warning(self, "Erreur", "Veuillez d'abord charger des données!")
            return
        
        self.status_bar.showMessage("🧠 Entraînement du modèle ML en cours...")
        
        # Préparer les données historiques simulées
        historical = []
        for _, row in self.current_data.iterrows():
            historical.append(row.to_dict())
        
        # Entraîner
        try:
            self.scorer.ppo_agent.train_on_historical(historical, epochs=5)
            
            # Sauvegarder le modèle
            model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'ppo_model.json')
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            self.scorer.ppo_agent.save(model_path)
            
            self.update_ml_analytics()
            self.status_bar.showMessage("✅ Modèle ML entraîné et sauvegardé!")
            QMessageBox.information(self, "Succès", "Le modèle ML a été entraîné avec succès!")
        except Exception as e:
            QMessageBox.critical(self, "Erreur", f"Erreur lors de l'entraînement: {e}")
    
    def apply_config(self):
        """Applique la configuration"""
        self.user_config['capital'] = self.spin_capital.value()
        self.user_config['risk_level'] = RiskLevel[self.combo_risk_level.currentText().upper()]
        
        # Mettre à jour le poids ML
        self.scorer.weights['ppo_ml'] = self.spin_ml_weight.value() / 100
        
        QMessageBox.information(self, "Configuration", "Configuration appliquée!")
        self.refresh_data()
    
    def toggle_auto_refresh(self, state):
        """Active/désactive le refresh automatique"""
        if state:
            self.refresh_timer.start(self.spin_refresh_interval.value() * 1000)
        else:
            self.refresh_timer.stop()
    
    def export_to_excel(self):
        """Exporte vers Excel"""
        if not self.scored_data:
            QMessageBox.warning(self, "Export", "Aucune donnée à exporter!")
            return
        
        filename, _ = QFileDialog.getSaveFileName(
            self, "Exporter vers Excel",
            f"opportunities_ml_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
            "Excel Files (*.xlsx)"
        )
        
        if not filename:
            return
        
        try:
            data = []
            for s in self.scored_data:
                data.append({
                    'Ticker': s.ticker,
                    'Nom': s.name,
                    'Marché': s.market,
                    'Région': s.region,
                    'Prix': s.price,
                    'Devise': s.currency,
                    'Score Total': s.total_score,
                    'Score ML': s.ppo_score,
                    'Confiance ML': s.ppo_confidence,
                    'Signal': s.signal.value,
                    'Signal ML': s.ml_signal,
                    'Momentum': s.momentum_score,
                    'Volatilité': s.volatility_score,
                    'Volume': s.volume_score,
                    'Tendance': s.trend_score,
                    'Technique': s.technical_score,
                    'Sentiment': s.sentiment_score,
                    'Risque': s.risk_score,
                    'VAR 1j': s.var_1d,
                    'Sharpe': s.sharpe_estimate,
                    'R:R': s.risk_reward_ratio,
                    'Stop Loss': s.stop_loss,
                    'Stop Loss %': s.stop_loss_pct,
                    'TP1': s.take_profit_1,
                    'TP2': s.take_profit_2,
                    'TP3': s.take_profit_3,
                    'Prob Up 24h': s.prob_up_24h,
                    'Prob Up 7j': s.prob_up_7d,
                    'Facteurs Clés': ' | '.join(s.key_factors),
                    'Analyse': ' | '.join(s.reasoning[:3]),
                    'Timestamp': s.timestamp.strftime('%Y-%m-%d %H:%M:%S')
                })
            
            df = pd.DataFrame(data)
            df.to_excel(filename, index=False, sheet_name='Opportunités ML')
            
            QMessageBox.information(self, "Export", f"Export réussi!\n{filename}")
        except Exception as e:
            QMessageBox.critical(self, "Erreur", f"Erreur export: {e}")
    
    def closeEvent(self, event):
        """Nettoyage"""
        self.refresh_timer.stop()
        event.accept()
