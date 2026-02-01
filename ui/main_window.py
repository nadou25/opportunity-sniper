"""
🖥️ MAIN WINDOW - Interface Principale
Interface utilisateur avancée et légère
"""

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QTableWidget, QTableWidgetItem, QPushButton, QLabel, QLineEdit,
    QComboBox, QSpinBox, QDoubleSpinBox, QGroupBox, QTabWidget,
    QProgressBar, QCheckBox, QTextEdit, QSplitter, QHeaderView,
    QFrame, QScrollArea, QMessageBox, QFileDialog, QStatusBar
)
from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal
from PyQt6.QtGui import QFont, QColor, QBrush, QIcon

import pandas as pd
from datetime import datetime
import json
import os

from core.data_fetcher import DataFetcher
from core.scoring_engine import ScoringEngine, SignalType
from core.news_analyzer import NewsAnalyzer, AlertDetector
from core.risk_manager import RiskManager, RiskLevel


class DataWorker(QThread):
    """Thread worker pour récupérer les données"""
    finished = pyqtSignal(pd.DataFrame)
    error = pyqtSignal(str)
    progress = pyqtSignal(int)
    
    def __init__(self, fetcher: DataFetcher, stock_symbols: list = None):
        super().__init__()
        self.fetcher = fetcher
        self.stock_symbols = stock_symbols
    
    def run(self):
        try:
            self.progress.emit(25)
            df = self.fetcher.get_all_markets(self.stock_symbols)
            self.progress.emit(100)
            self.finished.emit(df)
        except Exception as e:
            self.error.emit(str(e))


class MainWindow(QMainWindow):
    """Fenêtre principale de l'application"""
    
    def __init__(self):
        super().__init__()
        
        self.setWindowTitle("🎯 Opportunity Sniper Pro v2.0")
        self.setMinimumSize(1400, 900)
        
        # Composants
        self.fetcher = DataFetcher()
        self.scorer = ScoringEngine()
        self.news_analyzer = NewsAnalyzer()
        self.alert_detector = AlertDetector()
        self.risk_manager = RiskManager()
        
        # Données
        self.current_data = pd.DataFrame()
        self.scored_data = []
        self.news_sentiments = {}
        
        # Configuration utilisateur
        self.user_config = {
            'capital': 10000,
            'risk_level': RiskLevel.MODERATE,
            'min_score': 60,
            'markets': ['CRYPTO', 'STOCK', 'ETF', 'COMMODITY'],
            'auto_refresh': True,
            'refresh_interval': 60,
            'custom_stocks': []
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
        tabs.addTab(tab_opportunities, "🎯 Opportunités")
        
        # Tab 2: Configuration
        tab_config = QWidget()
        self._create_config_tab(tab_config)
        tabs.addTab(tab_config, "⚙️ Configuration")
        
        # Tab 3: Analyse Risque
        tab_risk = QWidget()
        self._create_risk_tab(tab_risk)
        tabs.addTab(tab_risk, "🛡️ Risk Manager")
        
        # Tab 4: News
        tab_news = QWidget()
        self._create_news_tab(tab_news)
        tabs.addTab(tab_news, "📰 News & Sentiment")
        
        main_layout.addWidget(tabs)
        
        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Prêt - En attente de données...")
    
    def _create_header(self, parent_layout):
        """Crée le header avec les statistiques clés"""
        header_frame = QFrame()
        header_frame.setObjectName("headerFrame")
        header_frame.setStyleSheet("""
            #headerFrame {
                background-color: #0f3460;
                border-radius: 10px;
                padding: 10px;
            }
        """)
        
        header_layout = QHBoxLayout(header_frame)
        
        # Logo/Titre
        title_label = QLabel("🎯 OPPORTUNITY SNIPER PRO")
        title_label.setFont(QFont("Segoe UI", 18, QFont.Weight.Bold))
        title_label.setStyleSheet("color: #00d9ff;")
        header_layout.addWidget(title_label)
        
        header_layout.addStretch()
        
        # Stats cards
        self.stat_opportunities = self._create_stat_card("Opportunités", "0", "#00bf63")
        self.stat_avg_score = self._create_stat_card("Score Moyen", "0", "#f39c12")
        self.stat_market_sentiment = self._create_stat_card("Sentiment", "Neutral", "#00d9ff")
        self.stat_last_update = self._create_stat_card("Dernière MAJ", "--:--", "#888")
        
        header_layout.addWidget(self.stat_opportunities)
        header_layout.addWidget(self.stat_avg_score)
        header_layout.addWidget(self.stat_market_sentiment)
        header_layout.addWidget(self.stat_last_update)
        
        # Boutons d'action
        self.btn_refresh = QPushButton("🔄 Actualiser")
        self.btn_refresh.setObjectName("startBtn")
        self.btn_refresh.clicked.connect(self.refresh_data)
        header_layout.addWidget(self.btn_refresh)
        
        self.btn_export = QPushButton("📊 Exporter Excel")
        self.btn_export.setObjectName("exportBtn")
        self.btn_export.clicked.connect(self.export_to_excel)
        header_layout.addWidget(self.btn_export)
        
        parent_layout.addWidget(header_frame)
    
    def _create_stat_card(self, title: str, value: str, color: str) -> QFrame:
        """Crée une carte de statistique"""
        card = QFrame()
        card.setStyleSheet(f"""
            QFrame {{
                background-color: #16213e;
                border-radius: 8px;
                padding: 5px;
                min-width: 120px;
            }}
        """)
        
        layout = QVBoxLayout(card)
        layout.setSpacing(2)
        layout.setContentsMargins(10, 5, 10, 5)
        
        title_lbl = QLabel(title)
        title_lbl.setStyleSheet("color: #888; font-size: 11px;")
        title_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title_lbl)
        
        value_lbl = QLabel(value)
        value_lbl.setStyleSheet(f"color: {color}; font-size: 16px; font-weight: bold;")
        value_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        value_lbl.setObjectName("statValue")
        layout.addWidget(value_lbl)
        
        return card
    
    def _create_opportunities_tab(self, parent):
        """Crée l'onglet des opportunités"""
        layout = QVBoxLayout(parent)
        
        # Filtres
        filter_frame = QFrame()
        filter_layout = QHBoxLayout(filter_frame)
        
        filter_layout.addWidget(QLabel("Marchés:"))
        
        self.cb_crypto = QCheckBox("Crypto")
        self.cb_crypto.setChecked(True)
        self.cb_stock = QCheckBox("Actions")
        self.cb_stock.setChecked(True)
        self.cb_etf = QCheckBox("ETF")
        self.cb_etf.setChecked(True)
        self.cb_commodity = QCheckBox("Matières 1ères")
        self.cb_commodity.setChecked(True)
        
        filter_layout.addWidget(self.cb_crypto)
        filter_layout.addWidget(self.cb_stock)
        filter_layout.addWidget(self.cb_etf)
        filter_layout.addWidget(self.cb_commodity)
        
        filter_layout.addWidget(QLabel("Score min:"))
        self.spin_min_score = QSpinBox()
        self.spin_min_score.setRange(0, 100)
        self.spin_min_score.setValue(60)
        self.spin_min_score.valueChanged.connect(self.filter_table)
        filter_layout.addWidget(self.spin_min_score)
        
        filter_layout.addWidget(QLabel("Signal:"))
        self.combo_signal = QComboBox()
        self.combo_signal.addItems(["Tous", "STRONG BUY", "BUY", "HOLD", "SELL"])
        self.combo_signal.currentTextChanged.connect(self.filter_table)
        filter_layout.addWidget(self.combo_signal)
        
        filter_layout.addStretch()
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximumWidth(200)
        self.progress_bar.setVisible(False)
        filter_layout.addWidget(self.progress_bar)
        
        layout.addWidget(filter_frame)
        
        # Splitter pour table + détails
        splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # Table des opportunités
        self.table_opportunities = QTableWidget()
        self.table_opportunities.setColumnCount(12)
        self.table_opportunities.setHorizontalHeaderLabels([
            "Ticker", "Nom", "Marché", "Prix", "Δ24h", "Score", 
            "Signal", "R:R", "Stop Loss", "TP1", "TP2", "Actions"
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
        
        details_title = QLabel("📋 Détails")
        details_title.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
        details_layout.addWidget(details_title)
        
        self.details_text = QTextEdit()
        self.details_text.setReadOnly(True)
        self.details_text.setStyleSheet("""
            QTextEdit {
                background-color: #16213e;
                border: 1px solid #2d3a4f;
                border-radius: 8px;
                padding: 10px;
                font-family: 'Consolas', monospace;
            }
        """)
        details_layout.addWidget(self.details_text)
        
        splitter.addWidget(details_widget)
        splitter.setSizes([900, 400])
        
        layout.addWidget(splitter)
    
    def _create_config_tab(self, parent):
        """Crée l'onglet de configuration"""
        layout = QVBoxLayout(parent)
        
        # Configuration du capital
        capital_group = QGroupBox("💰 Capital & Risque")
        capital_layout = QGridLayout(capital_group)
        
        capital_layout.addWidget(QLabel("Capital disponible ($):"), 0, 0)
        self.spin_capital = QDoubleSpinBox()
        self.spin_capital.setRange(100, 10000000)
        self.spin_capital.setValue(10000)
        self.spin_capital.setPrefix("$ ")
        capital_layout.addWidget(self.spin_capital, 0, 1)
        
        capital_layout.addWidget(QLabel("Niveau de risque:"), 1, 0)
        self.combo_risk_level = QComboBox()
        self.combo_risk_level.addItems(["Conservative", "Moderate", "Aggressive"])
        self.combo_risk_level.setCurrentIndex(1)
        capital_layout.addWidget(self.combo_risk_level, 1, 1)
        
        capital_layout.addWidget(QLabel("Risque max par trade (%):"), 2, 0)
        self.spin_risk_per_trade = QDoubleSpinBox()
        self.spin_risk_per_trade.setRange(0.5, 10)
        self.spin_risk_per_trade.setValue(2)
        self.spin_risk_per_trade.setSuffix(" %")
        capital_layout.addWidget(self.spin_risk_per_trade, 2, 1)
        
        layout.addWidget(capital_group)
        
        # Symboles personnalisés
        symbols_group = QGroupBox("📊 Symboles personnalisés")
        symbols_layout = QVBoxLayout(symbols_group)
        
        symbols_layout.addWidget(QLabel("Actions/ETF supplémentaires (séparés par virgule):"))
        self.input_custom_stocks = QLineEdit()
        self.input_custom_stocks.setPlaceholderText("AAPL, MSFT, TSLA, SPY, QQQ...")
        symbols_layout.addWidget(self.input_custom_stocks)
        
        layout.addWidget(symbols_group)
        
        # Configuration du scoring
        scoring_group = QGroupBox("🎯 Pondération du Score")
        scoring_layout = QGridLayout(scoring_group)
        
        self.weight_sliders = {}
        weights = [
            ("Momentum", 20), ("Volatilité", 15), ("Volume", 15),
            ("Tendance", 20), ("Technique", 20), ("Sentiment", 10)
        ]
        
        for i, (name, default) in enumerate(weights):
            scoring_layout.addWidget(QLabel(f"{name}:"), i, 0)
            spin = QSpinBox()
            spin.setRange(0, 100)
            spin.setValue(default)
            spin.setSuffix(" %")
            self.weight_sliders[name.lower()] = spin
            scoring_layout.addWidget(spin, i, 1)
        
        layout.addWidget(scoring_group)
        
        # Refresh automatique
        refresh_group = QGroupBox("🔄 Actualisation")
        refresh_layout = QHBoxLayout(refresh_group)
        
        self.cb_auto_refresh = QCheckBox("Actualisation automatique")
        self.cb_auto_refresh.setChecked(True)
        self.cb_auto_refresh.stateChanged.connect(self.toggle_auto_refresh)
        refresh_layout.addWidget(self.cb_auto_refresh)
        
        refresh_layout.addWidget(QLabel("Intervalle (sec):"))
        self.spin_refresh_interval = QSpinBox()
        self.spin_refresh_interval.setRange(30, 600)
        self.spin_refresh_interval.setValue(60)
        refresh_layout.addWidget(self.spin_refresh_interval)
        
        layout.addWidget(refresh_group)
        
        # Bouton appliquer
        btn_apply = QPushButton("✅ Appliquer la configuration")
        btn_apply.clicked.connect(self.apply_config)
        layout.addWidget(btn_apply)
        
        layout.addStretch()
    
    def _create_risk_tab(self, parent):
        """Crée l'onglet de gestion du risque"""
        layout = QVBoxLayout(parent)
        
        # Calculateur de position
        calc_group = QGroupBox("🧮 Calculateur de Position")
        calc_layout = QGridLayout(calc_group)
        
        calc_layout.addWidget(QLabel("Prix d'entrée:"), 0, 0)
        self.spin_entry_price = QDoubleSpinBox()
        self.spin_entry_price.setRange(0.0001, 1000000)
        self.spin_entry_price.setDecimals(6)
        calc_layout.addWidget(self.spin_entry_price, 0, 1)
        
        calc_layout.addWidget(QLabel("Stop Loss:"), 1, 0)
        self.spin_stop_loss = QDoubleSpinBox()
        self.spin_stop_loss.setRange(0.0001, 1000000)
        self.spin_stop_loss.setDecimals(6)
        calc_layout.addWidget(self.spin_stop_loss, 1, 1)
        
        calc_layout.addWidget(QLabel("Take Profit 1:"), 2, 0)
        self.spin_tp1 = QDoubleSpinBox()
        self.spin_tp1.setRange(0.0001, 1000000)
        self.spin_tp1.setDecimals(6)
        calc_layout.addWidget(self.spin_tp1, 2, 1)
        
        btn_calc = QPushButton("Calculer Position")
        btn_calc.clicked.connect(self.calculate_position)
        calc_layout.addWidget(btn_calc, 3, 0, 1, 2)
        
        self.label_position_result = QLabel("")
        self.label_position_result.setWordWrap(True)
        self.label_position_result.setStyleSheet("color: #00d9ff; padding: 10px;")
        calc_layout.addWidget(self.label_position_result, 4, 0, 1, 2)
        
        layout.addWidget(calc_group)
        
        # Simulation Monte Carlo
        mc_group = QGroupBox("🎲 Simulation Monte Carlo")
        mc_layout = QGridLayout(mc_group)
        
        mc_layout.addWidget(QLabel("Win Rate (%):"), 0, 0)
        self.spin_win_rate = QDoubleSpinBox()
        self.spin_win_rate.setRange(1, 99)
        self.spin_win_rate.setValue(55)
        mc_layout.addWidget(self.spin_win_rate, 0, 1)
        
        mc_layout.addWidget(QLabel("Gain moyen ($):"), 1, 0)
        self.spin_avg_win = QDoubleSpinBox()
        self.spin_avg_win.setRange(1, 100000)
        self.spin_avg_win.setValue(200)
        mc_layout.addWidget(self.spin_avg_win, 1, 1)
        
        mc_layout.addWidget(QLabel("Perte moyenne ($):"), 2, 0)
        self.spin_avg_loss = QDoubleSpinBox()
        self.spin_avg_loss.setRange(1, 100000)
        self.spin_avg_loss.setValue(100)
        mc_layout.addWidget(self.spin_avg_loss, 2, 1)
        
        btn_simulate = QPushButton("🎲 Simuler (1000 scénarios)")
        btn_simulate.clicked.connect(self.run_monte_carlo)
        mc_layout.addWidget(btn_simulate, 3, 0, 1, 2)
        
        self.label_mc_result = QTextEdit()
        self.label_mc_result.setReadOnly(True)
        self.label_mc_result.setMaximumHeight(150)
        mc_layout.addWidget(self.label_mc_result, 4, 0, 1, 2)
        
        layout.addWidget(mc_group)
        
        layout.addStretch()
    
    def _create_news_tab(self, parent):
        """Crée l'onglet des news"""
        layout = QVBoxLayout(parent)
        
        # Recherche
        search_layout = QHBoxLayout()
        search_layout.addWidget(QLabel("Rechercher:"))
        self.input_news_search = QLineEdit()
        self.input_news_search.setPlaceholderText("Ticker ou mot-clé...")
        search_layout.addWidget(self.input_news_search)
        
        btn_search_news = QPushButton("🔍 Rechercher")
        btn_search_news.clicked.connect(self.search_news)
        search_layout.addWidget(btn_search_news)
        
        layout.addLayout(search_layout)
        
        # Liste des news
        self.table_news = QTableWidget()
        self.table_news.setColumnCount(5)
        self.table_news.setHorizontalHeaderLabels([
            "Source", "Titre", "Sentiment", "Score", "Date"
        ])
        
        header = self.table_news.horizontalHeader()
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        
        layout.addWidget(self.table_news)
        
        # Alertes
        alerts_group = QGroupBox("🚨 Alertes Détectées")
        alerts_layout = QVBoxLayout(alerts_group)
        
        self.alerts_text = QTextEdit()
        self.alerts_text.setReadOnly(True)
        self.alerts_text.setMaximumHeight(150)
        alerts_layout.addWidget(self.alerts_text)
        
        layout.addWidget(alerts_group)
    
    def refresh_data(self):
        """Actualise toutes les données"""
        self.btn_refresh.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.status_bar.showMessage("Chargement des données...")
        
        # Récupérer les symboles personnalisés
        custom_stocks = [s.strip().upper() for s in 
                        self.input_custom_stocks.text().split(',') if s.strip()]
        
        # Lancer le worker
        self.worker = DataWorker(self.fetcher, custom_stocks if custom_stocks else None)
        self.worker.progress.connect(self.progress_bar.setValue)
        self.worker.finished.connect(self.on_data_received)
        self.worker.error.connect(self.on_data_error)
        self.worker.start()
    
    def on_data_received(self, df: pd.DataFrame):
        """Callback quand les données sont reçues"""
        self.current_data = df
        self.progress_bar.setValue(50)
        
        # Récupérer les sentiments (asynchrone simplifié)
        if not df.empty:
            tickers = df['ticker'].head(20).tolist()
            self.news_sentiments = self.news_analyzer.get_market_sentiment(tickers)
        
        self.progress_bar.setValue(75)
        
        # Scorer les données
        self.scored_data = self.scorer.batch_score(df, self.news_sentiments)
        
        self.progress_bar.setValue(90)
        
        # Mettre à jour l'affichage
        self.update_table()
        self.update_stats()
        
        self.progress_bar.setValue(100)
        self.progress_bar.setVisible(False)
        self.btn_refresh.setEnabled(True)
        
        # Mettre à jour le timestamp
        now = datetime.now().strftime("%H:%M:%S")
        self.stat_last_update.findChild(QLabel, "statValue").setText(now)
        
        self.status_bar.showMessage(f"Données actualisées - {len(self.scored_data)} actifs analysés")
        
        # Redémarrer le timer si auto-refresh activé
        if self.cb_auto_refresh.isChecked():
            self.refresh_timer.start(self.spin_refresh_interval.value() * 1000)
    
    def on_data_error(self, error: str):
        """Callback en cas d'erreur"""
        self.progress_bar.setVisible(False)
        self.btn_refresh.setEnabled(True)
        self.status_bar.showMessage(f"Erreur: {error}")
        QMessageBox.warning(self, "Erreur", f"Impossible de charger les données:\n{error}")
    
    def update_table(self):
        """Met à jour la table des opportunités"""
        self.table_opportunities.setRowCount(0)
        
        min_score = self.spin_min_score.value()
        signal_filter = self.combo_signal.currentText()
        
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
        
        for score in self.scored_data:
            # Filtres
            if score.total_score < min_score:
                continue
            if score.market not in markets:
                continue
            if signal_filter != "Tous" and signal_filter not in score.signal.value:
                continue
            
            row = self.table_opportunities.rowCount()
            self.table_opportunities.insertRow(row)
            
            # Ticker
            self.table_opportunities.setItem(row, 0, QTableWidgetItem(score.ticker))
            
            # Nom
            self.table_opportunities.setItem(row, 1, QTableWidgetItem(score.name[:30]))
            
            # Marché
            market_item = QTableWidgetItem(score.market)
            market_colors = {
                'CRYPTO': '#f39c12',
                'STOCK': '#3498db',
                'ETF': '#9b59b6',
                'COMMODITY': '#e74c3c'
            }
            market_item.setForeground(QBrush(QColor(market_colors.get(score.market, '#888'))))
            self.table_opportunities.setItem(row, 2, market_item)
            
            # Prix
            price_str = f"${score.price:,.6g}"
            self.table_opportunities.setItem(row, 3, QTableWidgetItem(price_str))
            
            # Change 24h
            change_item = QTableWidgetItem(f"{score.momentum_score:.1f}%")
            if score.momentum_score > 60:
                change_item.setForeground(QBrush(QColor('#00bf63')))
            elif score.momentum_score < 40:
                change_item.setForeground(QBrush(QColor('#e74c3c')))
            self.table_opportunities.setItem(row, 4, change_item)
            
            # Score
            score_item = QTableWidgetItem(f"{score.total_score:.0f}")
            if score.total_score >= 80:
                score_item.setBackground(QBrush(QColor('#1e5631')))
                score_item.setForeground(QBrush(QColor('#00bf63')))
            elif score.total_score >= 65:
                score_item.setBackground(QBrush(QColor('#4a3f00')))
                score_item.setForeground(QBrush(QColor('#f39c12')))
            self.table_opportunities.setItem(row, 5, score_item)
            
            # Signal
            signal_item = QTableWidgetItem(score.signal.value)
            signal_colors = {
                SignalType.STRONG_BUY: '#00bf63',
                SignalType.BUY: '#7dcea0',
                SignalType.HOLD: '#888',
                SignalType.SELL: '#f39c12',
                SignalType.STRONG_SELL: '#e74c3c'
            }
            signal_item.setForeground(QBrush(QColor(signal_colors.get(score.signal, '#888'))))
            self.table_opportunities.setItem(row, 6, signal_item)
            
            # Risk/Reward
            rr_item = QTableWidgetItem(f"{score.risk_reward_ratio:.2f}")
            if score.risk_reward_ratio >= 2:
                rr_item.setForeground(QBrush(QColor('#00bf63')))
            self.table_opportunities.setItem(row, 7, rr_item)
            
            # Stop Loss
            self.table_opportunities.setItem(row, 8, QTableWidgetItem(f"${score.stop_loss:,.6g}"))
            
            # TP1
            self.table_opportunities.setItem(row, 9, QTableWidgetItem(f"${score.take_profit_1:,.6g}"))
            
            # TP2
            self.table_opportunities.setItem(row, 10, QTableWidgetItem(f"${score.take_profit_2:,.6g}"))
            
            # Bouton détails
            btn_details = QPushButton("📋")
            btn_details.setMaximumWidth(40)
            btn_details.clicked.connect(lambda checked, s=score: self.show_details(s))
            self.table_opportunities.setCellWidget(row, 11, btn_details)
    
    def update_stats(self):
        """Met à jour les statistiques du header"""
        if not self.scored_data:
            return
        
        # Nombre d'opportunités (score >= 65)
        opportunities = len([s for s in self.scored_data if s.total_score >= 65])
        self.stat_opportunities.findChild(QLabel, "statValue").setText(str(opportunities))
        
        # Score moyen
        avg_score = sum(s.total_score for s in self.scored_data) / len(self.scored_data)
        self.stat_avg_score.findChild(QLabel, "statValue").setText(f"{avg_score:.0f}")
        
        # Sentiment de marché
        market_sentiment = self.news_sentiments.get('_MARKET_', 0.5)
        if market_sentiment > 0.6:
            sentiment_label = "🟢 Bullish"
        elif market_sentiment < 0.4:
            sentiment_label = "🔴 Bearish"
        else:
            sentiment_label = "⚪ Neutral"
        self.stat_market_sentiment.findChild(QLabel, "statValue").setText(sentiment_label)
    
    def filter_table(self):
        """Filtre la table selon les critères"""
        self.update_table()
    
    def on_selection_changed(self):
        """Quand une ligne est sélectionnée"""
        rows = self.table_opportunities.selectionModel().selectedRows()
        if rows:
            row = rows[0].row()
            ticker = self.table_opportunities.item(row, 0).text()
            
            # Trouver le score correspondant
            for score in self.scored_data:
                if score.ticker == ticker:
                    self.show_details(score)
                    break
    
    def show_details(self, score):
        """Affiche les détails d'une opportunité"""
        details = f"""
<h2 style='color: #00d9ff;'>{score.ticker} - {score.name}</h2>
<p><b>Marché:</b> {score.market} | <b>Prix:</b> ${score.price:,.6g}</p>

<h3 style='color: #f39c12;'>📊 Scores</h3>
<table style='width: 100%;'>
<tr><td>Momentum:</td><td style='color: {"#00bf63" if score.momentum_score > 60 else "#e74c3c"};'>{score.momentum_score:.1f}/100</td></tr>
<tr><td>Volatilité:</td><td>{score.volatility_score:.1f}/100</td></tr>
<tr><td>Volume:</td><td>{score.volume_score:.1f}/100</td></tr>
<tr><td>Tendance:</td><td>{score.trend_score:.1f}/100</td></tr>
<tr><td>Technique:</td><td>{score.technical_score:.1f}/100</td></tr>
<tr><td>Sentiment:</td><td>{score.sentiment_score:.1f}/100</td></tr>
<tr><td><b>TOTAL:</b></td><td style='color: #00d9ff; font-size: 18px;'><b>{score.total_score:.0f}/100</b></td></tr>
</table>

<h3 style='color: #00bf63;'>🎯 Signal: {score.signal.value}</h3>

<h3 style='color: #9b59b6;'>💰 Risk/Reward</h3>
<p>
<b>Stop Loss:</b> ${score.stop_loss:,.6g}<br>
<b>Take Profit 1:</b> ${score.take_profit_1:,.6g}<br>
<b>Take Profit 2:</b> ${score.take_profit_2:,.6g}<br>
<b>Take Profit 3:</b> ${score.take_profit_3:,.6g}<br>
<b>Ratio R:R:</b> {score.risk_reward_ratio:.2f}
</p>

<h3 style='color: #f39c12;'>📝 Analyse</h3>
<ul>
{''.join(f"<li>{r}</li>" for r in score.reasoning)}
</ul>

<p style='color: #666; font-size: 10px;'>Analysé le {score.timestamp.strftime('%Y-%m-%d %H:%M:%S')}</p>
"""
        self.details_text.setHtml(details)
        
        # Préremplir le calculateur de position
        self.spin_entry_price.setValue(score.price)
        self.spin_stop_loss.setValue(score.stop_loss)
        self.spin_tp1.setValue(score.take_profit_1)
    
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
        
        result = f"""
📊 <b>Résultat du calcul</b>

💰 <b>Taille de position:</b> {position.units:.4f} unités
💵 <b>Valeur:</b> ${position.value:,.2f}
⚠️ <b>Risque:</b> ${position.max_loss:.2f} ({position.risk_percent}% du capital)

🎯 <b>Gains potentiels:</b>
   • TP1: +${position.potential_gain_tp1:,.2f}
   • TP2: +${position.potential_gain_tp2:,.2f}
   • TP3: +${position.potential_gain_tp3:,.2f}

📈 <b>Ratio Risk/Reward:</b> 1:{position.risk_reward_ratio}
"""
        self.label_position_result.setText(result.replace('\n', '<br>'))
    
    def run_monte_carlo(self):
        """Lance une simulation Monte Carlo"""
        win_rate = self.spin_win_rate.value() / 100
        avg_win = self.spin_avg_win.value()
        avg_loss = self.spin_avg_loss.value()
        capital = self.spin_capital.value()
        
        results = self.risk_manager.monte_carlo_simulation(
            win_rate, avg_win, avg_loss, 
            num_trades=100, simulations=1000,
            initial_capital=capital
        )
        
        kelly = self.risk_manager.kelly_criterion(win_rate, avg_win, avg_loss)
        
        text = f"""
🎲 <b>Simulation Monte Carlo</b> (1000 scénarios, 100 trades)

<b>Capital initial:</b> ${capital:,.2f}

<b>Résultats après 100 trades:</b>
• Capital médian: ${results['median_capital']:,.2f}
• Capital moyen: ${results['mean_capital']:,.2f}
• Meilleur cas (95%): ${results['percentile_95']:,.2f}
• Pire cas (5%): ${results['percentile_5']:,.2f}

<b>Risques:</b>
• Drawdown moyen max: {results['avg_max_drawdown']:.1f}%
• Probabilité de ruine: {results['ruin_probability']:.1f}%

<b>Kelly Criterion:</b> {kelly:.2f}% par trade recommandé
"""
        self.label_mc_result.setHtml(text)
    
    def search_news(self):
        """Recherche des news"""
        query = self.input_news_search.text()
        
        news = self.news_analyzer.scrape_news(query if query else None)
        alerts = self.alert_detector.detect_alerts(news)
        
        # Mettre à jour la table
        self.table_news.setRowCount(0)
        
        for article in news:
            row = self.table_news.rowCount()
            self.table_news.insertRow(row)
            
            self.table_news.setItem(row, 0, QTableWidgetItem(article.get('source', 'N/A')))
            self.table_news.setItem(row, 1, QTableWidgetItem(article.get('title', '')[:100]))
            
            sentiment = article.get('sentiment', {})
            label = sentiment.get('label', 'NEUTRAL')
            score = sentiment.get('score', 0.5)
            
            sentiment_item = QTableWidgetItem(label)
            colors = {'POSITIVE': '#00bf63', 'NEGATIVE': '#e74c3c', 'NEUTRAL': '#888'}
            sentiment_item.setForeground(QBrush(QColor(colors.get(label, '#888'))))
            self.table_news.setItem(row, 2, sentiment_item)
            
            self.table_news.setItem(row, 3, QTableWidgetItem(f"{score:.2f}"))
            self.table_news.setItem(row, 4, QTableWidgetItem(article.get('published', '')[:20]))
        
        # Afficher les alertes
        if alerts:
            alerts_html = "<ul>"
            for alert in alerts:
                color = '#e74c3c' if 'negative' in alert['type'] else '#00bf63'
                alerts_html += f"<li style='color: {color};'><b>{alert['ticker']}:</b> {alert['title'][:80]}...</li>"
            alerts_html += "</ul>"
            self.alerts_text.setHtml(alerts_html)
        else:
            self.alerts_text.setHtml("<p style='color: #888;'>Aucune alerte détectée</p>")
    
    def apply_config(self):
        """Applique la configuration"""
        # Mettre à jour les poids du scorer
        weights = {}
        for key, spin in self.weight_sliders.items():
            weights[key] = spin.value() / 100
        
        self.scorer.config['weights'] = weights
        
        # Mettre à jour le niveau de risque
        risk_level_str = self.combo_risk_level.currentText()
        self.user_config['risk_level'] = RiskLevel[risk_level_str.upper()]
        self.user_config['capital'] = self.spin_capital.value()
        
        QMessageBox.information(self, "Configuration", "Configuration appliquée avec succès!")
        
        # Relancer l'analyse avec la nouvelle config
        self.refresh_data()
    
    def toggle_auto_refresh(self, state):
        """Active/désactive le refresh automatique"""
        if state:
            interval = self.spin_refresh_interval.value() * 1000
            self.refresh_timer.start(interval)
        else:
            self.refresh_timer.stop()
    
    def export_to_excel(self):
        """Exporte les résultats vers Excel"""
        if not self.scored_data:
            QMessageBox.warning(self, "Export", "Aucune donnée à exporter!")
            return
        
        filename, _ = QFileDialog.getSaveFileName(
            self, "Exporter vers Excel", 
            f"opportunities_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
            "Excel Files (*.xlsx)"
        )
        
        if not filename:
            return
        
        try:
            # Préparer les données
            data = []
            for score in self.scored_data:
                data.append({
                    'Ticker': score.ticker,
                    'Nom': score.name,
                    'Marché': score.market,
                    'Prix': score.price,
                    'Score Total': score.total_score,
                    'Signal': score.signal.value,
                    'Momentum': score.momentum_score,
                    'Volatilité': score.volatility_score,
                    'Volume': score.volume_score,
                    'Tendance': score.trend_score,
                    'Technique': score.technical_score,
                    'Sentiment': score.sentiment_score,
                    'Risque': score.risk_score,
                    'R:R Ratio': score.risk_reward_ratio,
                    'Stop Loss': score.stop_loss,
                    'TP1': score.take_profit_1,
                    'TP2': score.take_profit_2,
                    'TP3': score.take_profit_3,
                    'Analyse': ' | '.join(score.reasoning),
                    'Timestamp': score.timestamp.strftime('%Y-%m-%d %H:%M:%S')
                })
            
            df = pd.DataFrame(data)
            
            # Créer le fichier Excel avec mise en forme
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                df.to_excel(writer, sheet_name='Opportunités', index=False)
                
                # Ajouter une feuille de résumé
                summary_data = {
                    'Métrique': [
                        'Date d\'export',
                        'Nombre total d\'actifs',
                        'Opportunités (Score >= 65)',
                        'Strong Buy',
                        'Score moyen',
                        'Capital configuré'
                    ],
                    'Valeur': [
                        datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                        len(self.scored_data),
                        len([s for s in self.scored_data if s.total_score >= 65]),
                        len([s for s in self.scored_data if s.signal == SignalType.STRONG_BUY]),
                        f"{sum(s.total_score for s in self.scored_data) / len(self.scored_data):.1f}",
                        f"${self.spin_capital.value():,.2f}"
                    ]
                }
                pd.DataFrame(summary_data).to_excel(writer, sheet_name='Résumé', index=False)
            
            QMessageBox.information(self, "Export", f"Export réussi!\n{filename}")
            
        except Exception as e:
            QMessageBox.critical(self, "Erreur", f"Erreur lors de l'export:\n{str(e)}")
    
    def closeEvent(self, event):
        """Nettoyage à la fermeture"""
        self.refresh_timer.stop()
        event.accept()
