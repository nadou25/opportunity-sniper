"""
🎯 OPPORTUNITY SNIPER ULTRA v5.0 MEGA - Yahoo Finance ML Edition
Application avancée de détection d'opportunités avec Machine Learning

NOUVEAUTÉS v5.0 MEGA:
- Data Fetcher MEGA: 1200+ actifs couverts
- 15 pays: USA, France, UK, Allemagne, Japon, Chine, Canada, Australie...
- 12 secteurs: Gaming, IA, Santé, Défense, Matières Premières...
- ML Ensemble Ultra-Avancé (5 PPO + 2 DQN)
- 250+ cryptos via CoinGecko
- 100+ ETFs sectoriels
- Filtres par secteur et région

Par Naknak pour Nadir
"""

import sys
import os

# Ajouter le chemin du projet
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont

# Essayer d'importer la version ULTRA v5.0 MEGA
try:
    from ui.ultra_window import UltraMainWindow as MainWindow
    VERSION = "5.0 MEGA"
    MODE = "ULTRA MEGA"
except ImportError:
    try:
        from ui.main_window_v3 import MainWindowV3 as MainWindow
        VERSION = "3.0 ML PPO"
        MODE = "ML"
    except ImportError:
        from ui.main_window import MainWindow
        VERSION = "2.0"
        MODE = "BASIC"


def main():
    # Configuration de l'application
    app = QApplication(sys.argv)
    app.setApplicationName("Opportunity Sniper ULTRA")
    app.setApplicationVersion(VERSION)
    app.setStyle('Fusion')
    
    # Style sombre pro
    app.setStyleSheet("""
        QMainWindow, QWidget {
            background-color: #0d0d1a;
            color: #eaeaea;
            font-family: 'Segoe UI', Arial;
        }
        QTableWidget {
            background-color: #1a1a2e;
            gridline-color: #2d3a4f;
            border: 1px solid #2d3a4f;
            border-radius: 8px;
        }
        QTableWidget::item {
            padding: 8px;
            border-bottom: 1px solid #2d3a4f;
        }
        QTableWidget::item:selected {
            background-color: #00ff88;
            color: #000;
        }
        QHeaderView::section {
            background-color: #252540;
            color: #00ff88;
            padding: 10px;
            border: none;
            font-weight: bold;
        }
        QPushButton {
            background-color: #252540;
            color: white;
            border: 1px solid #333;
            padding: 10px 20px;
            border-radius: 6px;
            font-weight: bold;
        }
        QPushButton:hover {
            background-color: #333355;
        }
        QPushButton:pressed {
            background-color: #0a2647;
        }
        QPushButton#startBtn {
            background-color: #00ff88;
            color: #000;
        }
        QPushButton#startBtn:hover {
            background-color: #00cc6a;
        }
        QPushButton#stopBtn {
            background-color: #ff4444;
        }
        QPushButton#exportBtn {
            background-color: #9933ff;
        }
        QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
            background-color: #1a1a2e;
            border: 1px solid #333;
            border-radius: 4px;
            padding: 8px;
            color: white;
        }
        QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {
            border: 1px solid #00ff88;
        }
        QGroupBox {
            border: 1px solid #333;
            border-radius: 8px;
            margin-top: 15px;
            padding-top: 10px;
            font-weight: bold;
            color: #00ff88;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 5px;
        }
        QTabWidget::pane {
            border: 1px solid #333;
            border-radius: 8px;
            background-color: #0d0d1a;
        }
        QTabBar::tab {
            background-color: #1a1a2e;
            color: #888;
            padding: 10px 20px;
            margin-right: 2px;
            border-top-left-radius: 6px;
            border-top-right-radius: 6px;
        }
        QTabBar::tab:selected {
            background-color: #00ff88;
            color: #000;
        }
        QProgressBar {
            border: none;
            border-radius: 4px;
            background-color: #1a1a2e;
            text-align: center;
        }
        QProgressBar::chunk {
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                stop:0 #00ff88, stop:0.5 #00ccff, stop:1 #9933ff);
            border-radius: 4px;
        }
        QScrollBar:vertical {
            background-color: #1a1a2e;
            width: 10px;
            border-radius: 5px;
        }
        QScrollBar::handle:vertical {
            background-color: #333;
            border-radius: 5px;
        }
        QCheckBox {
            spacing: 8px;
        }
        QCheckBox::indicator {
            width: 18px;
            height: 18px;
            border-radius: 4px;
            border: 1px solid #333;
            background-color: #1a1a2e;
        }
        QCheckBox::indicator:checked {
            background-color: #00ff88;
            border-color: #00ff88;
        }
        QTextEdit {
            background-color: #1a1a2e;
            border: 1px solid #333;
            border-radius: 5px;
        }
        QSlider::groove:horizontal {
            height: 8px;
            background: #333;
            border-radius: 4px;
        }
        QSlider::handle:horizontal {
            background: #00ff88;
            width: 18px;
            margin: -5px 0;
            border-radius: 9px;
        }
    """)
    
    window = MainWindow()
    window.show()
    
    print(f"""
    ╔═══════════════════════════════════════════════════════════════════════════╗
    ║     🎯 OPPORTUNITY SNIPER ULTRA v5.0 MEGA                                  ║
    ║         Yahoo Finance + CoinGecko + ML Ensemble (5 PPO + 2 DQN)           ║
    ╠═══════════════════════════════════════════════════════════════════════════╣
    ║  🌍 PAYS (15):                                                            ║
    ║     🇺🇸 USA (500+) | 🇫🇷 France (50+) | 🇬🇧 UK (50+) | 🇩🇪 DE (40+)        ║
    ║     🇯🇵 Japon | 🇨🇳 Chine | 🇨🇦 Canada | 🇦🇺 Australie | 🇰🇷 Corée           ║
    ║     🇮🇳 Inde | 🇧🇷 Brésil | 🇪🇸 Espagne | 🇮🇹 Italie | 🇨🇭 Suisse           ║
    ╠═══════════════════════════════════════════════════════════════════════════╣
    ║  📊 SECTEURS (12):                                                        ║
    ║     🎮 Gaming | 🤖 IA/Tech | 💊 Santé | 🛡️ Défense/Armement                ║
    ║     ⛏️ Matières Premières | 🏦 Finance | ⚡ Énergie | 🚗 Auto               ║
    ║     📦 E-Commerce | 🍔 Food | 🏠 REITs | 🎬 Média                          ║
    ╠═══════════════════════════════════════════════════════════════════════════╣
    ║  📈 MARCHÉS:                                                              ║
    ║     • 📈 100+ ETFs (Sectoriels, Gaming, IA, Santé, Défense...)           ║
    ║     • 📊 25+ Indices mondiaux                                            ║
    ║     • 🪙 250+ Cryptomonnaies (CoinGecko)                                  ║
    ║     • 🥇 25+ Commodités (Or, Argent, Pétrole, Agriculture...)            ║
    ║     • 💱 40+ paires Forex                                                ║
    ╠═══════════════════════════════════════════════════════════════════════════╣
    ║  🧠 MACHINE LEARNING:                                                     ║
    ║     • PPO (Proximal Policy Optimization) x5 agents                       ║
    ║     • DQN (Deep Q-Network) x2 agents                                     ║
    ║     • Ensemble voting avec méta-learning                                 ║
    ╠═══════════════════════════════════════════════════════════════════════════╣
    ║  📊 TOTAL: 1200+ ACTIFS UNIQUES                                          ║
    ║  Mode: {MODE.ljust(50)}              ║
    ║  Par Naknak pour Nadir                                                   ║
    ╚═══════════════════════════════════════════════════════════════════════════╝
    """)
    
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
