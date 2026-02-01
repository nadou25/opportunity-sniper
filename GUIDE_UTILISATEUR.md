# 📖 GUIDE UTILISATEUR COMPLET EN FRANÇAIS

## 🎯 OPPORTUNITY SNIPER ULTRA v5.0 MEGA

---

## 📋 TABLE DES MATIÈRES

1. [Introduction](#introduction)
2. [Installation](#installation)
3. [Premier Lancement](#premier-lancement)
4. [Onglet Opportunités ML](#onglet-opportunités-ml)
5. [Onglet Marchés](#onglet-marchés)
6. [Onglet Entraînement](#onglet-entraînement)
7. [Onglet Rapports](#onglet-rapports)
8. [Onglet Telegram](#onglet-telegram)
9. [Onglet Configuration](#onglet-configuration)
10. [Comprendre les Signaux](#comprendre-les-signaux)
11. [Comprendre les Modèles ML](#comprendre-les-modèles-ml)
12. [FAQ et Problèmes Courants](#faq-et-problèmes-courants)

---

## 🎯 Introduction

**Opportunity Sniper** est une application de détection d'opportunités de trading utilisant l'intelligence artificielle (Machine Learning).

### Ce que fait l'application :
- ✅ Analyse **1200+ actifs** en temps réel
- ✅ Utilise **7 agents ML** (5 PPO + 2 DQN) pour générer des signaux
- ✅ Calcule des **prix d'entrée, objectifs (TP) et stop-loss (SL)**
- ✅ Envoie les opportunités sur **Telegram**
- ✅ Génère des **rapports détaillés**

### Ce que l'application ne fait PAS :
- ❌ Ne passe pas d'ordres automatiquement
- ❌ Ne garantit pas de profits
- ❌ Ne remplace pas votre propre analyse

---

## 📦 Installation

### Prérequis
- Python 3.8 ou supérieur
- Connexion Internet

### Étapes

1. **Ouvrir un terminal** (PowerShell ou CMD)

2. **Aller dans le dossier du projet**
   ```
   cd C:\Users\votre_nom\Downloads\opportunity_sniper
   ```

3. **Installer les dépendances**
   ```
   pip install -r requirements.txt
   ```

4. **Lancer l'application**
   ```
   python main.py
   ```

   Ou double-cliquez sur `run.bat`

---

## 🚀 Premier Lancement

Au premier lancement, l'application :
1. Charge les modèles ML (5 PPO + 2 DQN)
2. Récupère les données de 1200+ actifs
3. Affiche l'interface principale

⚠️ **Le premier chargement peut prendre 2-3 minutes** car il récupère toutes les données.

---

## 📊 Onglet "Opportunités ML"

C'est l'onglet principal où vous voyez les signaux.

### Zone du haut : Modèles ML

| Colonne | Signification |
|---------|---------------|
| **Agent** | Nom du modèle (PPO-1, DQN-2, etc.) |
| **Poids** | Importance dans le vote final |
| **γ (Gamma)** | Facteur d'actualisation (vision long terme) |
| **ε (Epsilon)** | Paramètre de clipping/exploration |
| **LR** | Taux d'apprentissage |
| **Score** | Performance estimée du modèle |

### Zone de filtres

| Filtre | Description |
|--------|-------------|
| **Signal** | Tous, BUY, SELL, HOLD |
| **Marché** | STOCK, ETF, CRYPTO, FOREX, etc. |
| **Secteur** | Gaming, IA/Tech, Santé, Défense... |
| **Région** | USA, France, UK, Japon... |
| **Confiance** | Slider pour filtrer par % minimum |

### Tableau des opportunités

| Colonne | Signification |
|---------|---------------|
| **Nom** | Symbole de l'actif |
| **Type** | STOCK, ETF, CRYPTO... |
| **Secteur** | Catégorie de l'actif |
| **Région** | Pays/Zone géographique |
| **Signal** | STRONG BUY, BUY, HOLD, SELL, STRONG SELL |
| **Confiance** | % d'accord entre les 7 agents |
| **Prix** | Prix d'entrée actuel |
| **Target** | Prix objectif (Take Profit) |
| **Stop** | Prix de sortie en perte (Stop Loss) |
| **R/R** | Ratio Risque/Récompense |
| **PPO1-5** | Score de chaque agent PPO |
| **DQN1-2** | Score de chaque agent DQN |

### Panneau de détails (à droite)

Cliquez sur une opportunité pour voir :
- Signal et confiance détaillée
- Prix d'entrée, target, stop loss
- Scores de chaque agent ML
- Recommandation finale

---

## 🌍 Onglet "Marchés"

Affiche **tous les actifs** récupérés avec leurs données brutes.

| Colonne | Signification |
|---------|---------------|
| **Ticker** | Code de l'actif (AAPL, BTC, EUR/USD...) |
| **Nom** | Nom complet |
| **Prix** | Prix actuel |
| **24h** | Variation sur 24 heures (%) |
| **7j** | Variation sur 7 jours (%) |
| **Volume** | Volume d'échanges sur 24h |
| **Market Cap** | Capitalisation boursière |
| **Type** | STOCK, CRYPTO, FOREX... |
| **Région** | Zone géographique |
| **Momentum** | Tendance calculée |

---

## 🧠 Onglet "Entraînement"

Permet de **simuler l'entraînement** des modèles ML.

### Paramètres
- **Épisodes** : Nombre de simulations (100-10000)
- **Batch Size** : Taille des lots d'entraînement

### Boutons
- **Entraîner** : Lance l'entraînement simulé
- **Sauvegarder** : Enregistre les modèles dans /models
- **Charger** : Recharge les modèles depuis /models

### Graphique
Montre l'évolution des scores pendant l'entraînement.

---

## 📄 Onglet "Rapports"

Génère des rapports détaillés en français.

### Types de rapports
- **Rapport ML** : Détails de tous les modèles
- **Rapport Opportunités** : Liste des meilleures opportunités
- **Rapport Complet** : Tout combiné

### Boutons
- **Générer** : Crée le rapport
- **Exporter PDF** : Sauvegarde en PDF (dans /reports)
- **Exporter CSV** : Sauvegarde les données en CSV

---

## 📱 Onglet "Telegram"

Envoie les opportunités sur votre téléphone via Telegram.

### Configuration initiale

#### Étape 1 : Créer un Bot Telegram
1. Ouvrez Telegram sur votre téléphone
2. Cherchez **@BotFather**
3. Envoyez la commande : `/newbot`
4. Suivez les instructions (nom du bot, username)
5. **Copiez le TOKEN** qui ressemble à : `1234567890:ABCdefGHIjklMNOpqrsTUVwxyz`

#### Étape 2 : Obtenir votre Chat ID
1. Cherchez **@userinfobot** sur Telegram
2. Envoyez `/start`
3. **Copiez votre ID** (un nombre comme `123456789`)

#### Étape 3 : Pour un groupe (optionnel)
1. Créez un groupe Telegram
2. Ajoutez votre bot au groupe
3. Ajoutez **@getidsbot** au groupe
4. Il affichera le **Chat ID du groupe** (commence par `-`)

#### Étape 4 : Configuration dans l'application
1. Collez le **Token** dans le champ "Bot Token"
2. Collez le **Chat ID** dans le champ "Chat ID"
3. Cliquez sur **"Sauvegarder"**
4. Cliquez sur **"Tester Connexion"**

### Options d'envoi

| Option | Description |
|--------|-------------|
| **Envoyer Tout** | Envoie TOUTES les opportunités |
| **Envoyer TOP 10** | Envoie les 10 meilleures opportunités |
| **Envoyer Rapport** | Envoie un résumé textuel |

### Format des messages Telegram

```
🎯 SIGNAL: STRONG BUY
📊 NVDA (STOCK) - AI/Technology

💰 Prix: $845.23
🎯 Target: $920.50 (+8.9%)
🛑 Stop: $810.00 (-4.2%)
📈 R/R: 2.1

🧠 Scores ML:
├ PPO: 85% | 82% | 88% | 84% | 86%
└ DQN: 79% | 81%

✅ Confiance: 84%
```

---

## ⚙️ Onglet "Configuration"

Paramètres avancés de l'application.

### Paramètres de risque
- **Taille de position** : % du capital par trade
- **Stop Loss max** : Distance max du SL en %
- **Take Profit min** : Distance min du TP en %

### Paramètres ML
- **Seuil de confiance** : Minimum pour afficher un signal
- **Poids des agents** : Modifier l'importance de chaque modèle

---

## 🚦 Comprendre les Signaux

### Types de signaux

| Signal | Icône | Signification | Que faire ? |
|--------|-------|---------------|-------------|
| **STRONG BUY** | 🚀 | Opportunité exceptionnelle | Acheter avec confiance |
| **BUY** | 📈 | Bonne opportunité | Acheter prudemment |
| **HOLD** | ⏸️ | Pas de signal clair | Attendre |
| **SELL** | 📉 | Signal baissier | Vendre ou shorter |
| **STRONG SELL** | 🔻 | Signal très baissier | Vendre rapidement |

### Niveaux de confiance

| Confiance | Couleur | Interprétation |
|-----------|---------|----------------|
| **> 80%** | 🟢 Vert vif | Signal très fiable |
| **70-80%** | 🟢 Vert | Signal fiable |
| **50-70%** | 🟡 Orange | Signal modéré |
| **< 50%** | 🔴 Rouge | Signal faible, prudence |

### Ratio Risque/Récompense (R/R)

| R/R | Interprétation |
|-----|----------------|
| **> 3.0** | Excellent, très favorable |
| **2.0 - 3.0** | Bon ratio |
| **1.5 - 2.0** | Acceptable |
| **< 1.5** | Faible, risqué |

---

## 🧠 Comprendre les Modèles ML

### PPO (Proximal Policy Optimization)

**Qu'est-ce que c'est ?**
- Algorithme d'apprentissage par renforcement
- Apprend directement quelle action prendre
- Stable et efficace

**Les 5 agents PPO** ont des biais différents :
- PPO-1 : Conservateur (préfère la sécurité)
- PPO-2 : Équilibré
- PPO-3 : Momentum (suit les tendances)
- PPO-4 : Contrarian (contre les tendances)
- PPO-5 : Volatilité (aime les mouvements)

### DQN (Deep Q-Network)

**Qu'est-ce que c'est ?**
- Apprend la "valeur" de chaque action
- Utilise l'Experience Replay
- Complémentaire aux agents PPO

**Les 2 agents DQN** :
- DQN-1 : Focus court terme
- DQN-2 : Focus moyen terme

### Vote d'Ensemble

Les 7 agents votent ensemble :
1. Chaque agent donne sa prédiction
2. Les votes sont pondérés par le poids de l'agent
3. Le signal final = majorité pondérée
4. La confiance = % d'accord entre agents

---

## ❓ FAQ et Problèmes Courants

### L'application affiche "Ne répond pas"

**Cause** : L'analyse de 1200+ actifs prend du temps.

**Solution** :
- Attendez 1-2 minutes
- L'analyse se fait en arrière-plan
- La barre de progression montre l'avancement

### Le slider de confiance freeze

**Solution** : Le slider ne met à jour qu'au relâchement. Glissez et relâchez.

### Telegram ne fonctionne pas

**Vérifications** :
1. Le Token est-il correct ? (commence par des chiffres)
2. Le Chat ID est-il correct ?
3. Le bot a-t-il été ajouté au groupe ?
4. Testez avec "Tester Connexion"

### Certains actifs affichent "possibly delisted"

**Cause** : L'actif n'existe plus ou a changé de symbole.

**Solution** : C'est normal, l'application ignore ces actifs automatiquement.

### Les données ne sont pas à jour

**Solution** :
- Les données sont mises en cache 5 minutes
- Cliquez sur "ANALYSER" pour rafraîchir
- La source est Yahoo Finance + CoinGecko

### Comment sauvegarder mes modèles ?

1. Onglet "Entraînement"
2. Cliquez sur "Sauvegarder Modèles"
3. Les fichiers sont dans `/models`

---

## ⚠️ AVERTISSEMENT IMPORTANT

Ce logiciel est fourni **À TITRE ÉDUCATIF ET INFORMATIF UNIQUEMENT**.

- ❌ **Ce n'est PAS un conseil financier**
- ❌ **Ce n'est PAS une recommandation d'investissement**
- ❌ **Aucune garantie de profit**

**Le trading comporte des risques significatifs de perte en capital.**

✅ Faites TOUJOURS vos propres recherches (DYOR)
✅ N'investissez que ce que vous pouvez perdre
✅ Consultez un conseiller financier si nécessaire

---

## 📧 Support

**Créé par Naknak pour Nadir**

Version : 5.0 MEGA

---

*Dernière mise à jour : Janvier 2026*
