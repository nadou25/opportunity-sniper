"""
📱 TELEGRAM BOT v2.0 - Envoi des Opportunités
Intégration Telegram pour notifications automatiques

FONCTIONNALITÉS:
✅ Envoi des opportunités en temps réel
✅ Rapports périodiques automatiques
✅ Format messages riche avec emojis
✅ Configuration facile via API Token et Chat ID
✅ Mode async pour performance
✅ Gestion des erreurs robuste
✅ Rate limiting pour éviter le spam
✅ Messages groupés pour efficacité
"""

import requests
import json
import time
from datetime import datetime
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from enum import Enum
import threading
from queue import Queue
import os


class MessagePriority(Enum):
    """Priorité des messages"""
    LOW = 1
    NORMAL = 2
    HIGH = 3
    URGENT = 4


@dataclass
class TelegramConfig:
    """Configuration Telegram"""
    bot_token: str = ""
    chat_id: str = ""
    enabled: bool = False
    send_strong_buy: bool = True
    send_buy: bool = True
    send_sell: bool = False
    send_strong_sell: bool = False
    min_confidence: float = 0.6
    send_reports: bool = True
    report_interval_hours: int = 4
    max_messages_per_minute: int = 20
    group_messages: bool = True
    language: str = "fr"  # fr, en, ar


class TelegramBot:
    """
    📱 Bot Telegram pour Opportunity Sniper
    
    Envoie les opportunités de trading et rapports sur Telegram.
    
    Usage:
        bot = TelegramBot()
        bot.configure("BOT_TOKEN", "CHAT_ID")
        bot.send_opportunity(signal_data)
        bot.send_report(signals_list)
    """
    
    def __init__(self, config_path: str = "telegram_config.json"):
        self.config = TelegramConfig()
        self.config_path = config_path
        
        self.base_url = "https://api.telegram.org/bot"
        self.message_queue = Queue()
        self.last_message_time = 0
        self.messages_this_minute = 0
        self.minute_start = time.time()
        
        self.is_running = False
        self._worker_thread = None
        
        # Charger la config
        self.load_config()
    
    def configure(self, bot_token: str, chat_id: str):
        """Configure le bot avec les credentials"""
        self.config.bot_token = bot_token
        self.config.chat_id = chat_id
        self.config.enabled = bool(bot_token and chat_id)
        self.save_config()
    
    def save_config(self):
        """Sauvegarde la configuration"""
        config_dict = {
            'bot_token': self.config.bot_token,
            'chat_id': self.config.chat_id,
            'enabled': self.config.enabled,
            'send_strong_buy': self.config.send_strong_buy,
            'send_buy': self.config.send_buy,
            'send_sell': self.config.send_sell,
            'send_strong_sell': self.config.send_strong_sell,
            'min_confidence': self.config.min_confidence,
            'send_reports': self.config.send_reports,
            'report_interval_hours': self.config.report_interval_hours,
            'max_messages_per_minute': self.config.max_messages_per_minute,
            'group_messages': self.config.group_messages,
            'language': self.config.language
        }
        try:
            with open(self.config_path, 'w', encoding='utf-8') as f:
                json.dump(config_dict, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"❌ Erreur sauvegarde config Telegram: {e}")
    
    def load_config(self):
        """Charge la configuration"""
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    config_dict = json.load(f)
                
                self.config.bot_token = config_dict.get('bot_token', '')
                self.config.chat_id = config_dict.get('chat_id', '')
                self.config.enabled = config_dict.get('enabled', False)
                self.config.send_strong_buy = config_dict.get('send_strong_buy', True)
                self.config.send_buy = config_dict.get('send_buy', True)
                self.config.send_sell = config_dict.get('send_sell', False)
                self.config.send_strong_sell = config_dict.get('send_strong_sell', False)
                self.config.min_confidence = config_dict.get('min_confidence', 0.6)
                self.config.send_reports = config_dict.get('send_reports', True)
                self.config.report_interval_hours = config_dict.get('report_interval_hours', 4)
                self.config.max_messages_per_minute = config_dict.get('max_messages_per_minute', 20)
                self.config.group_messages = config_dict.get('group_messages', True)
                self.config.language = config_dict.get('language', 'fr')
                
            except Exception as e:
                print(f"❌ Erreur chargement config Telegram: {e}")
    
    def is_configured(self) -> bool:
        """Vérifie si le bot est configuré"""
        return bool(self.config.bot_token and self.config.chat_id)
    
    def test_connection(self) -> Dict[str, Any]:
        """Teste la connexion à Telegram"""
        if not self.is_configured():
            return {'success': False, 'error': 'Bot non configuré'}
        
        try:
            url = f"{self.base_url}{self.config.bot_token}/getMe"
            response = requests.get(url, timeout=10)
            data = response.json()
            
            if data.get('ok'):
                bot_info = data.get('result', {})
                return {
                    'success': True,
                    'bot_name': bot_info.get('first_name', 'Unknown'),
                    'bot_username': bot_info.get('username', 'Unknown')
                }
            else:
                return {'success': False, 'error': data.get('description', 'Erreur inconnue')}
                
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def get_chat_id_auto(self, bot_token: str = None) -> Dict[str, Any]:
        """
        🔍 Récupère automatiquement le Chat ID
        
        L'utilisateur doit d'abord envoyer un message au bot (ex: /start)
        Cette méthode récupère les updates et extrait le chat_id.
        
        Args:
            bot_token: Token du bot (optionnel si déjà configuré)
            
        Returns:
            Dict avec success, chat_id, username, first_name ou error
        """
        token = bot_token or self.config.bot_token
        
        if not token:
            return {
                'success': False, 
                'error': 'Token du bot non fourni. Créez un bot avec @BotFather sur Telegram.'
            }
        
        try:
            # Récupérer les updates (messages récents envoyés au bot)
            url = f"{self.base_url}{token}/getUpdates"
            response = requests.get(url, timeout=15)
            data = response.json()
            
            if not data.get('ok'):
                return {
                    'success': False, 
                    'error': f"Erreur API: {data.get('description', 'Token invalide')}"
                }
            
            updates = data.get('result', [])
            
            if not updates:
                return {
                    'success': False,
                    'error': "Aucun message trouvé. Envoyez /start à votre bot sur Telegram, puis réessayez.",
                    'instruction': "1. Ouvrez Telegram\n2. Cherchez votre bot\n3. Cliquez sur START ou envoyez /start\n4. Réessayez cette action"
                }
            
            # Prendre le dernier message pour avoir le chat_id le plus récent
            chats_found = []
            for update in updates:
                message = update.get('message', {})
                chat = message.get('chat', {})
                
                if chat.get('id'):
                    chat_info = {
                        'chat_id': str(chat.get('id')),
                        'type': chat.get('type', 'private'),
                        'username': chat.get('username', ''),
                        'first_name': chat.get('first_name', ''),
                        'last_name': chat.get('last_name', ''),
                        'title': chat.get('title', '')  # Pour les groupes
                    }
                    
                    # Éviter les doublons
                    if not any(c['chat_id'] == chat_info['chat_id'] for c in chats_found):
                        chats_found.append(chat_info)
            
            if not chats_found:
                return {
                    'success': False,
                    'error': "Impossible d'extraire le Chat ID. Envoyez un message à votre bot."
                }
            
            # Retourner le premier chat (le plus récent)
            latest_chat = chats_found[-1]  # Dernier = plus récent
            
            return {
                'success': True,
                'chat_id': latest_chat['chat_id'],
                'type': latest_chat['type'],
                'username': latest_chat['username'],
                'first_name': latest_chat['first_name'],
                'last_name': latest_chat['last_name'],
                'title': latest_chat['title'],
                'all_chats': chats_found  # Tous les chats trouvés
            }
            
        except requests.exceptions.Timeout:
            return {'success': False, 'error': 'Timeout - Vérifiez votre connexion internet'}
        except requests.exceptions.RequestException as e:
            return {'success': False, 'error': f'Erreur réseau: {str(e)}'}
        except Exception as e:
            return {'success': False, 'error': f'Erreur: {str(e)}'}
    
    def auto_configure(self, bot_token: str) -> Dict[str, Any]:
        """
        🚀 Configuration automatique complète
        
        Configure le bot avec le token et récupère automatiquement le chat_id.
        
        Args:
            bot_token: Token du bot Telegram
            
        Returns:
            Dict avec success et informations ou error
        """
        # Étape 1: Vérifier le token
        try:
            url = f"{self.base_url}{bot_token}/getMe"
            response = requests.get(url, timeout=10)
            data = response.json()
            
            if not data.get('ok'):
                return {
                    'success': False,
                    'step': 'token_validation',
                    'error': f"Token invalide: {data.get('description', 'Erreur')}"
                }
            
            bot_info = data.get('result', {})
            bot_name = bot_info.get('first_name', 'Bot')
            bot_username = bot_info.get('username', '')
            
        except Exception as e:
            return {
                'success': False,
                'step': 'token_validation',
                'error': f"Erreur de connexion: {str(e)}"
            }
        
        # Étape 2: Récupérer le chat_id
        chat_result = self.get_chat_id_auto(bot_token)
        
        if not chat_result.get('success'):
            return {
                'success': False,
                'step': 'chat_id_retrieval',
                'bot_valid': True,
                'bot_name': bot_name,
                'bot_username': bot_username,
                'error': chat_result.get('error'),
                'instruction': chat_result.get('instruction', '')
            }
        
        # Étape 3: Configurer et sauvegarder
        chat_id = chat_result.get('chat_id')
        self.configure(bot_token, chat_id)
        
        # Étape 4: Envoyer un message de test
        test_msg = f"✅ <b>Opportunity Sniper</b> connecté!\n\n"
        test_msg += f"📱 Bot: @{bot_username}\n"
        test_msg += f"👤 Chat: {chat_result.get('first_name', '')} {chat_result.get('last_name', '')}\n"
        test_msg += f"🔑 Chat ID: <code>{chat_id}</code>\n\n"
        test_msg += "🚀 Vous recevrez les alertes de trading ici!"
        
        self._send_message(test_msg)
        
        return {
            'success': True,
            'bot_name': bot_name,
            'bot_username': bot_username,
            'chat_id': chat_id,
            'chat_type': chat_result.get('type'),
            'user_name': f"{chat_result.get('first_name', '')} {chat_result.get('last_name', '')}".strip(),
            'username': chat_result.get('username', ''),
            'message': f"Configuration réussie! Bot @{bot_username} connecté."
        }
    
    def _check_rate_limit(self) -> bool:
        """Vérifie le rate limiting"""
        current_time = time.time()
        
        # Reset le compteur chaque minute
        if current_time - self.minute_start >= 60:
            self.minute_start = current_time
            self.messages_this_minute = 0
        
        if self.messages_this_minute >= self.config.max_messages_per_minute:
            return False
        
        return True
    
    def _send_message(self, text: str, parse_mode: str = "HTML", 
                      disable_notification: bool = False) -> bool:
        """Envoie un message via Telegram API"""
        if not self.is_configured():
            return False
        
        if not self._check_rate_limit():
            time.sleep(1)  # Attendre si rate limit atteint
        
        try:
            url = f"{self.base_url}{self.config.bot_token}/sendMessage"
            
            payload = {
                'chat_id': self.config.chat_id,
                'text': text,
                'parse_mode': parse_mode,
                'disable_notification': disable_notification
            }
            
            response = requests.post(url, json=payload, timeout=10)
            data = response.json()
            
            if data.get('ok'):
                self.messages_this_minute += 1
                self.last_message_time = time.time()
                return True
            else:
                print(f"❌ Erreur Telegram: {data.get('description')}")
                return False
                
        except Exception as e:
            print(f"❌ Erreur envoi Telegram: {e}")
            return False
    
    def send_opportunity(self, signal: Dict) -> bool:
        """
        Envoie une opportunité sur Telegram
        
        Args:
            signal: Dict avec les infos du signal
                - name: nom de l'actif
                - type: type de marché
                - signal: type de signal (ACHAT FORT, etc.)
                - confidence: confiance (0-1)
                - price: prix d'entrée
                - target: objectif
                - stop_loss: stop loss
                - risk_reward: ratio R/R
        """
        if not self.config.enabled:
            return False
        
        signal_type = signal.get('signal', '')
        confidence = signal.get('confidence', 0)
        
        # Vérifier les filtres
        if confidence < self.config.min_confidence:
            return False
        
        if 'ACHAT FORT' in signal_type and not self.config.send_strong_buy:
            return False
        if 'ACHAT' in signal_type and 'FORT' not in signal_type and not self.config.send_buy:
            return False
        if 'VENTE FORTE' in signal_type and not self.config.send_strong_sell:
            return False
        if 'VENTE' in signal_type and 'FORTE' not in signal_type and not self.config.send_sell:
            return False
        
        # Construire le message
        message = self._format_opportunity_message(signal)
        return self._send_message(message)
    
    def _format_opportunity_message(self, signal: Dict) -> str:
        """Formate le message d'opportunité avec détails ML"""
        name = signal.get('name', 'Inconnu')
        asset_type = signal.get('type', '')
        signal_type = signal.get('signal', '')
        confidence = signal.get('confidence', 0) * 100
        price = signal.get('price', 0)
        target = signal.get('target', 0)
        stop_loss = signal.get('stop_loss', 0)
        risk_reward = signal.get('risk_reward', 0)
        sector = signal.get('sector', '')
        region = signal.get('region', '')
        
        # Récupérer les scores ML des agents
        ml_scores = signal.get('ml_scores', {})
        ppo_scores = ml_scores.get('ppo', [])
        dqn_scores = ml_scores.get('dqn', [])
        
        # Emojis selon le signal
        if 'ACHAT FORT' in signal_type:
            emoji = "🚀🚀🚀"
            color = "🟢"
            action_fr = "ACHAT FORT"
        elif 'ACHAT' in signal_type:
            emoji = "📈📈"
            color = "🟢"
            action_fr = "ACHAT"
        elif 'VENTE FORTE' in signal_type:
            emoji = "🔻🔻🔻"
            color = "🔴"
            action_fr = "VENTE FORTE"
        elif 'VENTE' in signal_type:
            emoji = "📉📉"
            color = "🔴"
            action_fr = "VENTE"
        else:
            emoji = "⏸️"
            color = "🟡"
            action_fr = "ATTENTE"
        
        # Calcul gains/pertes potentiels
        gain_pct = ((target / price) - 1) * 100 if price > 0 else 0
        loss_pct = ((stop_loss / price) - 1) * 100 if price > 0 else 0
        
        message = f"""
{emoji} <b>OPPORTUNITÉ DÉTECTÉE</b> {emoji}

{color} <b>{name}</b>
━━━━━━━━━━━━━━━━━━━━━

📊 <b>Signal:</b> {action_fr}
📈 <b>Confiance Ensemble:</b> {confidence:.0f}%

💰 <b>Prix d'entrée:</b> ${price:.4f}
🎯 <b>Objectif (TP):</b> ${target:.4f} ({gain_pct:+.1f}%)
🛡️ <b>Stop-Loss:</b> ${stop_loss:.4f} ({loss_pct:.1f}%)
⚖️ <b>Risk/Reward:</b> {risk_reward:.2f}

📁 <b>Type:</b> {asset_type}
🏷️ <b>Secteur:</b> {sector}
🌍 <b>Région:</b> {region}
"""
        
        # Ajouter les scores ML si disponibles
        if ppo_scores or dqn_scores:
            message += """
━━━━━━━━━━━━━━━━━━━━━
🤖 <b>SCORES DES MODÈLES ML:</b>
"""
            if ppo_scores:
                ppo_str = " | ".join([f"PPO{i+1}:{s:.0f}%" for i, s in enumerate(ppo_scores[:5])])
                message += f"\n🧠 <b>PPO:</b> {ppo_str}"
            
            if dqn_scores:
                dqn_str = " | ".join([f"DQN{i+1}:{s:.0f}%" for i, s in enumerate(dqn_scores[:2])])
                message += f"\n🎯 <b>DQN:</b> {dqn_str}"
        
        message += f"""

━━━━━━━━━━━━━━━━━━━━━
⏰ {datetime.now().strftime('%d/%m/%Y %H:%M')}
🤖 <i>Opportunity Sniper ULTRA v5.0</i>

#trading #signal #{action_fr.lower().replace(' ', '')}
"""
        return message.strip()
    
    def send_opportunities_batch(self, signals: List[Dict]) -> int:
        """
        Envoie un lot d'opportunités groupées
        
        Returns:
            Nombre d'opportunités envoyées
        """
        if not self.config.enabled or not signals:
            return 0
        
        # Filtrer les signaux selon les préférences
        filtered = []
        for sig in signals:
            signal_type = sig.get('signal', '')
            confidence = sig.get('confidence', 0)
            
            if confidence < self.config.min_confidence:
                continue
            
            if 'ACHAT FORT' in signal_type and self.config.send_strong_buy:
                filtered.append(sig)
            elif 'ACHAT' in signal_type and 'FORT' not in signal_type and self.config.send_buy:
                filtered.append(sig)
            elif 'VENTE FORTE' in signal_type and self.config.send_strong_sell:
                filtered.append(sig)
            elif 'VENTE' in signal_type and 'FORTE' not in signal_type and self.config.send_sell:
                filtered.append(sig)
        
        if not filtered:
            return 0
        
        if self.config.group_messages and len(filtered) > 1:
            # Envoyer un message groupé
            message = self._format_batch_message(filtered)
            self._send_message(message)
            return len(filtered)
        else:
            # Envoyer individuellement
            sent = 0
            for sig in filtered[:10]:  # Limite 10 messages
                if self.send_opportunity(sig):
                    sent += 1
                time.sleep(0.5)  # Petit délai
            return sent
    
    def _format_batch_message(self, signals: List[Dict]) -> str:
        """Formate un message groupé d'opportunités avec scores ML"""
        
        # Trier par confiance
        signals = sorted(signals, key=lambda x: x.get('confidence', 0), reverse=True)
        
        strong_buys = [s for s in signals if 'ACHAT FORT' in s.get('signal', '')]
        buys = [s for s in signals if 'ACHAT' in s.get('signal', '') and 'FORT' not in s.get('signal', '')]
        sells = [s for s in signals if 'VENTE' in s.get('signal', '')]
        
        message = f"""
🎯 <b>📊 RAPPORT DES OPPORTUNITÉS ML</b> 🎯
━━━━━━━━━━━━━━━━━━━━━━━━━━━
📅 {datetime.now().strftime('%d/%m/%Y à %H:%M')}
🤖 Analyse: 5 PPO + 2 DQN (7 modèles)
━━━━━━━━━━━━━━━━━━━━━━━━━━━

📊 <b>RÉSUMÉ DE L'ANALYSE:</b>
   🚀 Achats Forts: {len(strong_buys)}
   📈 Achats: {len(buys)}
   📉 Ventes: {len(sells)}
   📊 Total analysé: {len(signals)}

"""
        
        if strong_buys:
            message += "🚀 <b>TOP ACHATS FORTS (Haute Confiance):</b>\n"
            message += "━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            for sig in strong_buys[:5]:
                conf = sig.get('confidence', 0) * 100
                price = sig.get('price', 0)
                target = sig.get('target', 0)
                sl = sig.get('stop_loss', 0)
                rr = sig.get('risk_reward', 0)
                gain = ((target / price) - 1) * 100 if price > 0 else 0
                loss = ((sl / price) - 1) * 100 if price > 0 else 0
                
                message += f"\n🟢 <b>{sig.get('name', '')}</b> [{sig.get('type', '')}]\n"
                message += f"   📊 Confiance: {conf:.0f}% | R/R: {rr:.1f}\n"
                message += f"   💰 Entrée: ${price:.2f}\n"
                message += f"   🎯 TP: ${target:.2f} ({gain:+.1f}%)\n"
                message += f"   🛡️ SL: ${sl:.2f} ({loss:.1f}%)\n"
                
                # Ajouter les scores ML si disponibles
                ml_scores = sig.get('ml_scores', {})
                if ml_scores:
                    ppo = ml_scores.get('ppo', [])
                    dqn = ml_scores.get('dqn', [])
                    if ppo:
                        message += f"   🧠 PPO: {' | '.join([f'{s:.0f}%' for s in ppo[:5]])}\n"
                    if dqn:
                        message += f"   🎯 DQN: {' | '.join([f'{s:.0f}%' for s in dqn[:2]])}\n"
        
        if buys:
            message += "\n📈 <b>AUTRES ACHATS:</b>\n"
            for sig in buys[:5]:
                conf = sig.get('confidence', 0) * 100
                price = sig.get('price', 0)
                target = sig.get('target', 0)
                gain = ((target / price) - 1) * 100 if price > 0 else 0
                message += f"   • <b>{sig.get('name', '')}</b> - {conf:.0f}% | ${price:.2f} → ${target:.2f} (+{gain:.1f}%)\n"
        
        if sells:
            message += "\n📉 <b>SIGNAUX VENTE/SHORT:</b>\n"
            for sig in sells[:3]:
                conf = sig.get('confidence', 0) * 100
                message += f"   • <b>{sig.get('name', '')}</b> - {conf:.0f}%\n"
        
        message += """
━━━━━━━━━━━━━━━━━━━━━━━━━━━
💡 <b>CONSEILS:</b>
• Ne risquez pas plus de 2% par trade
• Respectez toujours les Stop-Loss
• Diversifiez vos positions

⚠️ <i>Ce n'est pas un conseil financier.
Faites vos propres recherches (DYOR).</i>

🤖 <b>Opportunity Sniper ULTRA v5.0</b>
#trading #ML #opportunités
"""
        return message.strip()
    
    def send_report(self, signals: List, stats: Dict = None) -> bool:
        """
        Envoie un rapport complet
        
        Args:
            signals: Liste des signaux analysés
            stats: Statistiques optionnelles
        """
        if not self.config.enabled or not self.config.send_reports:
            return False
        
        message = self._format_report_message(signals, stats)
        return self._send_message(message)
    
    def _format_report_message(self, signals: List, stats: Dict = None) -> str:
        """Formate le message de rapport"""
        
        total = len(signals)
        
        # Compter les signaux
        strong_buys = len([s for s in signals 
                          if hasattr(s, 'signal_type') and 'ACHAT FORT' in str(s.signal_type.value)])
        buys = len([s for s in signals 
                   if hasattr(s, 'signal_type') and 'ACHAT' in str(s.signal_type.value) and 'FORT' not in str(s.signal_type.value)])
        sells = len([s for s in signals 
                    if hasattr(s, 'signal_type') and 'VENTE' in str(s.signal_type.value)])
        holds = total - strong_buys - buys - sells
        
        # Confiance moyenne
        avg_conf = sum(s.confidence for s in signals if hasattr(s, 'confidence')) / total if total > 0 else 0
        
        message = f"""
📊 <b>RAPPORT D'ANALYSE ML</b> 📊
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📅 Date: {datetime.now().strftime('%d/%m/%Y %H:%M')}
🤖 Modèles: 5 PPO + 2 DQN

📈 <b>STATISTIQUES:</b>
━━━━━━━━━━━━━━━━━━━
   📊 Total actifs: {total}
   🚀 Achats Forts: {strong_buys}
   📈 Achats: {buys}
   ⏸️ Hold: {holds}
   📉 Ventes: {sells}
   📊 Confiance moy: {avg_conf*100:.1f}%

"""
        
        # Top 5 opportunités
        buy_signals = [s for s in signals 
                      if hasattr(s, 'signal_type') and 'ACHAT' in str(s.signal_type.value)]
        buy_signals = sorted(buy_signals, key=lambda x: x.confidence, reverse=True)[:5]
        
        if buy_signals:
            message += "🏆 <b>TOP 5 OPPORTUNITÉS:</b>\n━━━━━━━━━━━━━━━━━━━\n"
            for i, sig in enumerate(buy_signals, 1):
                gain = ((sig.target_price / sig.entry_price) - 1) * 100 if sig.entry_price > 0 else 0
                message += f"""
{i}. <b>{sig.asset_name}</b>
   💰 ${sig.entry_price:.2f} → 🎯 ${sig.target_price:.2f}
   📈 Gain: +{gain:.1f}% | Conf: {sig.confidence*100:.0f}%
"""
        
        if stats:
            message += f"""
🧠 <b>STATS ML:</b>
━━━━━━━━━━━━━━━━━━━
   Signaux générés: {stats.get('total_signals', 0)}
   Episodes entraînés: {stats.get('training_episodes', 0)}
"""
        
        message += """
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
⚠️ <i>Ce rapport est généré par ML
et ne constitue pas un conseil financier.</i>

🤖 <b>Opportunity Sniper ULTRA v5.0</b>
#trading #rapport #ML #opportunités
"""
        return message.strip()
    
    def send_alert(self, title: str, message: str, priority: MessagePriority = MessagePriority.NORMAL) -> bool:
        """Envoie une alerte personnalisée"""
        if not self.config.enabled:
            return False
        
        emoji = {
            MessagePriority.LOW: "ℹ️",
            MessagePriority.NORMAL: "📢",
            MessagePriority.HIGH: "⚠️",
            MessagePriority.URGENT: "🚨"
        }.get(priority, "📢")
        
        formatted = f"""
{emoji} <b>{title}</b> {emoji}
━━━━━━━━━━━━━━━━━━━━━

{message}

⏰ {datetime.now().strftime('%d/%m/%Y %H:%M')}
"""
        return self._send_message(formatted.strip(), disable_notification=(priority == MessagePriority.LOW))
    
    def start_worker(self):
        """Démarre le worker de messages en arrière-plan"""
        if not self._worker_thread or not self._worker_thread.is_alive():
            self.is_running = True
            self._worker_thread = threading.Thread(target=self._message_worker, daemon=True)
            self._worker_thread.start()
    
    def stop_worker(self):
        """Arrête le worker"""
        self.is_running = False
    
    def _message_worker(self):
        """Worker pour envoyer les messages en file d'attente"""
        while self.is_running:
            try:
                if not self.message_queue.empty():
                    message = self.message_queue.get(timeout=1)
                    self._send_message(message)
                    time.sleep(0.5)
                else:
                    time.sleep(0.1)
            except Exception:
                pass
    
    def queue_message(self, message: str):
        """Ajoute un message à la file d'attente"""
        self.message_queue.put(message)


# Singleton
_telegram_bot_instance = None

def get_telegram_bot(config_path: str = "telegram_config.json") -> TelegramBot:
    """Retourne l'instance singleton du bot Telegram"""
    global _telegram_bot_instance
    if _telegram_bot_instance is None:
        _telegram_bot_instance = TelegramBot(config_path)
    return _telegram_bot_instance


# Test
if __name__ == "__main__":
    print("📱 Test Telegram Bot")
    print("=" * 50)
    
    bot = get_telegram_bot()
    
    # Test de configuration
    print(f"\n📋 Configuration:")
    print(f"   Configuré: {bot.is_configured()}")
    print(f"   Activé: {bot.config.enabled}")
    
    if not bot.is_configured():
        print("\n⚠️ Bot non configuré!")
        print("Pour configurer:")
        print("   1. Créez un bot via @BotFather sur Telegram")
        print("   2. Obtenez le TOKEN")
        print("   3. Obtenez votre CHAT_ID via @userinfobot")
        print("   4. Utilisez: bot.configure('TOKEN', 'CHAT_ID')")
    else:
        # Test de connexion
        result = bot.test_connection()
        print(f"\n🔌 Test connexion: {result}")
        
        if result['success']:
            # Test envoi
            test_signal = {
                'name': 'AAPL',
                'type': 'STOCK',
                'signal': '🚀 ACHAT FORT',
                'confidence': 0.85,
                'price': 175.50,
                'target': 195.00,
                'stop_loss': 168.00,
                'risk_reward': 2.6,
                'sector': 'Technology',
                'region': 'USA'
            }
            
            print("\n📤 Test envoi message...")
            success = bot.send_opportunity(test_signal)
            print(f"   Résultat: {'✅ OK' if success else '❌ Échec'}")
    
    print("\n✅ Test terminé")
