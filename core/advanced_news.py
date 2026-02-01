"""
📰 ADVANCED NEWS ANALYZER - Analyse de Sentiment Multi-Sources
Scraping mondial et analyse NLP avancée
"""

import requests
import re
from typing import Dict, List, Tuple
from datetime import datetime, timedelta
from bs4 import BeautifulSoup
import time
import feedparser
from concurrent.futures import ThreadPoolExecutor, as_completed
import json


class AdvancedNewsAnalyzer:
    """
    Analyseur de news avancé avec support multi-langues
    et scoring de sentiment sophistiqué
    """
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9',
            'Accept-Language': 'en-US,en;q=0.9,fr;q=0.8',
        })
        
        self.cache = {}
        self.cache_ttl = 180  # 3 minutes
        
        # Dictionnaires de sentiment multi-langues
        self.sentiment_dicts = self._load_sentiment_dictionaries()
        
        # Sources RSS par région
        self.rss_sources = {
            'USA': {
                'finance': [
                    "https://feeds.finance.yahoo.com/rss/2.0/headline?region=US&lang=en-US",
                    "https://www.cnbc.com/id/10000664/device/rss/rss.html",
                    "https://feeds.marketwatch.com/marketwatch/topstories/",
                    "https://seekingalpha.com/market_currents.xml",
                    "https://www.investing.com/rss/news.rss",
                ],
                'crypto': [
                    "https://cointelegraph.com/rss",
                    "https://bitcoinist.com/feed/",
                    "https://www.coindesk.com/arc/outboundfeeds/rss/",
                ]
            },
            'FRANCE': {
                'finance': [
                    "https://www.boursorama.com/bourse/actualites/rss",
                    "https://investir.lesechos.fr/flux-rss/flux-rss-investir.php",
                    "https://www.capital.fr/rss",
                ],
            },
            'UK': {
                'finance': [
                    "https://feeds.finance.yahoo.com/rss/2.0/headline?region=UK&lang=en-GB",
                    "https://www.ft.com/rss/home",
                    "https://www.cityam.com/feed/",
                ],
            },
            'NETHERLANDS': {
                'finance': [
                    "https://fd.nl/rss",
                    "https://www.iex.nl/RSS/Nieuws.aspx",
                ],
            },
            'GLOBAL': {
                'crypto': [
                    "https://cryptopanic.com/news/rss/",
                    "https://decrypt.co/feed",
                    "https://www.theblock.co/rss.xml",
                ],
                'commodities': [
                    "https://oilprice.com/rss/main",
                    "https://www.kitco.com/rss/gold_news.rss",
                ],
            }
        }
    
    def _load_sentiment_dictionaries(self) -> Dict:
        """Charge les dictionnaires de sentiment multi-langues"""
        return {
            'en': {
                'very_positive': ['surge', 'soar', 'skyrocket', 'explode', 'breakthrough', 
                                  'bullish', 'rally', 'boom', 'moonshot', 'outperform',
                                  'record high', 'all-time high', 'massive gain', 'huge profit',
                                  'exceptional', 'remarkable', 'incredible', 'tremendous'],
                'positive': ['rise', 'gain', 'growth', 'profit', 'positive', 'up',
                            'increase', 'improve', 'advance', 'climb', 'recover',
                            'upgrade', 'beat', 'exceed', 'strong', 'optimistic',
                            'opportunity', 'momentum', 'breakout', 'accumulate',
                            'support', 'buy', 'bullish', 'confidence', 'success'],
                'very_negative': ['crash', 'plunge', 'collapse', 'tank', 'dump', 'bearish',
                                  'crisis', 'disaster', 'catastrophe', 'bankrupt', 'fraud',
                                  'scandal', 'investigation', 'lawsuit', 'default', 'panic'],
                'negative': ['fall', 'drop', 'decline', 'loss', 'negative', 'down',
                            'decrease', 'weak', 'miss', 'below', 'disappoint',
                            'concern', 'risk', 'uncertainty', 'volatile', 'sell',
                            'downgrade', 'warning', 'fear', 'correction', 'bearish',
                            'resistance', 'rejection', 'fail', 'trouble']
            },
            'fr': {
                'very_positive': ['explosion', 'envolée', 'record', 'historique', 'exceptionnel',
                                  'remarquable', 'spectaculaire', 'impressionnant'],
                'positive': ['hausse', 'gain', 'croissance', 'profit', 'positif', 
                            'augmentation', 'amélioration', 'progression', 'rebond',
                            'opportunité', 'potentiel', 'soutien', 'confiance'],
                'very_negative': ['effondrement', 'chute', 'crash', 'crise', 'catastrophe',
                                  'scandale', 'fraude', 'faillite', 'panique'],
                'negative': ['baisse', 'perte', 'recul', 'repli', 'déclin',
                            'faible', 'inquiétude', 'risque', 'incertitude', 
                            'correction', 'résistance', 'rejet', 'échec']
            }
        }
    
    def scrape_all_news(self, regions: List[str] = None, 
                        categories: List[str] = None) -> List[dict]:
        """
        Scrape les news de toutes les régions et catégories spécifiées
        """
        regions = regions or ['USA', 'FRANCE', 'UK', 'GLOBAL']
        categories = categories or ['finance', 'crypto']
        
        cache_key = f"news_{'_'.join(regions)}_{'_'.join(categories)}"
        if cache_key in self.cache:
            data, ts = self.cache[cache_key]
            if time.time() - ts < self.cache_ttl:
                return data
        
        all_news = []
        
        def fetch_feed(url: str, region: str, category: str) -> List[dict]:
            try:
                feed = feedparser.parse(url)
                news = []
                
                for entry in feed.entries[:15]:
                    news.append({
                        'title': entry.get('title', ''),
                        'summary': entry.get('summary', entry.get('description', ''))[:300],
                        'link': entry.get('link', ''),
                        'published': entry.get('published', entry.get('pubDate', '')),
                        'timestamp': self._parse_date(entry.get('published', '')),
                        'source': feed.feed.get('title', 'Unknown'),
                        'region': region,
                        'category': category
                    })
                return news
            except Exception as e:
                return []
        
        with ThreadPoolExecutor(max_workers=12) as executor:
            futures = []
            
            for region in regions:
                if region in self.rss_sources:
                    for category in categories:
                        if category in self.rss_sources[region]:
                            for url in self.rss_sources[region][category]:
                                futures.append(
                                    executor.submit(fetch_feed, url, region, category)
                                )
            
            for future in as_completed(futures):
                try:
                    result = future.result(timeout=10)
                    all_news.extend(result)
                except:
                    pass
        
        # Scraping supplémentaire (Google News, Reddit, etc.)
        additional_news = self._scrape_additional_sources(regions)
        all_news.extend(additional_news)
        
        # Dédoublonnage et tri
        seen = set()
        unique_news = []
        for news in all_news:
            key = news['title'][:60].lower()
            if key not in seen and news['title']:
                seen.add(key)
                # Analyser le sentiment
                news['sentiment'] = self.analyze_sentiment(
                    news['title'] + ' ' + news.get('summary', '')
                )
                unique_news.append(news)
        
        # Trier par date puis par pertinence
        unique_news.sort(key=lambda x: (x.get('timestamp', 0), 
                                        abs(x['sentiment']['score'] - 0.5)), 
                        reverse=True)
        
        result = unique_news[:100]
        self.cache[cache_key] = (result, time.time())
        
        return result
    
    def _scrape_additional_sources(self, regions: List[str]) -> List[dict]:
        """Scrape des sources additionnelles"""
        news = []
        
        # Google News pour chaque région
        google_queries = {
            'USA': 'stock market investing',
            'FRANCE': 'bourse actions investissement',
            'UK': 'FTSE stock market',
            'GLOBAL': 'cryptocurrency bitcoin ethereum'
        }
        
        for region in regions:
            if region in google_queries:
                query = google_queries[region]
                try:
                    url = f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
                    feed = feedparser.parse(url)
                    
                    for entry in feed.entries[:10]:
                        news.append({
                            'title': entry.get('title', ''),
                            'summary': '',
                            'link': entry.get('link', ''),
                            'published': entry.get('published', ''),
                            'timestamp': self._parse_date(entry.get('published', '')),
                            'source': 'Google News',
                            'region': region,
                            'category': 'general'
                        })
                except:
                    pass
        
        # CryptoPanic pour crypto
        try:
            url = "https://cryptopanic.com/api/v1/posts/?auth_token=free&public=true"
            response = self.session.get(url, timeout=10)
            data = response.json()
            
            for post in data.get('results', [])[:20]:
                sentiment_vote = post.get('votes', {})
                pos = sentiment_vote.get('positive', 0)
                neg = sentiment_vote.get('negative', 0)
                
                news.append({
                    'title': post.get('title', ''),
                    'summary': '',
                    'link': post.get('url', ''),
                    'published': post.get('published_at', ''),
                    'timestamp': self._parse_date(post.get('published_at', '')),
                    'source': post.get('source', {}).get('title', 'CryptoPanic'),
                    'region': 'GLOBAL',
                    'category': 'crypto',
                    'community_sentiment': pos / (pos + neg) if (pos + neg) > 0 else 0.5
                })
        except:
            pass
        
        return news
    
    def _parse_date(self, date_str: str) -> float:
        """Parse une date en timestamp"""
        if not date_str:
            return time.time()
        
        formats = [
            '%a, %d %b %Y %H:%M:%S %z',
            '%a, %d %b %Y %H:%M:%S GMT',
            '%Y-%m-%dT%H:%M:%SZ',
            '%Y-%m-%dT%H:%M:%S.%fZ',
            '%Y-%m-%dT%H:%M:%S%z',
            '%Y-%m-%d %H:%M:%S',
        ]
        
        for fmt in formats:
            try:
                dt = datetime.strptime(date_str.strip(), fmt)
                return dt.timestamp()
            except:
                continue
        
        return time.time()
    
    def analyze_sentiment(self, text: str, lang: str = 'en') -> Dict:
        """
        Analyse le sentiment d'un texte avec scoring avancé
        """
        if not text:
            return {'score': 0.5, 'label': 'NEUTRAL', 'confidence': 0}
        
        text_lower = text.lower()
        
        # Détecter la langue
        if any(word in text_lower for word in ['le', 'la', 'les', 'un', 'une', 'des', 'est', 'sont']):
            lang = 'fr'
        
        dict_lang = self.sentiment_dicts.get(lang, self.sentiment_dicts['en'])
        
        # Compter les mots sentiment
        very_pos_count = sum(1 for word in dict_lang['very_positive'] if word in text_lower)
        pos_count = sum(1 for word in dict_lang['positive'] if word in text_lower)
        very_neg_count = sum(1 for word in dict_lang['very_negative'] if word in text_lower)
        neg_count = sum(1 for word in dict_lang['negative'] if word in text_lower)
        
        # Score pondéré
        positive_score = very_pos_count * 2 + pos_count
        negative_score = very_neg_count * 2 + neg_count
        
        total = positive_score + negative_score
        
        if total == 0:
            return {'score': 0.5, 'label': 'NEUTRAL', 'confidence': 0}
        
        # Score normalisé (0-1)
        score = (positive_score + 0.5 * total) / (2 * total)
        
        # Ajustements contextuels
        # Négation
        negators = ['not', 'no', "n't", 'never', 'without', 'despite', 'pas', 'non', 'jamais']
        negation_count = sum(1 for neg in negators if neg in text_lower)
        if negation_count > 0:
            score = 1 - score  # Inverser le sentiment
        
        # Amplificateurs
        amplifiers = ['very', 'extremely', 'highly', 'significantly', 'très', 'extrêmement']
        amp_count = sum(1 for amp in amplifiers if amp in text_lower)
        if amp_count > 0:
            # Amplifier l'écart par rapport à neutral
            score = 0.5 + (score - 0.5) * (1 + amp_count * 0.2)
        
        score = max(0, min(1, score))
        
        # Label
        if score >= 0.7:
            label = 'VERY_POSITIVE' if score >= 0.85 else 'POSITIVE'
        elif score <= 0.3:
            label = 'VERY_NEGATIVE' if score <= 0.15 else 'NEGATIVE'
        else:
            label = 'NEUTRAL'
        
        # Confiance basée sur le nombre de mots trouvés
        confidence = min(total / 5, 1.0)
        
        return {
            'score': round(score, 3),
            'label': label,
            'confidence': round(confidence, 2),
            'positive_words': positive_score,
            'negative_words': negative_score
        }
    
    def get_ticker_sentiment(self, ticker: str, news_list: List[dict] = None) -> Dict:
        """
        Calcule le sentiment agrégé pour un ticker spécifique
        """
        if news_list is None:
            news_list = self.scrape_all_news()
        
        ticker_upper = ticker.upper()
        relevant_news = []
        
        # Chercher les news mentionnant le ticker
        for news in news_list:
            text = (news.get('title', '') + ' ' + news.get('summary', '')).upper()
            if ticker_upper in text or ticker_upper.replace('.PA', '').replace('.L', '').replace('.AS', '') in text:
                relevant_news.append(news)
        
        if not relevant_news:
            return {
                'ticker': ticker,
                'sentiment_score': 0.5,
                'news_count': 0,
                'sentiment_label': 'NEUTRAL',
                'recent_news': []
            }
        
        # Calculer le sentiment moyen pondéré par récence
        now = time.time()
        weighted_sum = 0
        weight_total = 0
        
        for news in relevant_news:
            age_hours = (now - news.get('timestamp', now)) / 3600
            # Pondération: plus récent = plus de poids (decay exponentiel)
            weight = 1 / (1 + age_hours / 24)
            
            sentiment = news.get('sentiment', {}).get('score', 0.5)
            weighted_sum += sentiment * weight
            weight_total += weight
        
        avg_sentiment = weighted_sum / weight_total if weight_total > 0 else 0.5
        
        # Label
        if avg_sentiment >= 0.65:
            label = 'BULLISH'
        elif avg_sentiment <= 0.35:
            label = 'BEARISH'
        else:
            label = 'NEUTRAL'
        
        return {
            'ticker': ticker,
            'sentiment_score': round(avg_sentiment, 3),
            'news_count': len(relevant_news),
            'sentiment_label': label,
            'recent_news': relevant_news[:5]
        }
    
    def get_market_sentiment(self, market: str = 'ALL') -> Dict:
        """
        Calcule le sentiment global du marché
        """
        news = self.scrape_all_news()
        
        if market != 'ALL':
            news = [n for n in news if n.get('category') == market.lower() or 
                   n.get('region') == market]
        
        if not news:
            return {
                'market': market,
                'sentiment_score': 0.5,
                'label': 'NEUTRAL',
                'news_count': 0
            }
        
        sentiments = [n.get('sentiment', {}).get('score', 0.5) for n in news]
        avg_sentiment = sum(sentiments) / len(sentiments)
        
        # Distribution
        bullish = sum(1 for s in sentiments if s > 0.6)
        bearish = sum(1 for s in sentiments if s < 0.4)
        neutral = len(sentiments) - bullish - bearish
        
        if avg_sentiment >= 0.6:
            label = 'BULLISH'
        elif avg_sentiment <= 0.4:
            label = 'BEARISH'
        else:
            label = 'NEUTRAL'
        
        return {
            'market': market,
            'sentiment_score': round(avg_sentiment, 3),
            'label': label,
            'news_count': len(news),
            'distribution': {
                'bullish': bullish,
                'neutral': neutral,
                'bearish': bearish
            }
        }


class AlertDetector:
    """
    Détecteur d'alertes et d'événements importants
    """
    
    def __init__(self):
        self.alert_keywords = {
            'urgent': ['breaking', 'urgent', 'alert', 'flash', 'just in', 'dernière heure'],
            'major_move': ['surge', 'crash', 'plunge', 'skyrocket', 'collapse', 'explosion'],
            'regulatory': ['sec', 'regulation', 'ban', 'approve', 'lawsuit', 'investigation'],
            'earnings': ['earnings', 'revenue', 'profit', 'quarterly', 'guidance', 'results'],
            'ma': ['acquisition', 'merger', 'buyout', 'takeover', 'deal'],
            'macro': ['fed', 'ecb', 'rate', 'inflation', 'gdp', 'employment', 'recession']
        }
    
    def detect_alerts(self, news_list: List[dict]) -> List[dict]:
        """
        Détecte les alertes importantes dans les news
        """
        alerts = []
        
        for news in news_list:
            text = (news.get('title', '') + ' ' + news.get('summary', '')).lower()
            
            detected_categories = []
            importance = 0
            
            for category, keywords in self.alert_keywords.items():
                matches = sum(1 for kw in keywords if kw in text)
                if matches > 0:
                    detected_categories.append(category)
                    importance += matches
            
            if detected_categories:
                alerts.append({
                    'news': news,
                    'categories': detected_categories,
                    'importance': importance,
                    'timestamp': news.get('timestamp', time.time())
                })
        
        # Trier par importance
        alerts.sort(key=lambda x: (x['importance'], x['timestamp']), reverse=True)
        
        return alerts[:20]
    
    def get_high_impact_events(self, news_list: List[dict]) -> List[dict]:
        """
        Identifie les événements à fort impact potentiel
        """
        alerts = self.detect_alerts(news_list)
        
        high_impact = []
        for alert in alerts:
            if alert['importance'] >= 2 or 'urgent' in alert['categories']:
                sentiment = alert['news'].get('sentiment', {})
                
                impact_direction = 'NEUTRAL'
                if sentiment.get('score', 0.5) > 0.6:
                    impact_direction = 'BULLISH'
                elif sentiment.get('score', 0.5) < 0.4:
                    impact_direction = 'BEARISH'
                
                high_impact.append({
                    'title': alert['news'].get('title', ''),
                    'source': alert['news'].get('source', ''),
                    'categories': alert['categories'],
                    'impact_direction': impact_direction,
                    'importance': alert['importance'],
                    'link': alert['news'].get('link', ''),
                    'time_ago': self._time_ago(alert['timestamp'])
                })
        
        return high_impact
    
    def _time_ago(self, timestamp: float) -> str:
        """Retourne le temps écoulé en format lisible"""
        diff = time.time() - timestamp
        
        if diff < 60:
            return "Just now"
        elif diff < 3600:
            return f"{int(diff/60)} min ago"
        elif diff < 86400:
            return f"{int(diff/3600)} hours ago"
        else:
            return f"{int(diff/86400)} days ago"
