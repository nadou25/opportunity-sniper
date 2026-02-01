"""
📰 NEWS ANALYZER - Scraping et Analyse de Sentiment
Analyse les news pour détecter les opportunités
"""

import requests
import re
from typing import Dict, List, Tuple
from datetime import datetime, timedelta
from bs4 import BeautifulSoup
import time


class NewsAnalyzer:
    """Analyseur de news avec scoring de sentiment"""
    
    def __init__(self):
        self.sentiment_words = self._load_sentiment_dictionary()
        self.cache = {}
        self.cache_ttl = 300  # 5 minutes
        
    def _load_sentiment_dictionary(self) -> dict:
        """Dictionnaire de mots pour l'analyse de sentiment financier"""
        return {
            'positive': {
                # Mots très positifs (score +2)
                'strong': ['surge', 'soar', 'skyrocket', 'explode', 'breakthrough', 
                          'bullish', 'rally', 'boom', 'moonshot', 'outperform',
                          'record high', 'all-time high', 'massive gain', 'huge profit'],
                # Mots positifs (score +1)
                'moderate': ['rise', 'gain', 'growth', 'profit', 'positive', 'up',
                            'increase', 'improve', 'advance', 'climb', 'recover',
                            'upgrade', 'beat', 'exceed', 'strong', 'optimistic',
                            'opportunity', 'momentum', 'breakout', 'accumulate']
            },
            'negative': {
                # Mots très négatifs (score -2)
                'strong': ['crash', 'plunge', 'collapse', 'tank', 'dump', 'bearish',
                          'crisis', 'disaster', 'catastrophe', 'bankrupt', 'fraud',
                          'scandal', 'investigation', 'lawsuit', 'default'],
                # Mots négatifs (score -1)
                'moderate': ['fall', 'drop', 'decline', 'loss', 'negative', 'down',
                            'decrease', 'weak', 'miss', 'below', 'disappoint',
                            'concern', 'risk', 'uncertainty', 'volatile', 'sell',
                            'downgrade', 'warning', 'fear', 'correction']
            },
            'context_modifiers': {
                'amplifiers': ['very', 'extremely', 'significantly', 'sharply', 
                              'dramatically', 'massive', 'huge', 'major'],
                'negators': ['not', 'no', 'never', "n't", 'without', 'despite']
            }
        }
    
    def scrape_news(self, query: str = None, sources: List[str] = None) -> List[dict]:
        """Scrape les news de plusieurs sources"""
        cache_key = f"news_{query}"
        if cache_key in self.cache:
            data, ts = self.cache[cache_key]
            if time.time() - ts < self.cache_ttl:
                return data
        
        all_news = []
        
        # Yahoo Finance RSS
        yahoo_news = self._scrape_yahoo_finance(query)
        all_news.extend(yahoo_news)
        
        # Google News RSS
        google_news = self._scrape_google_news(query)
        all_news.extend(google_news)
        
        # Investing.com (simulation)
        investing_news = self._scrape_investing_news(query)
        all_news.extend(investing_news)
        
        # Dédoublonnage par titre
        seen_titles = set()
        unique_news = []
        for news in all_news:
            title_key = news['title'].lower()[:50]
            if title_key not in seen_titles:
                seen_titles.add(title_key)
                unique_news.append(news)
        
        # Tri par date
        unique_news.sort(key=lambda x: x.get('timestamp', 0), reverse=True)
        
        self.cache[cache_key] = (unique_news[:30], time.time())
        return unique_news[:30]
    
    def _scrape_yahoo_finance(self, query: str = None) -> List[dict]:
        """Scrape Yahoo Finance RSS"""
        news = []
        try:
            if query:
                url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={query}&region=US&lang=en-US"
            else:
                url = "https://feeds.finance.yahoo.com/rss/2.0/headline?region=US&lang=en-US"
            
            response = requests.get(url, timeout=10, headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            })
            
            soup = BeautifulSoup(response.content, 'xml')
            items = soup.find_all('item')
            
            for item in items[:15]:
                title = item.find('title')
                description = item.find('description')
                link = item.find('link')
                pub_date = item.find('pubDate')
                
                if title:
                    news.append({
                        'title': title.text,
                        'summary': description.text if description else '',
                        'link': link.text if link else '',
                        'source': 'Yahoo Finance',
                        'published': pub_date.text if pub_date else '',
                        'timestamp': self._parse_date(pub_date.text if pub_date else ''),
                        'ticker': query
                    })
        except Exception as e:
            print(f"Erreur Yahoo Finance: {e}")
        
        return news
    
    def _scrape_google_news(self, query: str = None) -> List[dict]:
        """Scrape Google News RSS"""
        news = []
        try:
            search_query = query if query else "stock market cryptocurrency"
            url = f"https://news.google.com/rss/search?q={search_query}+when:1d&hl=en-US&gl=US&ceid=US:en"
            
            response = requests.get(url, timeout=10, headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            })
            
            soup = BeautifulSoup(response.content, 'xml')
            items = soup.find_all('item')
            
            for item in items[:15]:
                title = item.find('title')
                link = item.find('link')
                pub_date = item.find('pubDate')
                source = item.find('source')
                
                if title:
                    news.append({
                        'title': title.text,
                        'summary': '',
                        'link': link.text if link else '',
                        'source': source.text if source else 'Google News',
                        'published': pub_date.text if pub_date else '',
                        'timestamp': self._parse_date(pub_date.text if pub_date else ''),
                        'ticker': query
                    })
        except Exception as e:
            print(f"Erreur Google News: {e}")
        
        return news
    
    def _scrape_investing_news(self, query: str = None) -> List[dict]:
        """Scrape des headlines généraux de marché"""
        news = []
        try:
            # CryptoPanic API (gratuit pour crypto)
            if query and query.upper() in ['BTC', 'ETH', 'SOL', 'XRP', 'ADA', 'DOGE']:
                url = f"https://cryptopanic.com/api/v1/posts/?auth_token=demo&currencies={query.upper()}"
                response = requests.get(url, timeout=10)
                data = response.json()
                
                for post in data.get('results', [])[:10]:
                    news.append({
                        'title': post.get('title', ''),
                        'summary': '',
                        'link': post.get('url', ''),
                        'source': post.get('source', {}).get('title', 'CryptoPanic'),
                        'published': post.get('published_at', ''),
                        'timestamp': self._parse_date(post.get('published_at', '')),
                        'ticker': query
                    })
        except Exception as e:
            print(f"Erreur Investing: {e}")
        
        return news
    
    def _parse_date(self, date_str: str) -> float:
        """Parse une date en timestamp"""
        if not date_str:
            return 0
        
        formats = [
            '%a, %d %b %Y %H:%M:%S %z',
            '%a, %d %b %Y %H:%M:%S GMT',
            '%Y-%m-%dT%H:%M:%SZ',
            '%Y-%m-%dT%H:%M:%S.%fZ',
        ]
        
        for fmt in formats:
            try:
                dt = datetime.strptime(date_str, fmt)
                return dt.timestamp()
            except:
                continue
        
        return 0
    
    def analyze_sentiment(self, text: str) -> dict:
        """Analyse le sentiment d'un texte"""
        if not text:
            return {'score': 0.5, 'label': 'NEUTRAL', 'confidence': 0.5}
        
        text_lower = text.lower()
        words = re.findall(r'\b\w+\b', text_lower)
        
        positive_score = 0
        negative_score = 0
        
        # Analyse mot par mot avec contexte
        for i, word in enumerate(words):
            # Check negators
            negated = False
            if i > 0 and words[i-1] in self.sentiment_words['context_modifiers']['negators']:
                negated = True
            
            # Check amplifiers
            amplified = 1
            if i > 0 and words[i-1] in self.sentiment_words['context_modifiers']['amplifiers']:
                amplified = 1.5
            
            # Score positif
            if word in self.sentiment_words['positive']['strong']:
                if negated:
                    negative_score += 2 * amplified
                else:
                    positive_score += 2 * amplified
            elif word in self.sentiment_words['positive']['moderate']:
                if negated:
                    negative_score += 1 * amplified
                else:
                    positive_score += 1 * amplified
            
            # Score négatif
            if word in self.sentiment_words['negative']['strong']:
                if negated:
                    positive_score += 2 * amplified
                else:
                    negative_score += 2 * amplified
            elif word in self.sentiment_words['negative']['moderate']:
                if negated:
                    positive_score += 1 * amplified
                else:
                    negative_score += 1 * amplified
        
        # Calcul du score final (0-1)
        total = positive_score + negative_score
        if total == 0:
            score = 0.5
            confidence = 0.3
        else:
            score = positive_score / total
            confidence = min(1, total / 10)
        
        # Label
        if score > 0.65:
            label = 'POSITIVE'
        elif score < 0.35:
            label = 'NEGATIVE'
        else:
            label = 'NEUTRAL'
        
        return {
            'score': round(score, 3),
            'label': label,
            'confidence': round(confidence, 3),
            'positive_count': positive_score,
            'negative_count': negative_score
        }
    
    def get_ticker_sentiment(self, ticker: str) -> Tuple[float, List[dict]]:
        """Retourne le sentiment agrégé pour un ticker"""
        news = self.scrape_news(ticker)
        
        if not news:
            return 0.5, []
        
        sentiments = []
        for article in news:
            text = f"{article['title']} {article.get('summary', '')}"
            sentiment = self.analyze_sentiment(text)
            article['sentiment'] = sentiment
            sentiments.append(sentiment['score'])
        
        # Score pondéré par la recency
        now = time.time()
        weighted_scores = []
        weights = []
        
        for i, article in enumerate(news):
            age_hours = (now - article.get('timestamp', 0)) / 3600
            weight = max(0.1, 1 - age_hours / 24)  # Décroissance sur 24h
            weighted_scores.append(article['sentiment']['score'] * weight)
            weights.append(weight)
        
        if weights:
            avg_sentiment = sum(weighted_scores) / sum(weights)
        else:
            avg_sentiment = 0.5
        
        return round(avg_sentiment, 3), news
    
    def get_market_sentiment(self, tickers: List[str] = None) -> Dict[str, float]:
        """Retourne les sentiments pour plusieurs tickers"""
        sentiments = {}
        
        # Sentiment général du marché
        general_news = self.scrape_news("stock market crypto")
        general_scores = [self.analyze_sentiment(n['title'])['score'] for n in general_news]
        sentiments['_MARKET_'] = sum(general_scores) / len(general_scores) if general_scores else 0.5
        
        # Sentiments par ticker
        if tickers:
            for ticker in tickers[:20]:  # Limite pour éviter rate limiting
                sentiment, _ = self.get_ticker_sentiment(ticker)
                sentiments[ticker] = sentiment
                time.sleep(0.1)  # Respect rate limits
        
        return sentiments


class AlertDetector:
    """Détecte les alertes importantes dans les news"""
    
    def __init__(self):
        self.alert_keywords = {
            'critical': {
                'keywords': ['breaking', 'urgent', 'alert', 'crash', 'halt', 
                            'emergency', 'bankruptcy', 'fraud', 'sec investigation'],
                'score_modifier': -30
            },
            'positive_catalyst': {
                'keywords': ['fda approval', 'partnership', 'acquisition', 'merger',
                            'earnings beat', 'upgrade', 'record revenue', 'breakout',
                            'institutional buying', 'short squeeze'],
                'score_modifier': 25
            },
            'negative_catalyst': {
                'keywords': ['earnings miss', 'downgrade', 'lawsuit', 'recall',
                            'layoffs', 'guidance cut', 'delisting', 'investigation'],
                'score_modifier': -20
            }
        }
    
    def detect_alerts(self, news: List[dict]) -> List[dict]:
        """Détecte les alertes dans une liste de news"""
        alerts = []
        
        for article in news:
            title_lower = article['title'].lower()
            
            for alert_type, config in self.alert_keywords.items():
                for keyword in config['keywords']:
                    if keyword in title_lower:
                        alerts.append({
                            'type': alert_type,
                            'title': article['title'],
                            'ticker': article.get('ticker', 'N/A'),
                            'source': article.get('source', 'Unknown'),
                            'score_modifier': config['score_modifier'],
                            'timestamp': article.get('timestamp', 0),
                            'link': article.get('link', '')
                        })
                        break
        
        return alerts
