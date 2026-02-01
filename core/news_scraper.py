"""
📰 NEWS SCRAPER AVANCÉ - Déclarations et Actualités d'Entreprises
Scrape les news financières, déclarations, earnings, etc.

Sources:
- Yahoo Finance RSS
- Google Finance News
- SEC Filings (USA)
- Company Press Releases
- Financial News Sites

Par Naknak pour Nadir
"""

import re
import time
from typing import Dict, List, Optional
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
import hashlib

# Try imports
try:
    import feedparser
    HAS_FEEDPARSER = True
except ImportError:
    HAS_FEEDPARSER = False

try:
    from bs4 import BeautifulSoup
    HAS_BS4 = True
except ImportError:
    HAS_BS4 = False

try:
    import urllib.request
    import urllib.error
    HAS_URLLIB = True
except ImportError:
    HAS_URLLIB = False


class NewsType(Enum):
    EARNINGS = "EARNINGS"  # Résultats financiers
    GUIDANCE = "GUIDANCE"  # Prévisions
    MERGER = "MERGER"  # Fusion/Acquisition
    DIVIDEND = "DIVIDEND"  # Dividendes
    INSIDER = "INSIDER"  # Trading interne
    ANALYST = "ANALYST"  # Recommandations
    GENERAL = "GENERAL"  # Nouvelles générales
    REGULATORY = "REGULATORY"  # Réglementaire
    PRODUCT = "PRODUCT"  # Nouveau produit


class SentimentLevel(Enum):
    VERY_POSITIVE = 2
    POSITIVE = 1
    NEUTRAL = 0
    NEGATIVE = -1
    VERY_NEGATIVE = -2


@dataclass
class NewsItem:
    """Structure d'une news"""
    title: str
    summary: str
    url: str
    source: str
    published: datetime
    symbol: str
    news_type: NewsType
    sentiment: SentimentLevel
    sentiment_score: float  # -1 to 1
    keywords: List[str]
    relevance_score: float  # 0 to 1
    
    def to_dict(self) -> Dict:
        return {
            'title': self.title,
            'summary': self.summary[:200],
            'url': self.url,
            'source': self.source,
            'published': self.published.isoformat(),
            'symbol': self.symbol,
            'type': self.news_type.value,
            'sentiment': self.sentiment.name,
            'sentiment_score': self.sentiment_score,
            'keywords': self.keywords,
            'relevance': self.relevance_score
        }


class AdvancedNewsScraper:
    """
    📰 SCRAPER DE NEWS AVANCÉ
    
    Fonctionnalités:
    - Scrape multiple sources
    - Analyse de sentiment automatique
    - Classification du type de news
    - Cache intelligent
    - Déduplication
    """
    
    def __init__(self):
        self.cache: Dict[str, List[NewsItem]] = {}
        self.cache_duration = 300  # 5 minutes
        self.cache_timestamps: Dict[str, float] = {}
        
        # Mots-clés pour classification
        self.earnings_keywords = [
            'earnings', 'revenue', 'profit', 'loss', 'EPS', 'quarterly', 
            'fiscal', 'results', 'beat', 'miss', 'guidance', 'outlook',
            'résultats', 'bénéfice', 'chiffre d\'affaires', 'trimestre'
        ]
        
        self.merger_keywords = [
            'merger', 'acquisition', 'acquire', 'takeover', 'deal', 'buy',
            'fusion', 'rachat', 'OPA', 'offre publique'
        ]
        
        self.dividend_keywords = [
            'dividend', 'payout', 'yield', 'distribution', 'dividende'
        ]
        
        self.regulatory_keywords = [
            'SEC', 'FDA', 'lawsuit', 'regulation', 'fine', 'settlement',
            'investigation', 'amende', 'régulation', 'procès'
        ]
        
        self.product_keywords = [
            'launch', 'release', 'product', 'innovation', 'patent',
            'lancement', 'produit', 'brevet', 'nouveau'
        ]
        
        # Mots-clés pour sentiment
        self.positive_keywords = [
            'surge', 'soar', 'jump', 'gain', 'rise', 'growth', 'beat',
            'upgrade', 'bullish', 'strong', 'record', 'success', 'boom',
            'hausse', 'record', 'succès', 'croissance', 'positif'
        ]
        
        self.negative_keywords = [
            'drop', 'fall', 'plunge', 'crash', 'decline', 'loss', 'miss',
            'downgrade', 'bearish', 'weak', 'concern', 'warning', 'risk',
            'baisse', 'chute', 'perte', 'risque', 'négatif', 'inquiétude'
        ]
        
        # User agent pour les requêtes
        self.user_agent = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        
    def _fetch_url(self, url: str, timeout: int = 10) -> Optional[str]:
        """Récupère le contenu d'une URL"""
        if not HAS_URLLIB:
            return None
            
        try:
            req = urllib.request.Request(url, headers={'User-Agent': self.user_agent})
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return response.read().decode('utf-8', errors='ignore')
        except Exception as e:
            print(f"Erreur fetch {url}: {e}")
            return None
    
    def _parse_rss(self, url: str) -> List[Dict]:
        """Parse un flux RSS"""
        if not HAS_FEEDPARSER:
            return []
            
        try:
            feed = feedparser.parse(url)
            return feed.entries
        except Exception as e:
            print(f"Erreur RSS {url}: {e}")
            return []
    
    def _classify_news_type(self, title: str, summary: str) -> NewsType:
        """Classifie le type de news"""
        text = (title + " " + summary).lower()
        
        if any(kw in text for kw in self.earnings_keywords):
            return NewsType.EARNINGS
        elif any(kw in text for kw in self.merger_keywords):
            return NewsType.MERGER
        elif any(kw in text for kw in self.dividend_keywords):
            return NewsType.DIVIDEND
        elif any(kw in text for kw in self.regulatory_keywords):
            return NewsType.REGULATORY
        elif any(kw in text for kw in self.product_keywords):
            return NewsType.PRODUCT
        else:
            return NewsType.GENERAL
    
    def _analyze_sentiment(self, title: str, summary: str) -> tuple:
        """Analyse le sentiment d'une news"""
        text = (title + " " + summary).lower()
        
        positive_count = sum(1 for kw in self.positive_keywords if kw in text)
        negative_count = sum(1 for kw in self.negative_keywords if kw in text)
        
        # Score de -1 à 1
        total = positive_count + negative_count
        if total == 0:
            score = 0
            level = SentimentLevel.NEUTRAL
        else:
            score = (positive_count - negative_count) / total
            
            if score >= 0.6:
                level = SentimentLevel.VERY_POSITIVE
            elif score >= 0.2:
                level = SentimentLevel.POSITIVE
            elif score <= -0.6:
                level = SentimentLevel.VERY_NEGATIVE
            elif score <= -0.2:
                level = SentimentLevel.NEGATIVE
            else:
                level = SentimentLevel.NEUTRAL
        
        return level, score
    
    def _extract_keywords(self, text: str, max_keywords: int = 5) -> List[str]:
        """Extrait les mots-clés importants"""
        # Mots communs à ignorer
        stopwords = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
                    'for', 'to', 'of', 'and', 'in', 'on', 'at', 'by', 'with',
                    'le', 'la', 'les', 'de', 'du', 'des', 'et', 'en', 'un', 'une'}
        
        # Nettoyer le texte
        words = re.findall(r'\b[A-Za-z]{3,}\b', text.lower())
        words = [w for w in words if w not in stopwords]
        
        # Compter les occurrences
        word_count = {}
        for w in words:
            word_count[w] = word_count.get(w, 0) + 1
        
        # Top keywords
        sorted_words = sorted(word_count.items(), key=lambda x: x[1], reverse=True)
        return [w for w, c in sorted_words[:max_keywords]]
    
    def _calculate_relevance(self, title: str, symbol: str) -> float:
        """Calcule la pertinence d'une news pour un symbole"""
        title_lower = title.lower()
        symbol_lower = symbol.lower()
        
        # Le symbole est mentionné directement
        if symbol_lower in title_lower or symbol.upper() in title:
            return 1.0
        
        # Mots financiers importants
        financial_keywords = ['stock', 'share', 'price', 'market', 'trading']
        keyword_matches = sum(1 for kw in financial_keywords if kw in title_lower)
        
        return min(0.5 + keyword_matches * 0.1, 0.9)
    
    def _is_cached(self, symbol: str) -> bool:
        """Vérifie si les news sont en cache"""
        if symbol not in self.cache_timestamps:
            return False
        return time.time() - self.cache_timestamps[symbol] < self.cache_duration
    
    def _deduplicate(self, news_list: List[NewsItem]) -> List[NewsItem]:
        """Supprime les doublons"""
        seen_hashes = set()
        unique_news = []
        
        for news in news_list:
            # Hash basé sur le titre
            title_hash = hashlib.md5(news.title.encode()).hexdigest()
            if title_hash not in seen_hashes:
                seen_hashes.add(title_hash)
                unique_news.append(news)
        
        return unique_news
    
    def scrape_yahoo_finance(self, symbol: str) -> List[NewsItem]:
        """Scrape Yahoo Finance RSS"""
        news_list = []
        url = f"https://finance.yahoo.com/rss/headline?s={symbol}"
        
        entries = self._parse_rss(url)
        
        for entry in entries[:10]:  # Max 10 news
            try:
                title = entry.get('title', '')
                summary = entry.get('summary', entry.get('description', ''))
                link = entry.get('link', '')
                
                # Date
                published = entry.get('published_parsed')
                if published:
                    pub_date = datetime(*published[:6])
                else:
                    pub_date = datetime.now()
                
                # Classification et sentiment
                news_type = self._classify_news_type(title, summary)
                sentiment, score = self._analyze_sentiment(title, summary)
                keywords = self._extract_keywords(title + " " + summary)
                relevance = self._calculate_relevance(title, symbol)
                
                news_item = NewsItem(
                    title=title,
                    summary=summary,
                    url=link,
                    source="Yahoo Finance",
                    published=pub_date,
                    symbol=symbol,
                    news_type=news_type,
                    sentiment=sentiment,
                    sentiment_score=score,
                    keywords=keywords,
                    relevance_score=relevance
                )
                news_list.append(news_item)
                
            except Exception as e:
                continue
        
        return news_list
    
    def scrape_google_finance(self, symbol: str) -> List[NewsItem]:
        """Scrape Google Finance News"""
        news_list = []
        url = f"https://news.google.com/rss/search?q={symbol}+stock&hl=en-US&gl=US"
        
        entries = self._parse_rss(url)
        
        for entry in entries[:10]:
            try:
                title = entry.get('title', '')
                link = entry.get('link', '')
                
                # Extraire la source du titre (format: "Title - Source")
                source = "Google News"
                if ' - ' in title:
                    parts = title.rsplit(' - ', 1)
                    if len(parts) == 2:
                        title, source = parts
                
                # Date
                published = entry.get('published_parsed')
                if published:
                    pub_date = datetime(*published[:6])
                else:
                    pub_date = datetime.now()
                
                # Classification
                news_type = self._classify_news_type(title, "")
                sentiment, score = self._analyze_sentiment(title, "")
                keywords = self._extract_keywords(title)
                relevance = self._calculate_relevance(title, symbol)
                
                news_item = NewsItem(
                    title=title,
                    summary="",
                    url=link,
                    source=source,
                    published=pub_date,
                    symbol=symbol,
                    news_type=news_type,
                    sentiment=sentiment,
                    sentiment_score=score,
                    keywords=keywords,
                    relevance_score=relevance
                )
                news_list.append(news_item)
                
            except Exception as e:
                continue
        
        return news_list
    
    def scrape_seeking_alpha_rss(self, symbol: str) -> List[NewsItem]:
        """Scrape Seeking Alpha RSS"""
        news_list = []
        url = f"https://seekingalpha.com/api/sa/combined/{symbol}.xml"
        
        entries = self._parse_rss(url)
        
        for entry in entries[:5]:
            try:
                title = entry.get('title', '')
                summary = entry.get('summary', '')
                link = entry.get('link', '')
                
                published = entry.get('published_parsed')
                if published:
                    pub_date = datetime(*published[:6])
                else:
                    pub_date = datetime.now()
                
                news_type = self._classify_news_type(title, summary)
                sentiment, score = self._analyze_sentiment(title, summary)
                keywords = self._extract_keywords(title + " " + summary)
                relevance = self._calculate_relevance(title, symbol)
                
                news_item = NewsItem(
                    title=title,
                    summary=summary,
                    url=link,
                    source="Seeking Alpha",
                    published=pub_date,
                    symbol=symbol,
                    news_type=news_type,
                    sentiment=sentiment,
                    sentiment_score=score,
                    keywords=keywords,
                    relevance_score=relevance
                )
                news_list.append(news_item)
                
            except Exception:
                continue
        
        return news_list
    
    def scrape_marketwatch_rss(self, symbol: str) -> List[NewsItem]:
        """Scrape MarketWatch RSS"""
        news_list = []
        url = f"https://feeds.marketwatch.com/marketwatch/topstories/"
        
        entries = self._parse_rss(url)
        
        for entry in entries[:10]:
            try:
                title = entry.get('title', '')
                summary = entry.get('summary', '')
                link = entry.get('link', '')
                
                # Vérifier si c'est pertinent pour le symbole
                if symbol.upper() not in title.upper() and symbol.lower() not in summary.lower():
                    continue
                
                published = entry.get('published_parsed')
                if published:
                    pub_date = datetime(*published[:6])
                else:
                    pub_date = datetime.now()
                
                news_type = self._classify_news_type(title, summary)
                sentiment, score = self._analyze_sentiment(title, summary)
                keywords = self._extract_keywords(title + " " + summary)
                
                news_item = NewsItem(
                    title=title,
                    summary=summary,
                    url=link,
                    source="MarketWatch",
                    published=pub_date,
                    symbol=symbol,
                    news_type=news_type,
                    sentiment=sentiment,
                    sentiment_score=score,
                    keywords=keywords,
                    relevance_score=1.0
                )
                news_list.append(news_item)
                
            except Exception:
                continue
        
        return news_list
    
    def get_news(self, symbol: str, max_age_days: int = 7) -> List[NewsItem]:
        """
        🎯 MÉTHODE PRINCIPALE - Récupère toutes les news pour un symbole
        
        Args:
            symbol: Le ticker (ex: AAPL, MSFT)
            max_age_days: Age maximum des news en jours
        
        Returns:
            Liste de NewsItem triées par date
        """
        
        # Check cache
        if self._is_cached(symbol):
            return self.cache[symbol]
        
        all_news = []
        
        # Scrape toutes les sources
        all_news.extend(self.scrape_yahoo_finance(symbol))
        all_news.extend(self.scrape_google_finance(symbol))
        
        # Optional sources
        try:
            all_news.extend(self.scrape_seeking_alpha_rss(symbol))
        except:
            pass
        
        # Filtrer par âge
        cutoff_date = datetime.now() - timedelta(days=max_age_days)
        all_news = [n for n in all_news if n.published >= cutoff_date]
        
        # Dédupliquer
        all_news = self._deduplicate(all_news)
        
        # Trier par date (plus récent d'abord)
        all_news.sort(key=lambda x: x.published, reverse=True)
        
        # Cache
        self.cache[symbol] = all_news
        self.cache_timestamps[symbol] = time.time()
        
        return all_news
    
    def get_aggregate_sentiment(self, symbol: str) -> Dict:
        """
        Calcule le sentiment agrégé de toutes les news
        """
        news = self.get_news(symbol)
        
        if not news:
            return {
                'overall_sentiment': 'NEUTRAL',
                'sentiment_score': 0.0,
                'news_count': 0,
                'positive_count': 0,
                'negative_count': 0,
                'neutral_count': 0,
                'latest_news': None
            }
        
        positive = sum(1 for n in news if n.sentiment_score > 0.2)
        negative = sum(1 for n in news if n.sentiment_score < -0.2)
        neutral = len(news) - positive - negative
        
        avg_score = sum(n.sentiment_score for n in news) / len(news)
        
        if avg_score >= 0.3:
            overall = 'VERY_POSITIVE'
        elif avg_score >= 0.1:
            overall = 'POSITIVE'
        elif avg_score <= -0.3:
            overall = 'VERY_NEGATIVE'
        elif avg_score <= -0.1:
            overall = 'NEGATIVE'
        else:
            overall = 'NEUTRAL'
        
        return {
            'overall_sentiment': overall,
            'sentiment_score': avg_score,
            'news_count': len(news),
            'positive_count': positive,
            'negative_count': negative,
            'neutral_count': neutral,
            'latest_news': news[0].to_dict() if news else None
        }
    
    def get_earnings_news(self, symbol: str) -> List[NewsItem]:
        """Filtre uniquement les news d'earnings"""
        news = self.get_news(symbol)
        return [n for n in news if n.news_type == NewsType.EARNINGS]
    
    def get_critical_news(self, symbol: str) -> List[NewsItem]:
        """Retourne les news critiques (fort sentiment)"""
        news = self.get_news(symbol)
        return [n for n in news if abs(n.sentiment_score) >= 0.5 or n.relevance_score >= 0.9]


# Singleton pour utilisation globale
_scraper_instance = None

def get_news_scraper() -> AdvancedNewsScraper:
    """Retourne l'instance singleton du scraper"""
    global _scraper_instance
    if _scraper_instance is None:
        _scraper_instance = AdvancedNewsScraper()
    return _scraper_instance
