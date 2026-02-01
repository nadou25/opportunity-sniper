"""
🌍 GLOBAL DATA FETCHER - Scraping Multi-Régions Ultra-Avancé
France, Pays-Bas, UK, USA + Sources Mondiales
APIs Gratuites et Web Scraping
"""

import requests
import pandas as pd
from datetime import datetime, timedelta
import time
from typing import Dict, List, Optional, Tuple
import json
from bs4 import BeautifulSoup
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
import feedparser


class GlobalDataFetcher:
    """
    Fetcher de données mondial avec support multi-régions
    
    Régions supportées:
    - USA (NYSE, NASDAQ)
    - France (Euronext Paris)
    - Pays-Bas (Euronext Amsterdam)
    - UK (London Stock Exchange)
    - Crypto (Global)
    - Commodities (Global)
    """
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'application/json, text/html',
            'Accept-Language': 'en-US,en;q=0.9,fr;q=0.8',
        })
        
        self.cache = {}
        self.cache_ttl = 30  # 30 secondes pour données temps réel
        
        # Configuration des marchés par région
        self.market_config = {
            'USA': {
                'stocks': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 
                          'JPM', 'V', 'JNJ', 'WMT', 'PG', 'XOM', 'UNH', 'HD',
                          'BAC', 'MA', 'PFE', 'ABBV', 'KO', 'PEP', 'MRK', 'COST',
                          'TMO', 'AVGO', 'CSCO', 'ACN', 'MCD', 'ABT', 'DHR', 'TXN'],
                'etfs': ['SPY', 'QQQ', 'IWM', 'DIA', 'VTI', 'VOO', 'ARKK', 
                        'XLF', 'XLE', 'XLK', 'GLD', 'SLV', 'USO', 'VWO'],
                'suffix': '',
                'currency': 'USD'
            },
            'FRANCE': {
                'stocks': ['MC.PA', 'OR.PA', 'SAN.PA', 'AI.PA', 'SU.PA', 'BNP.PA',
                          'TTE.PA', 'AIR.PA', 'SAF.PA', 'DSY.PA', 'KER.PA', 'RI.PA',
                          'CAP.PA', 'STM.PA', 'VIV.PA', 'ORA.PA', 'ACA.PA', 'CS.PA',
                          'DG.PA', 'EN.PA', 'ENGI.PA', 'HO.PA', 'SGO.PA', 'PUB.PA'],
                'indices': ['^FCHI'],  # CAC 40
                'suffix': '.PA',
                'currency': 'EUR'
            },
            'NETHERLANDS': {
                'stocks': ['ASML.AS', 'PHIA.AS', 'UNA.AS', 'INGA.AS', 'HEIA.AS',
                          'AD.AS', 'WKL.AS', 'RAND.AS', 'ABN.AS', 'KPN.AS',
                          'AKZA.AS', 'DSM.AS', 'MT.AS', 'URW.AS', 'NN.AS'],
                'indices': ['^AEX'],  # AEX
                'suffix': '.AS',
                'currency': 'EUR'
            },
            'UK': {
                'stocks': ['SHEL.L', 'AZN.L', 'HSBA.L', 'ULVR.L', 'BP.L', 'GSK.L',
                          'RIO.L', 'BATS.L', 'DGE.L', 'LSEG.L', 'REL.L', 'VOD.L',
                          'NG.L', 'PRU.L', 'LLOY.L', 'AAL.L', 'BA.L', 'ABF.L',
                          'CRH.L', 'NWG.L', 'RR.L', 'STAN.L', 'TSCO.L', 'WPP.L'],
                'indices': ['^FTSE'],  # FTSE 100
                'suffix': '.L',
                'currency': 'GBP'
            }
        }
        
        # Top cryptos à suivre
        self.crypto_ids = [
            'bitcoin', 'ethereum', 'binancecoin', 'ripple', 'cardano', 'solana',
            'polkadot', 'dogecoin', 'avalanche-2', 'chainlink', 'polygon', 'shiba-inu',
            'litecoin', 'uniswap', 'cosmos', 'ethereum-classic', 'stellar', 'monero',
            'filecoin', 'aptos', 'arbitrum', 'optimism', 'near', 'injective-protocol',
            'render-token', 'immutable-x', 'the-graph', 'hedera-hashgraph', 'fantom',
            'aave', 'maker', 'rocket-pool', 'lido-dao', 'axie-infinity', 'decentraland',
            'the-sandbox', 'pepe', 'bonk', 'floki', 'sui', 'sei-network', 'celestia'
        ]
    
    def _get_cached(self, key: str) -> Optional[dict]:
        """Récupère du cache si valide"""
        if key in self.cache:
            data, timestamp = self.cache[key]
            if time.time() - timestamp < self.cache_ttl:
                return data
        return None
    
    def _set_cache(self, key: str, data: dict):
        """Met en cache"""
        self.cache[key] = (data, time.time())
    
    # ==================== CRYPTO GLOBAL ====================
    
    def get_crypto_coingecko(self, limit: int = 100) -> pd.DataFrame:
        """CoinGecko API - Données crypto complètes"""
        cache_key = f'crypto_cg_{limit}'
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached
        
        try:
            url = "https://api.coingecko.com/api/v3/coins/markets"
            params = {
                'vs_currency': 'usd',
                'order': 'market_cap_desc',
                'per_page': limit,
                'page': 1,
                'sparkline': 'true',
                'price_change_percentage': '1h,24h,7d,30d'
            }
            
            response = self.session.get(url, params=params, timeout=15)
            response.raise_for_status()
            data = response.json()
            
            results = []
            for coin in data:
                sparkline = coin.get('sparkline_in_7d', {}).get('price', [])
                
                results.append({
                    'ticker': coin.get('symbol', '').upper(),
                    'name': coin.get('name', ''),
                    'price': coin.get('current_price', 0) or 0,
                    'change_1h': coin.get('price_change_percentage_1h_in_currency', 0) or 0,
                    'change_24h': coin.get('price_change_percentage_24h_in_currency', 0) or 0,
                    'change_7d': coin.get('price_change_percentage_7d_in_currency', 0) or 0,
                    'change_30d': coin.get('price_change_percentage_30d_in_currency', 0) or 0,
                    'volume_24h': coin.get('total_volume', 0) or 0,
                    'market_cap': coin.get('market_cap', 0) or 0,
                    'market_cap_rank': coin.get('market_cap_rank', 999) or 999,
                    'market': 'CRYPTO',
                    'region': 'GLOBAL',
                    'currency': 'USD',
                    'high_24h': coin.get('high_24h', 0) or 0,
                    'low_24h': coin.get('low_24h', 0) or 0,
                    'ath': coin.get('ath', 0) or 0,
                    'ath_change_pct': coin.get('ath_change_percentage', 0) or 0,
                    'atl': coin.get('atl', 0) or 0,
                    'circulating_supply': coin.get('circulating_supply', 0) or 0,
                    'total_supply': coin.get('total_supply', 0) or 0,
                    'sparkline_7d': sparkline[-168:] if sparkline else [],  # 7 jours de données horaires
                })
            
            df = pd.DataFrame(results)
            self._set_cache(cache_key, df)
            return df
            
        except Exception as e:
            print(f"⚠️ Erreur CoinGecko: {e}")
            return self._get_crypto_binance_fallback()
    
    def _get_crypto_binance_fallback(self) -> pd.DataFrame:
        """Binance comme fallback"""
        try:
            url = "https://api.binance.com/api/v3/ticker/24hr"
            response = self.session.get(url, timeout=10)
            data = response.json()
            
            results = []
            usdt_pairs = [d for d in data if d['symbol'].endswith('USDT')]
            
            # Trier par volume
            usdt_pairs.sort(key=lambda x: float(x.get('quoteVolume', 0)), reverse=True)
            
            for ticker in usdt_pairs[:100]:
                symbol = ticker['symbol'].replace('USDT', '')
                price = float(ticker.get('lastPrice', 0))
                
                results.append({
                    'ticker': symbol,
                    'name': symbol,
                    'price': price,
                    'change_1h': 0,
                    'change_24h': float(ticker.get('priceChangePercent', 0)),
                    'change_7d': 0,
                    'change_30d': 0,
                    'volume_24h': float(ticker.get('quoteVolume', 0)),
                    'market_cap': 0,
                    'market_cap_rank': 999,
                    'market': 'CRYPTO',
                    'region': 'GLOBAL',
                    'currency': 'USD',
                    'high_24h': float(ticker.get('highPrice', 0)),
                    'low_24h': float(ticker.get('lowPrice', 0)),
                })
            
            return pd.DataFrame(results)
        except Exception as e:
            print(f"⚠️ Erreur Binance: {e}")
            return pd.DataFrame()
    
    def get_crypto_messari(self) -> pd.DataFrame:
        """Messari API - Données enrichies"""
        try:
            url = "https://data.messari.io/api/v2/assets"
            params = {'limit': 50}
            
            response = self.session.get(url, params=params, timeout=15)
            data = response.json()
            
            results = []
            for asset in data.get('data', []):
                metrics = asset.get('metrics', {})
                market_data = metrics.get('market_data', {})
                
                results.append({
                    'ticker': asset.get('symbol', '').upper(),
                    'name': asset.get('name', ''),
                    'price': market_data.get('price_usd', 0),
                    'change_24h': market_data.get('percent_change_usd_last_24_hours', 0),
                    'volume_24h': market_data.get('real_volume_last_24_hours', 0),
                    'market_cap': metrics.get('marketcap', {}).get('current_marketcap_usd', 0),
                    'market': 'CRYPTO',
                    'region': 'GLOBAL',
                })
            
            return pd.DataFrame(results)
        except Exception as e:
            print(f"⚠️ Erreur Messari: {e}")
            return pd.DataFrame()
    
    # ==================== ACTIONS RÉGIONALES ====================
    
    def get_stocks_yahoo_scrape(self, symbols: List[str], region: str = 'USA') -> pd.DataFrame:
        """Scrape Yahoo Finance pour les données actions"""
        results = []
        
        def fetch_single(symbol: str) -> Optional[dict]:
            cache_key = f'stock_{symbol}'
            cached = self._get_cached(cache_key)
            if cached is not None:
                return cached
            
            try:
                # Yahoo Finance quote page
                url = f"https://query1.finance.yahoo.com/v7/finance/quote"
                params = {'symbols': symbol}
                
                response = self.session.get(url, params=params, timeout=10)
                data = response.json()
                
                quote = data.get('quoteResponse', {}).get('result', [])
                if not quote:
                    return None
                
                q = quote[0]
                
                result = {
                    'ticker': q.get('symbol', symbol),
                    'name': q.get('shortName', q.get('longName', symbol)),
                    'price': q.get('regularMarketPrice', 0) or 0,
                    'change_1h': q.get('regularMarketChangePercent', 0) * 0.25 or 0,
                    'change_24h': q.get('regularMarketChangePercent', 0) or 0,
                    'change_7d': 0,
                    'volume_24h': q.get('regularMarketVolume', 0) or 0,
                    'market_cap': q.get('marketCap', 0) or 0,
                    'market': 'ETF' if q.get('quoteType') == 'ETF' else 'STOCK',
                    'region': region,
                    'currency': q.get('currency', 'USD'),
                    'high_24h': q.get('regularMarketDayHigh', 0) or 0,
                    'low_24h': q.get('regularMarketDayLow', 0) or 0,
                    'open': q.get('regularMarketOpen', 0) or 0,
                    'prev_close': q.get('regularMarketPreviousClose', 0) or 0,
                    'pe_ratio': q.get('trailingPE', 0) or 0,
                    'dividend_yield': q.get('dividendYield', 0) or 0,
                    'fifty_two_week_high': q.get('fiftyTwoWeekHigh', 0) or 0,
                    'fifty_two_week_low': q.get('fiftyTwoWeekLow', 0) or 0,
                    'avg_volume': q.get('averageDailyVolume3Month', 0) or 0,
                }
                
                self._set_cache(cache_key, result)
                return result
                
            except Exception as e:
                print(f"⚠️ Erreur Yahoo {symbol}: {e}")
                return None
        
        # Fetch en parallèle pour la vitesse
        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = {executor.submit(fetch_single, s): s for s in symbols}
            for future in as_completed(futures):
                result = future.result()
                if result:
                    results.append(result)
        
        return pd.DataFrame(results) if results else pd.DataFrame()
    
    def get_france_stocks(self) -> pd.DataFrame:
        """Actions françaises (CAC 40 et autres)"""
        config = self.market_config['FRANCE']
        return self.get_stocks_yahoo_scrape(config['stocks'], 'FRANCE')
    
    def get_netherlands_stocks(self) -> pd.DataFrame:
        """Actions néerlandaises (AEX)"""
        config = self.market_config['NETHERLANDS']
        return self.get_stocks_yahoo_scrape(config['stocks'], 'NETHERLANDS')
    
    def get_uk_stocks(self) -> pd.DataFrame:
        """Actions britanniques (FTSE 100)"""
        config = self.market_config['UK']
        return self.get_stocks_yahoo_scrape(config['stocks'], 'UK')
    
    def get_usa_stocks(self) -> pd.DataFrame:
        """Actions américaines (S&P 500, NASDAQ)"""
        config = self.market_config['USA']
        all_symbols = config['stocks'] + config['etfs']
        return self.get_stocks_yahoo_scrape(all_symbols, 'USA')
    
    # ==================== COMMODITÉS ====================
    
    def get_commodities_global(self) -> pd.DataFrame:
        """Commodités mondiales via plusieurs sources"""
        results = []
        
        # Metals Live API
        try:
            response = self.session.get("https://api.metals.live/v1/spot", timeout=10)
            metals = response.json()
            
            for metal in metals:
                results.append({
                    'ticker': metal.get('name', '')[:4].upper(),
                    'name': metal.get('name', ''),
                    'price': metal.get('price', 0),
                    'change_24h': metal.get('change', 0),
                    'volume_24h': 0,
                    'market_cap': 0,
                    'market': 'COMMODITY',
                    'region': 'GLOBAL',
                    'currency': 'USD',
                })
        except Exception as e:
            print(f"⚠️ Erreur metals.live: {e}")
        
        # Ajouter commodities simulées si données insuffisantes
        commodity_defaults = [
            ('OIL', 'Crude Oil WTI', 78.50),
            ('BRENT', 'Brent Crude', 82.00),
            ('GAS', 'Natural Gas', 2.85),
            ('COPPER', 'Copper', 4.25),
            ('WHEAT', 'Wheat', 550.0),
            ('CORN', 'Corn', 450.0),
            ('COFFEE', 'Coffee', 195.0),
        ]
        
        existing_tickers = {r['ticker'] for r in results}
        for ticker, name, price in commodity_defaults:
            if ticker not in existing_tickers:
                results.append({
                    'ticker': ticker,
                    'name': name,
                    'price': price,
                    'change_24h': 0,
                    'volume_24h': 0,
                    'market_cap': 0,
                    'market': 'COMMODITY',
                    'region': 'GLOBAL',
                    'currency': 'USD',
                })
        
        return pd.DataFrame(results)
    
    # ==================== FOREX ====================
    
    def get_forex_rates(self) -> pd.DataFrame:
        """Taux de change principaux"""
        pairs = [
            ('EUR', 'USD'), ('GBP', 'USD'), ('USD', 'JPY'), ('USD', 'CHF'),
            ('AUD', 'USD'), ('USD', 'CAD'), ('EUR', 'GBP'), ('EUR', 'JPY'),
            ('GBP', 'JPY'), ('NZD', 'USD')
        ]
        
        results = []
        
        # ExchangeRate-API (gratuit)
        try:
            base_url = "https://open.er-api.com/v6/latest/USD"
            response = self.session.get(base_url, timeout=10)
            data = response.json()
            rates = data.get('rates', {})
            
            for base, quote in pairs:
                if base == 'USD':
                    rate = rates.get(quote, 0)
                elif quote == 'USD':
                    rate = 1 / rates.get(base, 1) if rates.get(base) else 0
                else:
                    rate_base = rates.get(base, 1)
                    rate_quote = rates.get(quote, 1)
                    rate = rate_quote / rate_base if rate_base else 0
                
                results.append({
                    'ticker': f"{base}{quote}",
                    'name': f"{base}/{quote}",
                    'price': rate,
                    'change_24h': 0,
                    'volume_24h': 0,
                    'market_cap': 0,
                    'market': 'FOREX',
                    'region': 'GLOBAL',
                    'currency': quote,
                })
        except Exception as e:
            print(f"⚠️ Erreur Forex: {e}")
        
        return pd.DataFrame(results)
    
    # ==================== NEWS GLOBAL ====================
    
    def get_global_news(self, regions: List[str] = None) -> List[dict]:
        """Agrège les news de toutes les régions"""
        regions = regions or ['USA', 'FRANCE', 'UK', 'NETHERLANDS', 'GLOBAL']
        all_news = []
        
        news_sources = {
            'USA': [
                "https://feeds.finance.yahoo.com/rss/2.0/headline?region=US&lang=en-US",
                "https://www.cnbc.com/id/10000664/device/rss/rss.html",
                "https://feeds.marketwatch.com/marketwatch/topstories/",
            ],
            'FRANCE': [
                "https://www.boursorama.com/bourse/actualites/rss",
                "https://www.zonebourse.com/rss/articles.xml",
            ],
            'UK': [
                "https://feeds.finance.yahoo.com/rss/2.0/headline?region=UK&lang=en-GB",
                "https://www.fxstreet.com/rss/news",
            ],
            'GLOBAL': [
                "https://news.google.com/rss/search?q=stock+market&hl=en-US",
                "https://news.google.com/rss/search?q=cryptocurrency+bitcoin&hl=en-US",
                "https://cryptopanic.com/news/rss/",
            ]
        }
        
        def fetch_rss(url: str, region: str) -> List[dict]:
            try:
                feed = feedparser.parse(url)
                news = []
                for entry in feed.entries[:10]:
                    news.append({
                        'title': entry.get('title', ''),
                        'summary': entry.get('summary', '')[:200],
                        'link': entry.get('link', ''),
                        'published': entry.get('published', ''),
                        'source': feed.feed.get('title', 'Unknown'),
                        'region': region
                    })
                return news
            except:
                return []
        
        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = []
            for region in regions:
                if region in news_sources:
                    for url in news_sources[region]:
                        futures.append(executor.submit(fetch_rss, url, region))
            
            for future in as_completed(futures):
                all_news.extend(future.result())
        
        # Dédoublonnage
        seen = set()
        unique_news = []
        for news in all_news:
            key = news['title'][:50].lower()
            if key not in seen:
                seen.add(key)
                unique_news.append(news)
        
        return unique_news[:50]
    
    # ==================== DONNÉES ENRICHIES STARTUP/VC ====================
    
    def get_startup_opportunities(self) -> pd.DataFrame:
        """Détecte les opportunités startup via news et données publiques"""
        try:
            # Crunchbase news (scraping léger)
            url = "https://news.crunchbase.com/feed/"
            feed = feedparser.parse(url)
            
            startups = []
            funding_keywords = ['raises', 'funding', 'series', 'million', 'billion', 'valuation', 'ipo']
            
            for entry in feed.entries[:20]:
                title = entry.get('title', '').lower()
                if any(kw in title for kw in funding_keywords):
                    # Extraire le montant si possible
                    import re
                    amount_match = re.search(r'\$(\d+(?:\.\d+)?)\s*(million|billion|m|b)', title, re.I)
                    amount = 0
                    if amount_match:
                        num = float(amount_match.group(1))
                        unit = amount_match.group(2).lower()
                        if unit in ['billion', 'b']:
                            amount = num * 1000000000
                        else:
                            amount = num * 1000000
                    
                    startups.append({
                        'ticker': 'STARTUP',
                        'name': entry.get('title', '')[:50],
                        'price': 0,
                        'change_24h': 0,
                        'volume_24h': amount,
                        'market_cap': amount * 10,  # Estimation
                        'market': 'STARTUP',
                        'region': 'GLOBAL',
                        'currency': 'USD',
                        'funding_amount': amount,
                        'news_link': entry.get('link', ''),
                    })
            
            return pd.DataFrame(startups) if startups else pd.DataFrame()
        except Exception as e:
            print(f"⚠️ Erreur startups: {e}")
            return pd.DataFrame()
    
    # ==================== AGGREGATION GLOBALE ====================
    
    def get_all_global_markets(self, 
                               include_crypto: bool = True,
                               include_usa: bool = True,
                               include_france: bool = True,
                               include_uk: bool = True,
                               include_netherlands: bool = True,
                               include_commodities: bool = True,
                               include_forex: bool = True) -> pd.DataFrame:
        """
        Récupère toutes les données de tous les marchés mondiaux
        """
        all_data = []
        
        print("🌍 Chargement des marchés mondiaux...")
        
        # Parallel fetching pour vitesse
        with ThreadPoolExecutor(max_workers=6) as executor:
            futures = {}
            
            if include_crypto:
                futures[executor.submit(self.get_crypto_coingecko, 100)] = 'CRYPTO'
            
            if include_usa:
                futures[executor.submit(self.get_usa_stocks)] = 'USA'
            
            if include_france:
                futures[executor.submit(self.get_france_stocks)] = 'FRANCE'
            
            if include_uk:
                futures[executor.submit(self.get_uk_stocks)] = 'UK'
            
            if include_netherlands:
                futures[executor.submit(self.get_netherlands_stocks)] = 'NETHERLANDS'
            
            if include_commodities:
                futures[executor.submit(self.get_commodities_global)] = 'COMMODITIES'
            
            if include_forex:
                futures[executor.submit(self.get_forex_rates)] = 'FOREX'
            
            for future in as_completed(futures):
                market_type = futures[future]
                try:
                    df = future.result()
                    if not df.empty:
                        all_data.append(df)
                        print(f"  ✓ {market_type}: {len(df)} actifs chargés")
                except Exception as e:
                    print(f"  ✗ {market_type}: Erreur - {e}")
        
        if not all_data:
            return pd.DataFrame()
        
        # Combinaison de toutes les données
        combined = pd.concat(all_data, ignore_index=True)
        
        # Nettoyage et normalisation
        combined = combined.fillna(0)
        
        # Calcul de métriques supplémentaires
        combined['opportunity_score_base'] = 0
        
        print(f"✅ Total: {len(combined)} actifs chargés de {len(all_data)} marchés")
        
        return combined
    
    # ==================== SOCIAL SENTIMENT ====================
    
    def get_social_sentiment(self, ticker: str) -> Dict:
        """
        Récupère le sentiment social pour un ticker
        Via Reddit, Twitter trends, etc.
        """
        sentiment = {
            'reddit_mentions': 0,
            'twitter_mentions': 0,
            'sentiment_score': 0.5,
            'trending': False
        }
        
        # Reddit API (anonyme)
        try:
            subreddits = ['wallstreetbets', 'stocks', 'cryptocurrency', 'investing']
            
            for sub in subreddits[:2]:
                url = f"https://www.reddit.com/r/{sub}/search.json"
                params = {
                    'q': ticker,
                    'sort': 'new',
                    'limit': 10,
                    't': 'day'
                }
                headers = {'User-Agent': 'Mozilla/5.0 OpportunitySniper/1.0'}
                
                response = self.session.get(url, params=params, headers=headers, timeout=10)
                if response.status_code == 200:
                    data = response.json()
                    posts = data.get('data', {}).get('children', [])
                    sentiment['reddit_mentions'] += len(posts)
                    
                    # Analyse basique du sentiment
                    positive_words = ['buy', 'bullish', 'moon', 'gain', 'profit', 'up']
                    negative_words = ['sell', 'bearish', 'dump', 'loss', 'down', 'crash']
                    
                    pos_count = 0
                    neg_count = 0
                    
                    for post in posts:
                        title = post.get('data', {}).get('title', '').lower()
                        pos_count += sum(1 for w in positive_words if w in title)
                        neg_count += sum(1 for w in negative_words if w in title)
                    
                    if pos_count + neg_count > 0:
                        sentiment['sentiment_score'] = pos_count / (pos_count + neg_count)
                
                time.sleep(0.5)  # Rate limiting
                
        except Exception as e:
            pass
        
        sentiment['trending'] = sentiment['reddit_mentions'] > 5
        
        return sentiment
    
    def get_fear_greed_index(self) -> Dict:
        """Index Fear & Greed global"""
        try:
            # Alternative.me API pour crypto
            url = "https://api.alternative.me/fng/"
            response = self.session.get(url, timeout=10)
            data = response.json()
            
            fng = data.get('data', [{}])[0]
            
            return {
                'value': int(fng.get('value', 50)),
                'classification': fng.get('value_classification', 'Neutral'),
                'timestamp': fng.get('timestamp', '')
            }
        except:
            return {'value': 50, 'classification': 'Neutral', 'timestamp': ''}
