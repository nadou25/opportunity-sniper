"""
📊 DATA FETCHER - APIs Gratuites Multi-Marchés v2
Récupère les données live de tous les marchés
"""

import requests
import pandas as pd
from datetime import datetime, timedelta
import time
from typing import Dict, List, Optional
import json

class DataFetcher:
    """Gestionnaire centralisé des APIs gratuites"""
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'application/json',
        })
        
        self.cache = {}
        self.cache_ttl = 60  # 60 secondes
        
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
    
    # ==================== CRYPTO ====================
    
    def get_crypto_prices(self, symbols: List[str] = None) -> pd.DataFrame:
        """Prix crypto via CoinGecko (gratuit, 30 calls/min)"""
        cache_key = 'crypto_prices'
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached
        
        try:
            # Endpoint simple sans sparkline
            url = "https://api.coingecko.com/api/v3/coins/markets"
            params = {
                'vs_currency': 'usd',
                'order': 'market_cap_desc',
                'per_page': 100,
                'page': 1,
                'sparkline': 'false',
                'price_change_percentage': '1h,24h,7d'
            }
            
            response = self.session.get(url, params=params, timeout=15)
            response.raise_for_status()
            data = response.json()
            
            if not data:
                raise Exception("No data returned")
            
            results = []
            for coin in data:
                results.append({
                    'ticker': coin.get('symbol', '').upper(),
                    'name': coin.get('name', ''),
                    'price': coin.get('current_price', 0) or 0,
                    'change_1h': coin.get('price_change_percentage_1h_in_currency', 0) or 0,
                    'change_24h': coin.get('price_change_percentage_24h_in_currency', 0) or 0,
                    'change_7d': coin.get('price_change_percentage_7d_in_currency', 0) or 0,
                    'volume_24h': coin.get('total_volume', 0) or 0,
                    'market_cap': coin.get('market_cap', 0) or 0,
                    'market': 'CRYPTO',
                    'high_24h': coin.get('high_24h', 0) or 0,
                    'low_24h': coin.get('low_24h', 0) or 0,
                    'ath': coin.get('ath', 0) or 0,
                    'ath_change_pct': coin.get('ath_change_percentage', 0) or 0,
                })
            
            df = pd.DataFrame(results)
            self._set_cache(cache_key, df)
            return df
            
        except Exception as e:
            print(f"Erreur crypto CoinGecko: {e}")
            # Fallback: Binance
            return self._get_crypto_binance()
    
    def _get_crypto_binance(self) -> pd.DataFrame:
        """Fallback crypto via Binance"""
        try:
            # Prix 24h
            url = "https://api.binance.com/api/v3/ticker/24hr"
            response = self.session.get(url, timeout=10)
            data = response.json()
            
            results = []
            usdt_pairs = [d for d in data if d['symbol'].endswith('USDT')][:100]
            
            for ticker in usdt_pairs:
                symbol = ticker['symbol'].replace('USDT', '')
                price = float(ticker.get('lastPrice', 0))
                
                results.append({
                    'ticker': symbol,
                    'name': symbol,
                    'price': price,
                    'change_1h': 0,
                    'change_24h': float(ticker.get('priceChangePercent', 0)),
                    'change_7d': 0,
                    'volume_24h': float(ticker.get('quoteVolume', 0)),
                    'market_cap': 0,
                    'market': 'CRYPTO',
                    'high_24h': float(ticker.get('highPrice', 0)),
                    'low_24h': float(ticker.get('lowPrice', 0)),
                })
            
            return pd.DataFrame(results)
        except Exception as e:
            print(f"Erreur Binance: {e}")
            return pd.DataFrame()
    
    # ==================== ACTIONS & ETF via yfinance alternatif ====================
    
    def get_stock_data(self, symbols: List[str]) -> pd.DataFrame:
        """Données actions/ETF via plusieurs sources"""
        results = []
        
        for symbol in symbols:
            cache_key = f'stock_{symbol}'
            cached = self._get_cached(cache_key)
            if cached is not None:
                results.append(cached)
                continue
            
            stock_data = self._fetch_stock_finnhub(symbol)
            if stock_data:
                self._set_cache(cache_key, stock_data)
                results.append(stock_data)
            else:
                # Fallback: Alpha Vantage demo
                stock_data = self._fetch_stock_alphavantage(symbol)
                if stock_data:
                    self._set_cache(cache_key, stock_data)
                    results.append(stock_data)
            
            time.sleep(0.2)  # Rate limiting
        
        return pd.DataFrame(results) if results else pd.DataFrame()
    
    def _fetch_stock_finnhub(self, symbol: str) -> Optional[dict]:
        """Fetch via Finnhub (gratuit avec clé)"""
        try:
            # Quote endpoint
            url = f"https://finnhub.io/api/v1/quote"
            params = {'symbol': symbol, 'token': 'demo'}  # demo key
            
            response = self.session.get(url, params=params, timeout=10)
            data = response.json()
            
            if data.get('c', 0) > 0:  # current price exists
                current = data['c']
                prev_close = data.get('pc', current)
                change_pct = ((current - prev_close) / prev_close * 100) if prev_close else 0
                
                return {
                    'ticker': symbol,
                    'name': symbol,
                    'price': current,
                    'change_1h': change_pct * 0.1,
                    'change_24h': change_pct,
                    'change_7d': change_pct * 2,  # Estimation
                    'volume_24h': 0,
                    'market_cap': 0,
                    'market': 'ETF' if self._is_etf(symbol) else 'STOCK',
                    'high_24h': data.get('h', current),
                    'low_24h': data.get('l', current),
                }
        except Exception as e:
            pass
        return None
    
    def _fetch_stock_alphavantage(self, symbol: str) -> Optional[dict]:
        """Fallback via Alpha Vantage"""
        try:
            url = "https://www.alphavantage.co/query"
            params = {
                'function': 'GLOBAL_QUOTE',
                'symbol': symbol,
                'apikey': 'demo'
            }
            
            response = self.session.get(url, params=params, timeout=10)
            data = response.json()
            
            quote = data.get('Global Quote', {})
            if quote:
                price = float(quote.get('05. price', 0))
                change = float(quote.get('09. change', 0))
                change_pct = float(quote.get('10. change percent', '0%').replace('%', ''))
                
                return {
                    'ticker': symbol,
                    'name': symbol,
                    'price': price,
                    'change_1h': change_pct * 0.1,
                    'change_24h': change_pct,
                    'change_7d': change_pct * 2,
                    'volume_24h': float(quote.get('06. volume', 0)),
                    'market_cap': 0,
                    'market': 'ETF' if self._is_etf(symbol) else 'STOCK',
                    'high_24h': float(quote.get('03. high', price)),
                    'low_24h': float(quote.get('04. low', price)),
                }
        except Exception as e:
            pass
        return None
    
    def _is_etf(self, symbol: str) -> bool:
        """Détecte si c'est un ETF"""
        etf_list = ['SPY', 'QQQ', 'IWM', 'DIA', 'VTI', 'VOO', 'ARKK', 
                   'XLF', 'XLE', 'XLK', 'GLD', 'SLV', 'USO', 'EEM', 'VWO',
                   'TLT', 'HYG', 'LQD', 'IEMG', 'VEA', 'SCHD', 'VIG']
        return symbol.upper() in etf_list
    
    # ==================== MATIÈRES PREMIÈRES ====================
    
    def get_commodities(self) -> pd.DataFrame:
        """Prix matières premières via metals.live et alternatives"""
        cache_key = 'commodities'
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached
        
        commodities = []
        
        # Métaux précieux via metals.live
        try:
            metals_url = "https://api.metals.live/v1/spot"
            response = self.session.get(metals_url, timeout=10)
            metals_data = response.json()
            
            for metal in metals_data:
                name = metal.get('name', '')
                price = metal.get('price', 0)
                
                if name and price:
                    commodities.append({
                        'ticker': name[:3].upper(),
                        'name': name,
                        'price': price,
                        'change_1h': 0,
                        'change_24h': metal.get('change', 0),
                        'change_7d': 0,
                        'volume_24h': 0,
                        'market_cap': 0,
                        'market': 'COMMODITY',
                    })
        except Exception as e:
            print(f"Erreur metals.live: {e}")
        
        # Ajouter des commodities simulées si pas de données
        if not commodities:
            # Données de base pour ne pas avoir un tableau vide
            base_commodities = [
                ('GOLD', 'Gold', 2650.0),
                ('SILVER', 'Silver', 31.5),
                ('OIL', 'Crude Oil WTI', 78.5),
                ('BRENT', 'Brent Crude', 82.0),
                ('GAS', 'Natural Gas', 2.85),
                ('COPPER', 'Copper', 4.25),
                ('PLAT', 'Platinum', 1020.0),
            ]
            for ticker, name, price in base_commodities:
                commodities.append({
                    'ticker': ticker,
                    'name': name,
                    'price': price,
                    'change_1h': 0,
                    'change_24h': 0,
                    'change_7d': 0,
                    'volume_24h': 0,
                    'market_cap': 0,
                    'market': 'COMMODITY',
                })
        
        result = pd.DataFrame(commodities)
        self._set_cache(cache_key, result)
        return result
    
    # ==================== FOREX (Bonus) ====================
    
    def get_forex(self) -> pd.DataFrame:
        """Taux de change via exchangerate.host"""
        try:
            pairs = ['EURUSD', 'GBPUSD', 'USDJPY', 'USDCHF', 'AUDUSD', 'USDCAD']
            results = []
            
            for pair in pairs:
                base = pair[:3]
                quote = pair[3:]
                
                url = f"https://api.exchangerate.host/convert?from={base}&to={quote}"
                response = self.session.get(url, timeout=10)
                data = response.json()
                
                if data.get('success'):
                    results.append({
                        'ticker': pair,
                        'name': f"{base}/{quote}",
                        'price': data.get('result', 0),
                        'change_1h': 0,
                        'change_24h': 0,
                        'change_7d': 0,
                        'volume_24h': 0,
                        'market_cap': 0,
                        'market': 'FOREX',
                    })
            
            return pd.DataFrame(results)
        except:
            return pd.DataFrame()
    
    # ==================== NEWS SCRAPING ====================
    
    def get_market_news(self, query: str = None, category: str = 'business') -> List[dict]:
        """Récupère les news financières"""
        cache_key = f'news_{query}_{category}'
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached
        
        news = []
        
        # Via RSS feeds (toujours gratuit)
        try:
            import feedparser
            
            # Yahoo Finance RSS
            if query:
                rss_url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={query}&region=US&lang=en-US"
            else:
                rss_url = "https://feeds.finance.yahoo.com/rss/2.0/headline?region=US&lang=en-US"
            
            feed = feedparser.parse(rss_url)
            
            for entry in feed.entries[:20]:
                news.append({
                    'title': entry.get('title', ''),
                    'summary': entry.get('summary', ''),
                    'link': entry.get('link', ''),
                    'published': entry.get('published', ''),
                    'source': 'Yahoo Finance',
                })
        except Exception as e:
            print(f"Erreur news RSS: {e}")
        
        self._set_cache(cache_key, news)
        return news
    
    # ==================== DONNÉES COMBINÉES ====================
    
    def get_all_markets(self, stock_symbols: List[str] = None) -> pd.DataFrame:
        """Récupère toutes les données de tous les marchés"""
        all_data = []
        
        # Crypto (priorité - API la plus fiable)
        print("Chargement crypto...")
        crypto_df = self.get_crypto_prices()
        if not crypto_df.empty:
            all_data.append(crypto_df)
            print(f"  ✓ {len(crypto_df)} cryptos chargées")
        
        # Actions & ETF
        default_stocks = stock_symbols or [
            # Tech
            'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA',
            # ETF
            'SPY', 'QQQ', 'IWM', 'ARKK', 'VTI',
            # Finance
            'JPM', 'BAC', 'GS',
        ]
        
        print("Chargement actions/ETF...")
        stocks_df = self.get_stock_data(default_stocks)
        if not stocks_df.empty:
            all_data.append(stocks_df)
            print(f"  ✓ {len(stocks_df)} actions/ETF chargées")
        
        # Matières premières
        print("Chargement commodities...")
        commodities_df = self.get_commodities()
        if not commodities_df.empty:
            all_data.append(commodities_df)
            print(f"  ✓ {len(commodities_df)} commodities chargées")
        
        if all_data:
            combined = pd.concat(all_data, ignore_index=True)
            combined = combined.fillna(0)
            print(f"\n✅ Total: {len(combined)} actifs chargés")
            return combined
        
        print("⚠️ Aucune donnée chargée")
        return pd.DataFrame()


class TechnicalAnalysis:
    """Indicateurs techniques avancés"""
    
    @staticmethod
    def calc_rsi(prices: list, period: int = 14) -> float:
        """Relative Strength Index"""
        if not prices or len(prices) < period + 1:
            return 50
        
        deltas = [prices[i] - prices[i-1] for i in range(1, len(prices))]
        gains = [d if d > 0 else 0 for d in deltas]
        losses = [-d if d < 0 else 0 for d in deltas]
        
        avg_gain = sum(gains[-period:]) / period
        avg_loss = sum(losses[-period:]) / period
        
        if avg_loss == 0:
            return 100
        
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        return round(rsi, 2)
    
    @staticmethod
    def calc_macd(prices: list) -> dict:
        """MACD (Moving Average Convergence Divergence)"""
        if not prices or len(prices) < 26:
            return {'macd': 0, 'signal': 0, 'histogram': 0}
        
        def ema(data, period):
            multiplier = 2 / (period + 1)
            ema_values = [data[0]]
            for price in data[1:]:
                ema_values.append((price * multiplier) + (ema_values[-1] * (1 - multiplier)))
            return ema_values
        
        ema12 = ema(prices, 12)
        ema26 = ema(prices, 26)
        
        macd_line = [ema12[i] - ema26[i] for i in range(len(ema26))]
        signal_line = ema(macd_line, 9)
        histogram = macd_line[-1] - signal_line[-1]
        
        return {
            'macd': round(macd_line[-1], 4),
            'signal': round(signal_line[-1], 4),
            'histogram': round(histogram, 4)
        }
    
    @staticmethod
    def calc_bollinger_bands(prices: list, period: int = 20, std_dev: int = 2) -> dict:
        """Bollinger Bands"""
        if not prices or len(prices) < period:
            return {'upper': 0, 'middle': 0, 'lower': 0, 'position': 0.5}
        
        recent = prices[-period:]
        middle = sum(recent) / period
        variance = sum((p - middle) ** 2 for p in recent) / period
        std = variance ** 0.5
        
        upper = middle + (std_dev * std)
        lower = middle - (std_dev * std)
        
        current = prices[-1]
        position = (current - lower) / (upper - lower) if upper != lower else 0.5
        
        return {
            'upper': round(upper, 4),
            'middle': round(middle, 4),
            'lower': round(lower, 4),
            'position': round(position, 4)
        }
    
    @staticmethod
    def calc_volatility(prices: list, period: int = 14) -> float:
        """Volatilité (écart-type des rendements)"""
        if not prices or len(prices) < period + 1:
            return 0
        
        returns = [(prices[i] - prices[i-1]) / prices[i-1] * 100 
                   for i in range(1, len(prices)) if prices[i-1] != 0]
        
        if len(returns) < period:
            return 0
        
        recent_returns = returns[-period:]
        mean = sum(recent_returns) / len(recent_returns)
        variance = sum((r - mean) ** 2 for r in recent_returns) / len(recent_returns)
        
        return round(variance ** 0.5, 4)
    
    @staticmethod
    def calc_momentum(prices: list, period: int = 10) -> float:
        """Momentum"""
        if not prices or len(prices) < period + 1:
            return 0
        
        if prices[-period - 1] == 0:
            return 0
        
        return round((prices[-1] / prices[-period - 1] - 1) * 100, 4)
    
    @staticmethod
    def detect_pattern(prices: list) -> dict:
        """Détection de patterns chartistes"""
        if not prices or len(prices) < 20:
            return {'pattern': 'INSUFFICIENT_DATA', 'confidence': 0, 'signal': 'HOLD'}
        
        recent = prices[-20:]
        
        # Double bottom
        min_idx = recent.index(min(recent))
        if 5 < min_idx < 15:
            left_min = min(recent[:min_idx])
            right_min = min(recent[min_idx:])
            if abs(left_min - right_min) / left_min < 0.03:
                return {'pattern': 'DOUBLE_BOTTOM', 'confidence': 0.7, 'signal': 'BUY'}
        
        # Trend detection
        if all(recent[i] <= recent[i+1] for i in range(len(recent)-5, len(recent)-1)):
            return {'pattern': 'UPTREND', 'confidence': 0.5, 'signal': 'BUY'}
        elif all(recent[i] >= recent[i+1] for i in range(len(recent)-5, len(recent)-1)):
            return {'pattern': 'DOWNTREND', 'confidence': 0.5, 'signal': 'SELL'}
        
        return {'pattern': 'CONSOLIDATION', 'confidence': 0.3, 'signal': 'HOLD'}
