"""
📊 ADVANCED INDICATORS v1.0 - VWAP, OBV, Ichimoku
Indicateurs techniques avancés pour l'analyse de marché

🔧 INDICATEURS IMPLÉMENTÉS:
- VWAP (Volume Weighted Average Price)
- OBV (On Balance Volume)
- Ichimoku Cloud (Tenkan, Kijun, Senkou A/B, Chikou)
- Williams %R
- Stochastic Oscillator
- ADX (Average Directional Index)
- CCI (Commodity Channel Index)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime


@dataclass
class IchimokuCloud:
    """Composants du nuage Ichimoku"""
    tenkan_sen: float      # Ligne de conversion (9 périodes)
    kijun_sen: float       # Ligne de base (26 périodes)
    senkou_span_a: float   # Leading Span A
    senkou_span_b: float   # Leading Span B
    chikou_span: float     # Lagging Span
    cloud_color: str       # 'bullish' ou 'bearish'
    signal: str            # Signal Ichimoku


@dataclass
class IndicatorSignals:
    """Signaux agrégés de tous les indicateurs"""
    vwap_signal: str           # 'ABOVE', 'BELOW', 'AT'
    vwap_distance: float       # Distance en % par rapport au VWAP
    obv_trend: str             # 'BULLISH', 'BEARISH', 'NEUTRAL'
    obv_divergence: bool       # Divergence prix/OBV
    ichimoku: IchimokuCloud
    williams_r: float          # Williams %R
    stochastic_k: float        # Stochastic %K
    stochastic_d: float        # Stochastic %D
    adx: float                 # ADX
    adx_trend: str             # 'STRONG', 'WEAK', 'NONE'
    cci: float                 # CCI
    overall_signal: str        # Signal global
    overall_score: float       # Score -100 à +100


class AdvancedIndicators:
    """
    📊 Calcul des indicateurs techniques avancés
    """
    
    def __init__(self):
        self.history = {}  # Historique par ticker
        
    def calculate_vwap(self, high: List[float], low: List[float], 
                       close: List[float], volume: List[float]) -> Tuple[float, float]:
        """
        📈 VWAP - Volume Weighted Average Price
        
        VWAP = Σ(Prix Typique × Volume) / Σ(Volume)
        Prix Typique = (High + Low + Close) / 3
        
        Returns: (vwap, distance_pct)
        """
        if not high or len(high) < 2:
            return 0.0, 0.0
        
        high = np.array(high, dtype=float)
        low = np.array(low, dtype=float)
        close = np.array(close, dtype=float)
        volume = np.array(volume, dtype=float)
        
        # Nettoyer NaN et zéros
        mask = ~(np.isnan(high) | np.isnan(low) | np.isnan(close) | 
                 np.isnan(volume) | (volume == 0))
        
        if not np.any(mask):
            return close[-1] if len(close) > 0 else 0.0, 0.0
        
        high = high[mask]
        low = low[mask]
        close = close[mask]
        volume = volume[mask]
        
        # Prix typique
        typical_price = (high + low + close) / 3
        
        # VWAP cumulatif
        cumulative_tp_vol = np.cumsum(typical_price * volume)
        cumulative_vol = np.cumsum(volume)
        
        vwap = cumulative_tp_vol[-1] / cumulative_vol[-1] if cumulative_vol[-1] > 0 else close[-1]
        
        # Distance en % du prix actuel par rapport au VWAP
        current_price = close[-1]
        distance_pct = ((current_price - vwap) / vwap) * 100 if vwap > 0 else 0
        
        return float(vwap), float(distance_pct)
    
    def calculate_obv(self, close: List[float], volume: List[float]) -> Tuple[float, str, bool]:
        """
        📊 OBV - On Balance Volume
        
        Si Close > Close précédent: OBV += Volume
        Si Close < Close précédent: OBV -= Volume
        Si Close = Close précédent: OBV inchangé
        
        Returns: (obv_current, trend, divergence)
        """
        if not close or len(close) < 2:
            return 0.0, 'NEUTRAL', False
        
        close = np.array(close, dtype=float)
        volume = np.array(volume, dtype=float)
        
        # Nettoyer
        close = np.where(np.isnan(close), 0, close)
        volume = np.where(np.isnan(volume), 0, volume)
        
        # Calcul OBV
        obv = np.zeros(len(close))
        obv[0] = volume[0]
        
        for i in range(1, len(close)):
            if close[i] > close[i-1]:
                obv[i] = obv[i-1] + volume[i]
            elif close[i] < close[i-1]:
                obv[i] = obv[i-1] - volume[i]
            else:
                obv[i] = obv[i-1]
        
        # Tendance OBV (moyenne mobile 5 vs 20)
        if len(obv) >= 20:
            obv_ma5 = np.mean(obv[-5:])
            obv_ma20 = np.mean(obv[-20:])
            
            if obv_ma5 > obv_ma20 * 1.05:
                trend = 'BULLISH'
            elif obv_ma5 < obv_ma20 * 0.95:
                trend = 'BEARISH'
            else:
                trend = 'NEUTRAL'
        else:
            trend = 'NEUTRAL'
        
        # Détection divergence (prix monte, OBV baisse ou vice versa)
        divergence = False
        if len(close) >= 10 and len(obv) >= 10:
            price_change = close[-1] - close[-10]
            obv_change = obv[-1] - obv[-10]
            
            if (price_change > 0 and obv_change < 0) or (price_change < 0 and obv_change > 0):
                divergence = True
        
        return float(obv[-1]), trend, divergence
    
    def calculate_ichimoku(self, high: List[float], low: List[float], 
                           close: List[float]) -> IchimokuCloud:
        """
        ☁️ ICHIMOKU CLOUD - Système complet
        
        - Tenkan-sen (Conversion): (9-high + 9-low) / 2
        - Kijun-sen (Base): (26-high + 26-low) / 2
        - Senkou Span A: (Tenkan + Kijun) / 2, décalé 26 périodes
        - Senkou Span B: (52-high + 52-low) / 2, décalé 26 périodes
        - Chikou Span: Close décalé -26 périodes
        
        Returns: IchimokuCloud
        """
        if not high or len(high) < 52:
            # Valeurs par défaut si données insuffisantes
            current = close[-1] if close else 0
            return IchimokuCloud(
                tenkan_sen=current,
                kijun_sen=current,
                senkou_span_a=current,
                senkou_span_b=current,
                chikou_span=current,
                cloud_color='neutral',
                signal='NEUTRAL'
            )
        
        high = np.array(high, dtype=float)
        low = np.array(low, dtype=float)
        close = np.array(close, dtype=float)
        
        # Tenkan-sen (9 périodes)
        period_9_high = np.max(high[-9:])
        period_9_low = np.min(low[-9:])
        tenkan_sen = (period_9_high + period_9_low) / 2
        
        # Kijun-sen (26 périodes)
        period_26_high = np.max(high[-26:])
        period_26_low = np.min(low[-26:])
        kijun_sen = (period_26_high + period_26_low) / 2
        
        # Senkou Span A (moyenne Tenkan/Kijun)
        senkou_span_a = (tenkan_sen + kijun_sen) / 2
        
        # Senkou Span B (52 périodes)
        period_52_high = np.max(high[-52:])
        period_52_low = np.min(low[-52:])
        senkou_span_b = (period_52_high + period_52_low) / 2
        
        # Chikou Span (prix actuel)
        chikou_span = close[-1]
        
        # Couleur du nuage
        cloud_color = 'bullish' if senkou_span_a > senkou_span_b else 'bearish'
        
        # Signal Ichimoku
        current_price = close[-1]
        cloud_top = max(senkou_span_a, senkou_span_b)
        cloud_bottom = min(senkou_span_a, senkou_span_b)
        
        if current_price > cloud_top and tenkan_sen > kijun_sen:
            signal = 'STRONG_BUY'
        elif current_price > cloud_top:
            signal = 'BUY'
        elif current_price < cloud_bottom and tenkan_sen < kijun_sen:
            signal = 'STRONG_SELL'
        elif current_price < cloud_bottom:
            signal = 'SELL'
        elif current_price > senkou_span_a:
            signal = 'WEAK_BUY'
        elif current_price < senkou_span_a:
            signal = 'WEAK_SELL'
        else:
            signal = 'NEUTRAL'
        
        return IchimokuCloud(
            tenkan_sen=float(tenkan_sen),
            kijun_sen=float(kijun_sen),
            senkou_span_a=float(senkou_span_a),
            senkou_span_b=float(senkou_span_b),
            chikou_span=float(chikou_span),
            cloud_color=cloud_color,
            signal=signal
        )
    
    def calculate_williams_r(self, high: List[float], low: List[float], 
                             close: List[float], period: int = 14) -> float:
        """
        📉 Williams %R
        
        %R = ((Highest High - Close) / (Highest High - Lowest Low)) × -100
        
        Interprétation:
        - -20 à 0: Suracheté
        - -80 à -100: Survendu
        
        Returns: williams_r (-100 à 0)
        """
        if not high or len(high) < period:
            return -50.0
        
        high = np.array(high[-period:], dtype=float)
        low = np.array(low[-period:], dtype=float)
        close = np.array(close[-period:], dtype=float)
        
        highest_high = np.max(high)
        lowest_low = np.min(low)
        current_close = close[-1]
        
        if highest_high == lowest_low:
            return -50.0
        
        williams_r = ((highest_high - current_close) / (highest_high - lowest_low)) * -100
        
        return float(np.clip(williams_r, -100, 0))
    
    def calculate_stochastic(self, high: List[float], low: List[float], 
                             close: List[float], k_period: int = 14, 
                             d_period: int = 3) -> Tuple[float, float]:
        """
        📊 Stochastic Oscillator
        
        %K = ((Close - Lowest Low) / (Highest High - Lowest Low)) × 100
        %D = SMA(%K, d_period)
        
        Returns: (stochastic_k, stochastic_d)
        """
        if not high or len(high) < k_period:
            return 50.0, 50.0
        
        high = np.array(high, dtype=float)
        low = np.array(low, dtype=float)
        close = np.array(close, dtype=float)
        
        # Calculer %K pour les dernières périodes
        k_values = []
        for i in range(max(0, len(close) - d_period - k_period), len(close)):
            start = max(0, i - k_period + 1)
            period_high = high[start:i+1]
            period_low = low[start:i+1]
            
            if len(period_high) == 0:
                continue
                
            highest_high = np.max(period_high)
            lowest_low = np.min(period_low)
            current_close = close[i]
            
            if highest_high == lowest_low:
                k_values.append(50.0)
            else:
                k = ((current_close - lowest_low) / (highest_high - lowest_low)) * 100
                k_values.append(float(np.clip(k, 0, 100)))
        
        if not k_values:
            return 50.0, 50.0
        
        stochastic_k = k_values[-1]
        stochastic_d = np.mean(k_values[-d_period:]) if len(k_values) >= d_period else k_values[-1]
        
        return float(stochastic_k), float(stochastic_d)
    
    def calculate_adx(self, high: List[float], low: List[float], 
                      close: List[float], period: int = 14) -> Tuple[float, str]:
        """
        📈 ADX - Average Directional Index
        
        Mesure la force de la tendance (pas la direction)
        
        - ADX < 20: Pas de tendance
        - ADX 20-40: Tendance faible
        - ADX 40-60: Tendance forte
        - ADX > 60: Tendance très forte
        
        Returns: (adx, trend_strength)
        """
        if not high or len(high) < period + 1:
            return 25.0, 'WEAK'
        
        high = np.array(high, dtype=float)
        low = np.array(low, dtype=float)
        close = np.array(close, dtype=float)
        
        # True Range
        tr_list = []
        for i in range(1, len(high)):
            tr = max(
                high[i] - low[i],
                abs(high[i] - close[i-1]),
                abs(low[i] - close[i-1])
            )
            tr_list.append(tr)
        
        # +DM et -DM
        plus_dm = []
        minus_dm = []
        for i in range(1, len(high)):
            up_move = high[i] - high[i-1]
            down_move = low[i-1] - low[i]
            
            if up_move > down_move and up_move > 0:
                plus_dm.append(up_move)
            else:
                plus_dm.append(0)
            
            if down_move > up_move and down_move > 0:
                minus_dm.append(down_move)
            else:
                minus_dm.append(0)
        
        if len(tr_list) < period:
            return 25.0, 'WEAK'
        
        # Moyennes lissées
        tr_smooth = np.mean(tr_list[-period:])
        plus_dm_smooth = np.mean(plus_dm[-period:])
        minus_dm_smooth = np.mean(minus_dm[-period:])
        
        if tr_smooth == 0:
            return 25.0, 'WEAK'
        
        # +DI et -DI
        plus_di = (plus_dm_smooth / tr_smooth) * 100
        minus_di = (minus_dm_smooth / tr_smooth) * 100
        
        # ADX
        if plus_di + minus_di == 0:
            dx = 0
        else:
            dx = abs(plus_di - minus_di) / (plus_di + minus_di) * 100
        
        adx = dx  # Simplification (normalement c'est une moyenne lissée)
        
        # Interprétation
        if adx < 20:
            trend = 'NONE'
        elif adx < 40:
            trend = 'WEAK'
        elif adx < 60:
            trend = 'STRONG'
        else:
            trend = 'VERY_STRONG'
        
        return float(np.clip(adx, 0, 100)), trend
    
    def calculate_cci(self, high: List[float], low: List[float], 
                      close: List[float], period: int = 20) -> float:
        """
        📊 CCI - Commodity Channel Index
        
        CCI = (TP - SMA(TP)) / (0.015 × Mean Deviation)
        
        Interprétation:
        - CCI > 100: Suracheté
        - CCI < -100: Survendu
        
        Returns: cci
        """
        if not high or len(high) < period:
            return 0.0
        
        high = np.array(high[-period:], dtype=float)
        low = np.array(low[-period:], dtype=float)
        close = np.array(close[-period:], dtype=float)
        
        # Prix typique
        typical_price = (high + low + close) / 3
        
        # SMA du prix typique
        sma_tp = np.mean(typical_price)
        
        # Mean Deviation
        mean_deviation = np.mean(np.abs(typical_price - sma_tp))
        
        if mean_deviation == 0:
            return 0.0
        
        # CCI
        cci = (typical_price[-1] - sma_tp) / (0.015 * mean_deviation)
        
        return float(np.clip(cci, -300, 300))
    
    def analyze_all(self, market_data: Dict, history: Dict = None) -> IndicatorSignals:
        """
        🔍 Analyse complète avec tous les indicateurs
        
        Args:
            market_data: Données du marché actuel
            history: Historique OHLCV
        
        Returns: IndicatorSignals avec tous les signaux
        """
        # Extraire l'historique ou utiliser des données simulées
        if history and 'high' in history:
            high = history.get('high', [])
            low = history.get('low', [])
            close = history.get('close', [])
            volume = history.get('volume', [])
        else:
            # Créer un historique minimal à partir des données actuelles
            price = market_data.get('price', 100)
            vol = market_data.get('volume_24h', 1000000)
            change = market_data.get('change_24h', 0)
            volatility = market_data.get('volatility', 5)
            
            # Simuler 60 jours d'historique
            np.random.seed(hash(market_data.get('ticker', 'X')) % 2**32)
            n_days = 60
            returns = np.random.normal(0, volatility/100, n_days)
            
            close = [price]
            for r in returns[::-1]:
                close.insert(0, close[0] / (1 + r))
            
            high = [c * (1 + np.random.uniform(0.005, 0.02)) for c in close]
            low = [c * (1 - np.random.uniform(0.005, 0.02)) for c in close]
            volume = [vol * np.random.uniform(0.5, 1.5) for _ in close]
        
        # VWAP
        vwap, vwap_distance = self.calculate_vwap(high, low, close, volume)
        if vwap_distance > 1:
            vwap_signal = 'ABOVE'
        elif vwap_distance < -1:
            vwap_signal = 'BELOW'
        else:
            vwap_signal = 'AT'
        
        # OBV
        obv, obv_trend, obv_divergence = self.calculate_obv(close, volume)
        
        # Ichimoku
        ichimoku = self.calculate_ichimoku(high, low, close)
        
        # Williams %R
        williams_r = self.calculate_williams_r(high, low, close)
        
        # Stochastic
        stoch_k, stoch_d = self.calculate_stochastic(high, low, close)
        
        # ADX
        adx, adx_trend = self.calculate_adx(high, low, close)
        
        # CCI
        cci = self.calculate_cci(high, low, close)
        
        # Score global (-100 à +100)
        score = 0
        
        # VWAP contribution (-20 à +20)
        score += vwap_distance * 2
        
        # OBV contribution (-15 à +15)
        if obv_trend == 'BULLISH':
            score += 15
        elif obv_trend == 'BEARISH':
            score -= 15
        if obv_divergence:
            score -= 10  # Divergence = signal de retournement
        
        # Ichimoku contribution (-25 à +25)
        ichimoku_scores = {
            'STRONG_BUY': 25, 'BUY': 15, 'WEAK_BUY': 5,
            'NEUTRAL': 0,
            'WEAK_SELL': -5, 'SELL': -15, 'STRONG_SELL': -25
        }
        score += ichimoku_scores.get(ichimoku.signal, 0)
        
        # Williams %R contribution (-15 à +15)
        if williams_r > -20:  # Suracheté
            score -= 15
        elif williams_r < -80:  # Survendu
            score += 15
        
        # Stochastic contribution (-10 à +10)
        if stoch_k > 80 and stoch_k < stoch_d:  # Suracheté + croisement baissier
            score -= 10
        elif stoch_k < 20 and stoch_k > stoch_d:  # Survendu + croisement haussier
            score += 10
        
        # CCI contribution (-15 à +15)
        if cci > 100:
            score -= 10
        elif cci < -100:
            score += 10
        
        # Signal global
        score = np.clip(score, -100, 100)
        
        if score >= 40:
            overall_signal = 'STRONG_BUY'
        elif score >= 15:
            overall_signal = 'BUY'
        elif score <= -40:
            overall_signal = 'STRONG_SELL'
        elif score <= -15:
            overall_signal = 'SELL'
        else:
            overall_signal = 'HOLD'
        
        return IndicatorSignals(
            vwap_signal=vwap_signal,
            vwap_distance=vwap_distance,
            obv_trend=obv_trend,
            obv_divergence=obv_divergence,
            ichimoku=ichimoku,
            williams_r=williams_r,
            stochastic_k=stoch_k,
            stochastic_d=stoch_d,
            adx=adx,
            adx_trend=adx_trend,
            cci=cci,
            overall_signal=overall_signal,
            overall_score=float(score)
        )
    
    def get_feature_vector(self, signals: IndicatorSignals) -> List[float]:
        """
        Convertit les signaux en vecteur de features pour le ML
        
        Returns: Liste de 10 features normalisées
        """
        return [
            signals.vwap_distance / 10,  # -10 à +10
            1.0 if signals.obv_trend == 'BULLISH' else (-1.0 if signals.obv_trend == 'BEARISH' else 0.0),
            1.0 if signals.obv_divergence else 0.0,
            signals.ichimoku.tenkan_sen / signals.ichimoku.kijun_sen if signals.ichimoku.kijun_sen > 0 else 1.0,
            (signals.williams_r + 50) / 50,  # 0 à 2
            signals.stochastic_k / 100,
            signals.stochastic_d / 100,
            signals.adx / 100,
            signals.cci / 200,  # -1.5 à +1.5
            signals.overall_score / 100
        ]


# Test si exécuté directement
if __name__ == "__main__":
    print("📊 Test Advanced Indicators v1.0")
    print("=" * 50)
    
    indicators = AdvancedIndicators()
    
    # Test avec données simulées
    test_data = {
        'ticker': 'AAPL',
        'price': 178.50,
        'volume_24h': 50000000,
        'change_24h': 2.5,
        'volatility': 4.5
    }
    
    signals = indicators.analyze_all(test_data)
    
    print(f"\n📈 Résultats pour AAPL:")
    print(f"   VWAP: {signals.vwap_signal} ({signals.vwap_distance:+.2f}%)")
    print(f"   OBV: {signals.obv_trend} (divergence: {signals.obv_divergence})")
    print(f"   Ichimoku: {signals.ichimoku.signal} (cloud: {signals.ichimoku.cloud_color})")
    print(f"   Williams %R: {signals.williams_r:.1f}")
    print(f"   Stochastic: K={signals.stochastic_k:.1f}, D={signals.stochastic_d:.1f}")
    print(f"   ADX: {signals.adx:.1f} ({signals.adx_trend})")
    print(f"   CCI: {signals.cci:.1f}")
    print(f"\n🎯 Signal global: {signals.overall_signal}")
    print(f"📊 Score: {signals.overall_score:+.1f}")
    
    print("\n✅ Test terminé!")
