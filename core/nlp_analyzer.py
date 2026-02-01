"""
🧠 NLP NEWS ANALYZER v1.0 - Analyse de Sentiment Avancée
Analyse NLP des news financières avec VADER et dictionnaire spécialisé

📊 FONCTIONNALITÉS:
- VADER Sentiment (adapté finance)
- Dictionnaire financier multilingue
- Détection d'événements
- Score de fiabilité des sources
- Agrégation temporelle
"""

import re
import math
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import defaultdict
import json


@dataclass
class SentimentResult:
    """Résultat de l'analyse de sentiment"""
    score: float           # -1 à +1
    magnitude: float       # Force du sentiment
    label: str             # POSITIVE, NEGATIVE, NEUTRAL
    confidence: float      # 0 à 1
    positive_words: List[str]
    negative_words: List[str]
    key_phrases: List[str]


@dataclass
class NewsEvent:
    """Événement détecté dans les news"""
    event_type: str        # EARNINGS, FDA, MERGER, etc.
    importance: str        # HIGH, MEDIUM, LOW
    sentiment_impact: float  # Impact sur le sentiment
    keywords: List[str]


@dataclass
class NewsAnalysis:
    """Analyse complète d'une news"""
    title: str
    source: str
    timestamp: datetime
    ticker: str
    sentiment: SentimentResult
    events: List[NewsEvent]
    source_reliability: float
    overall_score: float


class VADERFinance:
    """
    Analyseur de sentiment VADER adapté à la finance
    
    VADER = Valence Aware Dictionary and sEntiment Reasoner
    Version modifiée pour le contexte financier
    """
    
    def __init__(self):
        # Dictionnaire de base VADER + extensions finance
        self.lexicon = self._build_financial_lexicon()
        
        # Modificateurs
        self.booster_dict = {
            'absolutely': 0.293, 'amazingly': 0.293, 'awfully': 0.293,
            'completely': 0.293, 'considerably': 0.293, 'decidedly': 0.293,
            'deeply': 0.293, 'enormously': 0.293, 'entirely': 0.293,
            'especially': 0.293, 'exceptionally': 0.293, 'extremely': 0.293,
            'fabulously': 0.293, 'fantastically': 0.293, 'greatly': 0.293,
            'highly': 0.293, 'hugely': 0.293, 'incredibly': 0.293,
            'intensely': 0.293, 'largely': 0.293, 'majorly': 0.293,
            'massively': 0.293, 'particularly': 0.293, 'purely': 0.293,
            'quite': 0.293, 'really': 0.293, 'remarkably': 0.293,
            'significantly': 0.293, 'substantially': 0.293, 'thoroughly': 0.293,
            'totally': 0.293, 'tremendously': 0.293, 'truly': 0.293,
            'unbelievably': 0.293, 'unusually': 0.293, 'utterly': 0.293,
            'very': 0.293,
            # Diminueurs
            'almost': -0.293, 'barely': -0.293, 'hardly': -0.293,
            'just enough': -0.293, 'kind of': -0.293, 'less': -0.293,
            'little': -0.293, 'marginally': -0.293, 'occasionally': -0.293,
            'partly': -0.293, 'scarcely': -0.293, 'slightly': -0.293,
            'somewhat': -0.293, 'sort of': -0.293
        }
        
        # Négateurs
        self.negations = {
            'no', 'not', 'never', "n't", 'none', 'nobody', 'nothing',
            'neither', 'nowhere', 'hardly', 'scarcely', 'barely',
            'doesn\'t', 'isn\'t', 'wasn\'t', 'shouldn\'t', 'wouldn\'t',
            'couldn\'t', 'won\'t', 'can\'t', 'don\'t', 'didn\'t',
            'without', 'despite', 'although', 'however'
        }
        
        # Ponctuation de sentiment
        self.punctuation_amplifier = 0.292
    
    def _build_financial_lexicon(self) -> Dict[str, float]:
        """Construit le lexique financier étendu"""
        lexicon = {}
        
        # TRÈS POSITIF (+3 à +4)
        very_positive = [
            'surge', 'soar', 'skyrocket', 'explode', 'breakthrough', 'rally',
            'boom', 'moonshot', 'outperform', 'beat', 'exceed', 'crush',
            'smash', 'record', 'all-time high', 'ath', 'bullish', 'rocket',
            'parabolic', 'exponential', 'tremendous', 'outstanding',
            'exceptional', 'remarkable', 'extraordinary', 'phenomenal',
            'spectacular', 'stellar', 'massive gain', 'huge profit',
            'fda approval', 'approved', 'partnership', 'acquisition',
            'merger', 'buyback', 'dividend increase', 'upgrade',
            'institutional buying', 'short squeeze', 'breakout',
            'golden cross', 'turnaround', 'recovery', 'rebound'
        ]
        for word in very_positive:
            lexicon[word] = 3.5
        
        # POSITIF (+1.5 à +3)
        positive = [
            'rise', 'gain', 'growth', 'profit', 'positive', 'up',
            'increase', 'improve', 'advance', 'climb', 'recover',
            'strong', 'optimistic', 'opportunity', 'momentum', 'buy',
            'accumulate', 'bullish', 'uptrend', 'higher', 'better',
            'success', 'win', 'achieved', 'milestone', 'innovation',
            'expansion', 'growing', 'solid', 'healthy', 'stable',
            'confident', 'promising', 'potential', 'upside', 'value',
            'undervalued', 'attractive', 'cheap', 'discount', 'bargain',
            'support', 'strength', 'resilient', 'robust', 'steady'
        ]
        for word in positive:
            lexicon[word] = 2.0
        
        # LÉGÈREMENT POSITIF (+0.5 à +1.5)
        slight_positive = [
            'hold', 'stable', 'steady', 'maintained', 'flat',
            'unchanged', 'neutral', 'mixed', 'modest', 'moderate',
            'normal', 'typical', 'expected', 'inline', 'met'
        ]
        for word in slight_positive:
            lexicon[word] = 0.8
        
        # TRÈS NÉGATIF (-3 à -4)
        very_negative = [
            'crash', 'plunge', 'collapse', 'tank', 'dump', 'bearish',
            'crisis', 'disaster', 'catastrophe', 'bankrupt', 'fraud',
            'scandal', 'investigation', 'lawsuit', 'default', 'fail',
            'failure', 'delisting', 'halt', 'suspended', 'warning',
            'recall', 'layoff', 'layoffs', 'shutdown', 'closing',
            'terminated', 'rejected', 'denied', 'breach', 'hack',
            'death cross', 'capitulation', 'bloodbath', 'massacre',
            'carnage', 'meltdown', 'freefall', 'implosion', 'bust'
        ]
        for word in very_negative:
            lexicon[word] = -3.5
        
        # NÉGATIF (-1.5 à -3)
        negative = [
            'fall', 'drop', 'decline', 'loss', 'negative', 'down',
            'decrease', 'weak', 'miss', 'below', 'disappoint',
            'concern', 'risk', 'uncertainty', 'volatile', 'sell',
            'downgrade', 'fear', 'correction', 'pullback', 'dip',
            'lower', 'worse', 'poor', 'bad', 'problem', 'issue',
            'trouble', 'challenge', 'difficult', 'struggle', 'pressure',
            'headwind', 'resistance', 'overvalued', 'expensive', 'bubble',
            'slowdown', 'recession', 'inflation', 'stagflation'
        ]
        for word in negative:
            lexicon[word] = -2.0
        
        # LÉGÈREMENT NÉGATIF (-0.5 à -1.5)
        slight_negative = [
            'cautious', 'careful', 'uncertain', 'unclear', 'unsure',
            'hesitant', 'wait', 'pause', 'delayed', 'postponed',
            'revised down', 'lowered', 'reduced', 'cut'
        ]
        for word in slight_negative:
            lexicon[word] = -0.8
        
        return lexicon
    
    def _preprocess(self, text: str) -> List[str]:
        """Prétraitement du texte"""
        # Minuscules
        text = text.lower()
        
        # Garder les contractions importantes
        text = re.sub(r"won't", "will not", text)
        text = re.sub(r"can't", "cannot", text)
        text = re.sub(r"n't", " not", text)
        
        # Nettoyer
        text = re.sub(r'[^\w\s\'-]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        
        return text.split()
    
    def analyze(self, text: str) -> SentimentResult:
        """Analyse le sentiment d'un texte"""
        if not text:
            return SentimentResult(
                score=0, magnitude=0, label='NEUTRAL',
                confidence=0, positive_words=[], negative_words=[], key_phrases=[]
            )
        
        words = self._preprocess(text)
        
        sentiments = []
        positive_words = []
        negative_words = []
        
        for i, word in enumerate(words):
            # Vérifier le lexique
            if word in self.lexicon:
                valence = self.lexicon[word]
                
                # Vérifier les modificateurs (mots précédents)
                if i > 0:
                    prev_word = words[i-1]
                    
                    # Négation
                    if prev_word in self.negations:
                        valence *= -0.74
                    
                    # Booster
                    if prev_word in self.booster_dict:
                        if valence > 0:
                            valence += self.booster_dict[prev_word]
                        else:
                            valence -= self.booster_dict[prev_word]
                
                sentiments.append(valence)
                
                if valence > 0:
                    positive_words.append(word)
                elif valence < 0:
                    negative_words.append(word)
        
        if not sentiments:
            return SentimentResult(
                score=0, magnitude=0, label='NEUTRAL',
                confidence=0.3, positive_words=[], negative_words=[], key_phrases=[]
            )
        
        # Calcul du score
        sum_s = sum(sentiments)
        
        # Normalisation avec fonction tangente hyperbolique
        compound = sum_s / math.sqrt((sum_s * sum_s) + 15)
        
        # Magnitude
        magnitude = sum(abs(s) for s in sentiments) / len(sentiments)
        
        # Label
        if compound >= 0.05:
            label = 'POSITIVE'
        elif compound <= -0.05:
            label = 'NEGATIVE'
        else:
            label = 'NEUTRAL'
        
        # Confiance basée sur la couverture lexicale
        coverage = len(sentiments) / len(words) if words else 0
        confidence = min(1.0, coverage * 2 + 0.3)
        
        # Phrases clés (mots avec fort sentiment)
        key_phrases = []
        for word in positive_words + negative_words:
            if word in self.lexicon and abs(self.lexicon[word]) >= 2.5:
                key_phrases.append(word)
        
        return SentimentResult(
            score=round(compound, 4),
            magnitude=round(magnitude, 4),
            label=label,
            confidence=round(confidence, 4),
            positive_words=list(set(positive_words)),
            negative_words=list(set(negative_words)),
            key_phrases=list(set(key_phrases))[:5]
        )


class EventDetector:
    """Détecte les événements importants dans les news"""
    
    def __init__(self):
        self.event_patterns = {
            'EARNINGS': {
                'keywords': ['earnings', 'revenue', 'eps', 'quarterly', 'results', 
                            'beat', 'miss', 'guidance', 'forecast', 'q1', 'q2', 'q3', 'q4'],
                'importance': 'HIGH',
                'base_impact': 0.3
            },
            'FDA': {
                'keywords': ['fda', 'approval', 'approved', 'drug', 'trial', 
                            'clinical', 'phase', 'rejected', 'clearance'],
                'importance': 'HIGH',
                'base_impact': 0.4
            },
            'MERGER': {
                'keywords': ['merger', 'acquisition', 'acquire', 'acquired', 'buyout',
                            'takeover', 'deal', 'bid', 'offer', 'combine'],
                'importance': 'HIGH',
                'base_impact': 0.35
            },
            'PARTNERSHIP': {
                'keywords': ['partnership', 'partner', 'collaborate', 'collaboration',
                            'agreement', 'contract', 'deal', 'alliance'],
                'importance': 'MEDIUM',
                'base_impact': 0.2
            },
            'LAYOFF': {
                'keywords': ['layoff', 'layoffs', 'job cuts', 'workforce reduction',
                            'restructuring', 'downsizing', 'fire', 'fired', 'terminate'],
                'importance': 'MEDIUM',
                'base_impact': -0.25
            },
            'LEGAL': {
                'keywords': ['lawsuit', 'sue', 'sued', 'legal', 'court', 'settlement',
                            'investigation', 'probe', 'subpoena', 'sec', 'doj'],
                'importance': 'HIGH',
                'base_impact': -0.3
            },
            'DIVIDEND': {
                'keywords': ['dividend', 'payout', 'yield', 'distribution', 'special dividend'],
                'importance': 'MEDIUM',
                'base_impact': 0.15
            },
            'SPLIT': {
                'keywords': ['stock split', 'split', 'reverse split'],
                'importance': 'MEDIUM',
                'base_impact': 0.1
            },
            'ANALYST': {
                'keywords': ['upgrade', 'downgrade', 'rating', 'target', 'price target',
                            'analyst', 'buy rating', 'sell rating', 'hold rating'],
                'importance': 'MEDIUM',
                'base_impact': 0.2
            },
            'CRYPTO': {
                'keywords': ['bitcoin', 'ethereum', 'crypto', 'blockchain', 'mining',
                            'halving', 'etf approval', 'regulation', 'ban'],
                'importance': 'MEDIUM',
                'base_impact': 0.2
            },
            'MACRO': {
                'keywords': ['fed', 'interest rate', 'inflation', 'cpi', 'gdp',
                            'unemployment', 'recession', 'stimulus', 'tapering'],
                'importance': 'HIGH',
                'base_impact': 0.25
            }
        }
    
    def detect(self, text: str) -> List[NewsEvent]:
        """Détecte les événements dans un texte"""
        if not text:
            return []
        
        text_lower = text.lower()
        events = []
        
        for event_type, config in self.event_patterns.items():
            matches = []
            for keyword in config['keywords']:
                if keyword in text_lower:
                    matches.append(keyword)
            
            if matches:
                # Ajuster l'impact basé sur les mots contextuels
                impact = config['base_impact']
                
                # Mots négatifs réduisent l'impact positif
                negative_context = ['fail', 'reject', 'miss', 'decline', 'loss']
                if any(neg in text_lower for neg in negative_context):
                    impact *= -1 if impact > 0 else 1
                
                events.append(NewsEvent(
                    event_type=event_type,
                    importance=config['importance'],
                    sentiment_impact=impact,
                    keywords=matches[:3]
                ))
        
        return events


class NLPNewsAnalyzer:
    """
    🧠 Analyseur NLP complet pour les news financières
    """
    
    def __init__(self):
        self.vader = VADERFinance()
        self.event_detector = EventDetector()
        
        # Fiabilité des sources
        self.source_reliability = {
            # Très fiable (0.9+)
            'reuters': 0.95, 'bloomberg': 0.95, 'wsj': 0.93,
            'financial times': 0.93, 'cnbc': 0.90, 'yahoo finance': 0.88,
            
            # Fiable (0.7-0.9)
            'marketwatch': 0.85, 'seeking alpha': 0.80, 'benzinga': 0.78,
            'investing.com': 0.78, 'barrons': 0.88, 'motley fool': 0.75,
            
            # Modéré (0.5-0.7)
            'google news': 0.65, 'cryptopanic': 0.60, 'coindesk': 0.72,
            'cointelegraph': 0.68,
            
            # Par défaut
            'default': 0.50
        }
        
        self.cache = {}
        self.cache_ttl = 300  # 5 minutes
    
    def get_source_reliability(self, source: str) -> float:
        """Retourne la fiabilité d'une source"""
        source_lower = source.lower()
        
        for key, reliability in self.source_reliability.items():
            if key in source_lower:
                return reliability
        
        return self.source_reliability['default']
    
    def analyze_news(self, title: str, summary: str = '', source: str = '',
                     ticker: str = '', timestamp: datetime = None) -> NewsAnalysis:
        """
        Analyse une news complète
        
        Args:
            title: Titre de la news
            summary: Résumé (optionnel)
            source: Source de la news
            ticker: Ticker concerné
            timestamp: Date de la news
        
        Returns: NewsAnalysis
        """
        # Combiner titre et résumé
        full_text = f"{title} {summary}".strip()
        
        # Analyse de sentiment
        sentiment = self.vader.analyze(full_text)
        
        # Détection d'événements
        events = self.event_detector.detect(full_text)
        
        # Fiabilité de la source
        reliability = self.get_source_reliability(source)
        
        # Score global
        # Combiner sentiment + événements + fiabilité
        event_impact = sum(e.sentiment_impact for e in events)
        
        overall_score = (
            sentiment.score * 0.5 +  # 50% sentiment
            event_impact * 0.3 +      # 30% événements
            (reliability - 0.5) * 0.2  # 20% fiabilité
        )
        
        # Ajuster par la confiance
        overall_score *= (0.5 + sentiment.confidence * 0.5)
        
        return NewsAnalysis(
            title=title,
            source=source,
            timestamp=timestamp or datetime.now(),
            ticker=ticker,
            sentiment=sentiment,
            events=events,
            source_reliability=reliability,
            overall_score=round(overall_score, 4)
        )
    
    def analyze_batch(self, news_list: List[Dict]) -> Tuple[float, List[NewsAnalysis]]:
        """
        Analyse un batch de news et retourne le sentiment agrégé
        
        Args:
            news_list: Liste de news (dict avec title, summary, source, ticker)
        
        Returns: (sentiment_score, analyses)
        """
        if not news_list:
            return 0.5, []
        
        analyses = []
        weighted_scores = []
        weights = []
        
        now = datetime.now()
        
        for news in news_list:
            analysis = self.analyze_news(
                title=news.get('title', ''),
                summary=news.get('summary', ''),
                source=news.get('source', ''),
                ticker=news.get('ticker', ''),
                timestamp=news.get('timestamp')
            )
            analyses.append(analysis)
            
            # Pondération par recency (décroissance exponentielle sur 24h)
            if analysis.timestamp:
                try:
                    age_hours = (now - analysis.timestamp).total_seconds() / 3600
                except:
                    age_hours = 12
            else:
                age_hours = 12
            
            recency_weight = math.exp(-age_hours / 24)  # Décroissance sur 24h
            
            # Poids = recency × fiabilité × confiance
            weight = recency_weight * analysis.source_reliability * analysis.sentiment.confidence
            
            weighted_scores.append(analysis.overall_score * weight)
            weights.append(weight)
        
        # Score agrégé (moyenne pondérée)
        if sum(weights) > 0:
            aggregated_score = sum(weighted_scores) / sum(weights)
        else:
            aggregated_score = 0
        
        # Normaliser entre 0 et 1
        normalized_score = (aggregated_score + 1) / 2
        
        return round(normalized_score, 4), analyses
    
    def get_sentiment_summary(self, analyses: List[NewsAnalysis]) -> Dict:
        """
        Génère un résumé du sentiment
        
        Returns: Dict avec statistiques
        """
        if not analyses:
            return {
                'total_news': 0,
                'positive': 0,
                'negative': 0,
                'neutral': 0,
                'avg_score': 0.5,
                'events': [],
                'key_phrases': []
            }
        
        positive = sum(1 for a in analyses if a.sentiment.label == 'POSITIVE')
        negative = sum(1 for a in analyses if a.sentiment.label == 'NEGATIVE')
        neutral = sum(1 for a in analyses if a.sentiment.label == 'NEUTRAL')
        
        avg_score = sum(a.overall_score for a in analyses) / len(analyses)
        
        # Collecter tous les événements
        all_events = []
        for a in analyses:
            for e in a.events:
                all_events.append({
                    'type': e.event_type,
                    'importance': e.importance,
                    'keywords': e.keywords
                })
        
        # Collecter les phrases clés
        all_phrases = []
        for a in analyses:
            all_phrases.extend(a.sentiment.key_phrases)
        
        # Compter les phrases les plus fréquentes
        phrase_counts = defaultdict(int)
        for phrase in all_phrases:
            phrase_counts[phrase] += 1
        
        top_phrases = sorted(phrase_counts.items(), key=lambda x: -x[1])[:10]
        
        return {
            'total_news': len(analyses),
            'positive': positive,
            'negative': negative,
            'neutral': neutral,
            'positive_ratio': round(positive / len(analyses), 2),
            'avg_score': round((avg_score + 1) / 2, 4),  # Normaliser 0-1
            'events': all_events[:10],
            'key_phrases': [p[0] for p in top_phrases]
        }
    
    def generate_report(self, analyses: List[NewsAnalysis]) -> str:
        """Génère un rapport d'analyse des news"""
        summary = self.get_sentiment_summary(analyses)
        
        report = []
        report.append("╔══════════════════════════════════════════════════════════════════════╗")
        report.append("║                   📰 ANALYSE NLP DES NEWS                            ║")
        report.append("╠══════════════════════════════════════════════════════════════════════╣")
        report.append(f"║  📊 Total news analysées: {summary['total_news']}")
        report.append(f"║  ✅ Positives: {summary['positive']} ({summary['positive_ratio']*100:.0f}%)")
        report.append(f"║  ❌ Négatives: {summary['negative']}")
        report.append(f"║  ⚪ Neutres: {summary['neutral']}")
        report.append(f"║  📈 Score moyen: {summary['avg_score']:.2f}")
        report.append("╠══════════════════════════════════════════════════════════════════════╣")
        
        if summary['events']:
            report.append("║  📢 ÉVÉNEMENTS DÉTECTÉS:")
            for event in summary['events'][:5]:
                report.append(f"║     • {event['type']} ({event['importance']})")
        
        if summary['key_phrases']:
            report.append("║")
            report.append("║  🔑 MOTS-CLÉS:")
            report.append(f"║     {', '.join(summary['key_phrases'][:8])}")
        
        report.append("╚══════════════════════════════════════════════════════════════════════╝")
        
        return "\n".join(report)


# Dictionnaire multilingue (français)
FRENCH_LEXICON = {
    # Très positif
    'hausse': 2.5, 'explosion': 3.0, 'record': 3.0, 'excellents': 2.5,
    'flambée': 3.0, 'envolée': 3.0, 'bond': 2.5, 'percée': 2.5,
    
    # Positif
    'progression': 1.5, 'croissance': 1.5, 'bénéfice': 1.5, 'profit': 1.5,
    'augmentation': 1.5, 'amélioration': 1.5, 'optimisme': 1.5,
    
    # Très négatif
    'effondrement': -3.0, 'krach': -3.5, 'chute': -2.5, 'plongeon': -3.0,
    'faillite': -3.5, 'scandale': -3.0, 'fraude': -3.5, 'crise': -3.0,
    
    # Négatif
    'baisse': -1.5, 'recul': -1.5, 'perte': -2.0, 'déclin': -1.5,
    'inquiétude': -1.5, 'risque': -1.5, 'incertitude': -1.5
}


# Test si exécuté directement
if __name__ == "__main__":
    print("🧠 Test NLP News Analyzer v1.0")
    print("=" * 50)
    
    analyzer = NLPNewsAnalyzer()
    
    # Tests
    test_news = [
        {
            'title': 'NVIDIA stock surges 15% on record AI chip sales',
            'summary': 'Company beats earnings expectations with massive revenue growth',
            'source': 'Bloomberg',
            'ticker': 'NVDA'
        },
        {
            'title': 'Fed signals potential rate cuts amid inflation concerns',
            'summary': 'Markets rally on dovish comments from Powell',
            'source': 'Reuters',
            'ticker': 'SPY'
        },
        {
            'title': 'Major crypto exchange faces SEC investigation for fraud',
            'summary': 'Allegations of customer fund misuse surface',
            'source': 'CoinDesk',
            'ticker': 'BTC'
        }
    ]
    
    print("\n📰 Analyse des news:")
    score, analyses = analyzer.analyze_batch(test_news)
    
    for analysis in analyses:
        print(f"\n📄 {analysis.title[:50]}...")
        print(f"   Sentiment: {analysis.sentiment.label} ({analysis.sentiment.score:+.2f})")
        print(f"   Confiance: {analysis.sentiment.confidence:.1%}")
        print(f"   Source: {analysis.source} (fiabilité: {analysis.source_reliability:.0%})")
        if analysis.events:
            print(f"   Événements: {', '.join(e.event_type for e in analysis.events)}")
        print(f"   Score global: {analysis.overall_score:+.3f}")
    
    print(f"\n📊 Score agrégé: {score:.2f}")
    print("\n" + analyzer.generate_report(analyses))
    
    print("\n✅ Test terminé!")
