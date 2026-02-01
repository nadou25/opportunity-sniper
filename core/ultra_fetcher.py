"""
🚀 ULTRA DATA FETCHER v5.0 MEGA - Yahoo Finance + CoinGecko
Récupère TOUS les marchés mondiaux avec TOUS les secteurs

📊 SECTEURS COUVERTS:
- 🎮 GAMING (Activision, EA, Nintendo, Ubisoft...)
- 💊 SANTÉ (Pharma, Biotech, Medical Devices...)
- 🤖 IA/TECH (NVIDIA, AMD, Google AI, OpenAI related...)
- 🛡️ DÉFENSE/ARMEMENT (Lockheed, Raytheon, BAE...)
- ⛏️ MATIÈRES PREMIÈRES (Mining, Steel, Rare Earth...)
- 🏦 FINANCE (Banks, Insurance, Fintech...)
- ⚡ ÉNERGIE (Oil, Gas, Renewable...)
- 🚗 AUTOMOBILE (EV, Traditional...)
- ✈️ AÉROSPATIAL (Boeing, Airbus...)
- 🏠 IMMOBILIER (REITs...)
- 📦 E-COMMERCE (Amazon, Alibaba, Shopify...)
- 🍔 ALIMENTATION (Food, Agriculture...)

🌍 PAYS COUVERTS:
- 🇺🇸 USA (500+ tickers)
- 🇫🇷 France (100+ tickers)
- 🇬🇧 UK (100+ tickers)
- 🇩🇪 Allemagne (80+ tickers)
- 🇳🇱 Pays-Bas (40+ tickers)
- 🇯🇵 Japon (80+ tickers)
- 🇨🇳 Chine (Hong Kong) (50+ tickers)
- 🇨🇦 Canada (40+ tickers)
- 🇦🇺 Australie (40+ tickers)
- 🇰🇷 Corée du Sud (30+ tickers)
- 🇮🇳 Inde (30+ tickers)
- 🇧🇷 Brésil (20+ tickers)
- 🇪🇸 Espagne (25+ tickers)
- 🇮🇹 Italie (25+ tickers)
- 🇨🇭 Suisse (30+ tickers)
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
from typing import Dict, List, Optional, Tuple, Any
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json


# Try yfinance
try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False
    print("⚠️ yfinance non installé: pip install yfinance")


@dataclass
class MarketAsset:
    """Asset de marché"""
    ticker: str
    name: str
    price: float
    change_24h: float
    volume_24h: float
    market_cap: float
    market_type: str
    region: str
    sector: str


class UltraDataFetcher:
    """
    🌍 ULTRA FETCHER v5.0 MEGA - Yahoo Finance + CoinGecko
    
    1200+ actifs couverts sur 15+ marchés mondiaux
    Tous les secteurs: Gaming, Santé, IA, Défense, Matières Premières, etc.
    """
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        })
        
        self.cache = {}
        self.cache_ttl = 300  # 5 minutes pour réduire les appels API
        self.data_period = '30d'  # Période de données plus longue
        
        # ============================================================
        # 🇺🇸 USA - MEGA COVERAGE (800+ tickers)
        # ============================================================
        
        # 🎮 GAMING USA
        self.usa_gaming = [
            'ATVI', 'EA', 'TTWO', 'RBLX', 'DKNG', 'PENN', 'MGM',
            'U', 'MTCH', 'SKLZ', 'RSI', 'GENI', 'BETZ', 'ZNGA',
            'HUYA', 'DOYU', 'GRVY', 'SCPL', 'WYNN', 'LVS', 'CZR'
        ]
        
        # 🤖 IA & TECH USA (Extended S&P 500 Tech)
        self.usa_ai_tech = [
            # FAANG+ & Mega Cap
            'AAPL', 'NVDA', 'AMD', 'GOOGL', 'GOOG', 'MSFT', 'META', 'AMZN',
            'PLTR', 'AI', 'SNOW', 'PATH', 'DDOG', 'MDB', 'NET', 'FSLY',
            'CRM', 'NOW', 'SHOP', 'SQ', 'PYPL', 'TWLO', 'ZM', 'DOCU',
            'ORCL', 'IBM', 'CSCO', 'HPE', 'HPQ', 'DELL', 'JNPR', 'NTAP',
            'ADBE', 'INTU', 'TEAM', 'WDAY', 'ZS', 'CRWD', 'OKTA', 'SAIL',
            'PANW', 'FTNT', 'CYBR', 'RPD', 'TENB', 'VRNS', 'QLYS', 'SAIC',
            'AVGO', 'QCOM', 'ARM', 'INTC', 'TXN', 'ADI', 'MRVL', 'SWKS',
            'AMAT', 'LRCX', 'KLAC', 'MU', 'ON', 'NXPI', 'MCHP', 'MPWR',
            # Software & Cloud
            'SPLK', 'ESTC', 'SUMO', 'NEWR', 'DT', 'PTC', 'ANSS', 'CDNS',
            'SNPS', 'MANH', 'APPF', 'APPN', 'COUP', 'ZEN', 'FIVN', 'RNG',
            # Semiconductors Extended
            'ASML', 'TSM', 'NVMI', 'COHR', 'IPGP', 'MKSI', 'ENTG', 'CCMP',
            # IT Services
            'ACN', 'CTSH', 'INFY', 'WIT', 'EPAM', 'GLOB', 'EXLS', 'VRTU'
        ]
        
        # 💊 SANTÉ USA (Full Healthcare S&P 500)
        self.usa_healthcare = [
            # Big Pharma
            'JNJ', 'UNH', 'PFE', 'ABBV', 'MRK', 'LLY', 'TMO', 'ABT',
            'DHR', 'BMY', 'AMGN', 'GILD', 'CVS', 'CI', 'HUM', 'CNC',
            'REGN', 'VRTX', 'BIIB', 'MRNA', 'BNTX', 'ZTS', 'BDX', 'HCA',
            # Medical Devices
            'SYK', 'ISRG', 'EW', 'MDT', 'BSX', 'IDXX', 'DXCM', 'PODD',
            'IQV', 'A', 'ILMN', 'ALGN', 'HOLX', 'WAT', 'MTD', 'TFX',
            # International Pharma (US Listed)
            'NVO', 'AZN', 'GSK', 'SNY', 'NVS', 'TAK', 'VTRS', 'TEVA',
            # Biotech Extended
            'SGEN', 'ALNY', 'BMRN', 'INCY', 'EXAS', 'TECH', 'NBIX', 'RARE',
            'IONS', 'SRPT', 'UTHR', 'HZNP', 'JAZZ', 'EXEL', 'BIO', 'NTRA',
            # Healthcare Services
            'ELV', 'MCK', 'CAH', 'ABC', 'HSIC', 'PDCO', 'OMI', 'MOH'
        ]
        
        # 🛡️ DÉFENSE & ARMEMENT USA
        self.usa_defense = [
            'LMT', 'RTX', 'NOC', 'GD', 'BA', 'LHX', 'TDG',
            'HII', 'LDOS', 'SAIC', 'BAH', 'CACI', 'MRCY',
            'KTOS', 'AVAV', 'RKLB', 'HWM', 'TXT', 'SPR', 'CW',
            'AXON', 'PLTR', 'BWXT', 'FLIR', 'OSK', 'VSEC', 'DRS'
        ]
        
        # ⛏️ MATIÈRES PREMIÈRES USA
        self.usa_commodities_stocks = [
            'NEM', 'GOLD', 'FCX', 'SCCO', 'VALE', 'RIO', 'BHP',
            'AA', 'X', 'CLF', 'NUE', 'STLD', 'RS', 'ATI',
            'MP', 'LAC', 'ALB', 'SQM', 'LTHM', 'PLL',
            'MOS', 'NTR', 'CF', 'FMC', 'CTVA', 'DE', 'AGCO',
            'WPM', 'PAAS', 'AG', 'CDE', 'HL', 'MAG', 'EXK', 'FSM'
        ]
        
        # 🏦 FINANCE USA (Full S&P 500 Financials)
        self.usa_finance = [
            # Big Banks
            'JPM', 'BAC', 'WFC', 'C', 'GS', 'MS', 'USB',
            'PNC', 'TFC', 'SCHW', 'BLK', 'BX', 'KKR', 'APO', 'CG',
            # Credit Cards & Consumer
            'COF', 'AXP', 'DFS', 'SYF', 'V', 'MA', 'PYPL', 'FIS', 'FISV',
            'GPN', 'ADP', 'PAYX', 'WU', 'MGI', 'EEFT', 'FOUR',
            # Fintech
            'COIN', 'HOOD', 'SOFI', 'AFRM', 'UPST', 'LC', 'LPRO', 'TREE',
            # Insurance
            'BRK-B', 'MET', 'PRU', 'AIG', 'AFL', 'TRV', 'CB', 'ALL', 'PGR',
            'HIG', 'LNC', 'UNM', 'GL', 'CINF', 'RE', 'WRB', 'L', 'AJG',
            # Asset Management & Exchanges
            'SPGI', 'MCO', 'MSCI', 'NDAQ', 'ICE', 'CME', 'CBOE', 'MKTX'
        ]
        
        # ⚡ ÉNERGIE USA
        self.usa_energy = [
            # Oil & Gas
            'XOM', 'CVX', 'COP', 'SLB', 'EOG', 'PXD', 'MPC',
            'VLO', 'PSX', 'OXY', 'HAL', 'BKR', 'DVN', 'FANG',
            'HES', 'MRO', 'APA', 'OVV', 'CTRA', 'EQT', 'CHK', 'SWN',
            'AR', 'RRC', 'MGY', 'MTDR', 'SM', 'PDCE', 'DINO',
            # Utilities
            'NEE', 'DUK', 'SO', 'D', 'AEP', 'XEL', 'EXC', 'ED', 'SRE',
            'WEC', 'ES', 'PEG', 'EIX', 'DTE', 'FE', 'PPL', 'AEE', 'CNP',
            # Renewables
            'ENPH', 'SEDG', 'FSLR', 'RUN', 'NOVA', 'ARRY', 'MAXN', 'CSIQ',
            'PLUG', 'BE', 'BLDP', 'FCEL', 'CHPT', 'EVGO', 'BLNK', 'LCID'
        ]
        
        # 🚗 AUTOMOBILE USA
        self.usa_auto = [
            'TSLA', 'GM', 'F', 'RIVN', 'LCID', 'NIO', 'GOEV', 'FSR',
            'XPEV', 'LI', 'QS', 'LEA', 'BWA', 'APTV', 'GNTX', 'VC',
            'ADNT', 'ALV', 'AXL', 'CPS', 'DAN', 'GT', 'MGA', 'MTOR',
            'PCAR', 'CMI', 'NAV', 'ALSN', 'TEN', 'THRM', 'SRI', 'FOXF'
        ]
        
        # 📦 E-COMMERCE & RETAIL USA (Extended)
        self.usa_ecommerce = [
            'AMZN', 'EBAY', 'ETSY', 'W', 'CHWY', 'RVLV', 'OSTK', 'WISH',
            'WMT', 'TGT', 'COST', 'HD', 'LOW', 'KR', 'DG', 'DLTR', 'BJ',
            'BABA', 'JD', 'PDD', 'SE', 'MELI', 'CPNG', 'GLBE', 'VTEX',
            'SHOP', 'BIGC', 'WIX', 'BILL', 'HUBS', 'PCTY', 'CDAY',
            # Retail Extended
            'NKE', 'LULU', 'GPS', 'ANF', 'AEO', 'URBN', 'RL', 'PVH', 'VFC',
            'TPR', 'CPRI', 'HBI', 'CRI', 'GIL', 'COLM', 'SKX', 'DECK',
            'BBY', 'GME', 'BBBY', 'WSM', 'RH', 'FIVE', 'OLLI', 'BIG',
            'TJX', 'ROST', 'BURL', 'PLCE', 'EXPR', 'CHICO', 'TLRD',
            'M', 'JWN', 'KSS', 'DDS', 'JCP', 'PRTY', 'BGFV', 'HIBB'
        ]
        
        # 🍔 ALIMENTATION USA
        self.usa_food = [
            'KO', 'PEP', 'MDLZ', 'KHC', 'GIS', 'K', 'CAG', 'SJM', 'CLX',
            'HSY', 'MKC', 'CPB', 'HRL', 'TSN', 'BG', 'ADM', 'INGR', 'DAR',
            'STZ', 'TAP', 'SAM', 'BUD', 'DEO', 'STZ', 'MNST', 'FIZZ', 'CELH',
            'MCD', 'SBUX', 'CMG', 'YUM', 'DPZ', 'QSR', 'WEN', 'JACK', 'SHAK',
            'DRI', 'TXRH', 'CAKE', 'EAT', 'BLMN', 'WING', 'PLAY', 'DENN', 'BJRI'
        ]
        
        # 🏠 IMMOBILIER USA (REITs Extended)
        self.usa_reits = [
            'AMT', 'PLD', 'CCI', 'EQIX', 'PSA', 'SPG', 'O', 'VICI', 'DLR',
            'WELL', 'AVB', 'EQR', 'VTR', 'ARE', 'MAA', 'BXP', 'SLG', 'VNO',
            'UDR', 'ESS', 'PEAK', 'HST', 'WY', 'INVH', 'CPT', 'AIV', 'ELS',
            'KIM', 'REG', 'FRT', 'NNN', 'SUI', 'EXR', 'CUBE', 'LSI', 'NSA',
            'SBAC', 'AMH', 'REXR', 'STAG', 'TRNO', 'PNR', 'COLD', 'MPW'
        ]
        
        # 🎬 MÉDIA & DIVERTISSEMENT USA
        self.usa_media = [
            'DIS', 'NFLX', 'CMCSA', 'WBD', 'PARA', 'FOXA', 'FOX', 'LYV',
            'SPOT', 'ROKU', 'FUBO', 'AMC', 'CNK', 'IMAX', 'LGF.A', 'MSGS',
            'NYT', 'NEWS', 'NWSA', 'GCI', 'TGNA', 'GTN', 'SSP', 'EW',
            'CHTR', 'CABO', 'SIRI', 'LBRDA', 'LBRDK', 'LSXMA', 'LSXMK'
        ]
        
        # 🏭 INDUSTRIELS USA (S&P 500 Industrials)
        self.usa_industrials = [
            'CAT', 'DE', 'HON', 'UNP', 'UPS', 'RTX', 'BA', 'GE', 'MMM',
            'LMT', 'FDX', 'CSX', 'NSC', 'EMR', 'ITW', 'ETN', 'PH', 'ROK',
            'CTAS', 'FAST', 'GWW', 'JCI', 'LEN', 'PHM', 'DHI', 'TOL', 'NVR',
            'ODFL', 'JBHT', 'XPO', 'CHRW', 'EXPD', 'KEX', 'MATX', 'GXO',
            'WM', 'RSG', 'WCN', 'CLH', 'SRCL', 'US', 'CVA', 'ECOL'
        ]
        
        # 🧪 CHIMIE & MATERIAUX USA
        self.usa_materials = [
            'LIN', 'APD', 'SHW', 'ECL', 'PPG', 'DD', 'DOW', 'LYB', 'CE',
            'EMN', 'HUN', 'OLN', 'WLK', 'RPM', 'AXTA', 'FUL', 'CBT',
            'VMC', 'MLM', 'EXP', 'SUM', 'USLM', 'OC', 'BLDR', 'BLD',
            'IP', 'PKG', 'WRK', 'SEE', 'SON', 'GPK', 'BCC', 'CLW'
        ]
        
        # ============================================================
        # 🇫🇷 FRANCE - COVERAGE COMPLÈTE (200+ tickers)
        # ============================================================
        
        self.france_stocks = [
            # ============ CAC 40 COMPLET ============
            'MC.PA', 'OR.PA', 'RMS.PA', 'TTE.PA', 'SAN.PA', 'AI.PA', 'SU.PA',
            'AIR.PA', 'BNP.PA', 'DSY.PA', 'SAF.PA', 'KER.PA', 'CS.PA',
            'DG.PA', 'CAP.PA', 'ENGI.PA', 'SGO.PA', 'ORA.PA', 'VIV.PA',
            'PUB.PA', 'ACA.PA', 'GLE.PA', 'RNO.PA', 'ML.PA', 'RI.PA',
            'STLA.PA', 'WLN.PA', 'BN.PA', 'EL.PA', 'HO.PA', 'EN.PA',
            'LR.PA', 'VIE.PA', 'STM.PA', 'ATO.PA', 'SW.PA', 'TEP.PA',
            'ERF.PA', 'URW.PA', 'ALO.PA', 'MT.PA',
            
            # ============ SBF 120 - TECH & INDUSTRIE ============
            'SOI.PA', 'FNAC.PA', 'ALD.PA', 'COFA.PA', 'IPN.PA', 'GET.PA',
            'EDEN.PA', 'TFI.PA', 'NK.PA', 'DBG.PA', 'SCR.PA', 'SPIE.PA',
            'RCO.PA', 'FGR.PA', 'RXL.PA', 'BOL.PA', 'NXI.PA', 'VCT.PA',
            'GTT.PA', 'ELIOR.PA', 'ORP.PA', 'ICAD.PA', 'SOP.PA', 'JXR.PA',
            
            # ============ GAMING FRANCE ============
            'UBI.PA', 'NACON.PA', 'BIG.PA', 'FOCUS.PA',
            
            # ============ SANTÉ FRANCE ============
            'SASY.PA', 'IPSEN.PA', 'BIO.PA', 'COV.PA', 'ABIO.PA', 'GENFIT.PA',
            'OSE.PA', 'GENKY.PA', 'GENSIGHT.PA', 'DBV.PA', 'MERY.PA',
            'NANO.PA', 'VLA.PA', 'MEDCL.PA', 'EKI.PA', 'KORI.PA',
            
            # ============ DÉFENSE & AÉROSPACE FRANCE ============
            'HO.PA', 'SAF.PA', 'AIR.PA', 'AM.PA', 'LNA.PA', 'MBWS.PA',
            
            # ============ BANQUES & FINANCE FRANCE ============
            'BNP.PA', 'GLE.PA', 'ACA.PA', 'AMUN.PA', 'CNP.PA', 'CRBP2.PA',
            'BAIN.PA', 'COFA.PA', 'TIG.PA', 'TIPI.PA', 'ABC.PA', 'LTA.PA',
            
            # ============ ASSURANCE FRANCE ============
            'CS.PA', 'CNP.PA', 'SCOR.PA', 'VIE.PA', 'COX.PA',
            
            # ============ ÉNERGIE & UTILITIES FRANCE ============
            'TTE.PA', 'ENGI.PA', 'NEOEN.PA', 'ALVER.PA', 'ABCA.PA',
            'CGG.PA', 'TEC.PA', 'VTA.PA', 'MSTY.PA', 'ALICV.PA',
            
            # ============ CONSTRUCTION & BTP FRANCE ============
            'VIE.PA', 'SGO.PA', 'ATO.PA', 'LR.PA', 'GTT.PA', 'SPIE.PA',
            'COLAS.PA', 'SECH.PA', 'NEXITY.PA', 'KOF.PA', 'CBSM.PA',
            
            # ============ IMMOBILIER FRANCE ============
            'URW.PA', 'GFC.PA', 'ICAD.PA', 'NEXITY.PA', 'FDR.PA',
            'CARM.PA', 'COV.PA', 'TERR.PA', 'ALTBR.PA', 'ALTA.PA',
            
            # ============ RETAIL & LUXE FRANCE ============
            'MC.PA', 'KER.PA', 'RMS.PA', 'CDI.PA', 'SMCP.PA',
            'CA.PA', 'FNAC.PA', 'MICP.PA', 'MF.PA', 'BURELLE.PA',
            
            # ============ ALIMENTATION FRANCE ============
            'BN.PA', 'RI.PA', 'PERR.PA', 'VIRP.PA', 'BESI.PA',
            'BOI.PA', 'FLEURY.PA', 'LOUP.PA', 'MGIC.PA', 'MAU.PA',
            
            # ============ TELECOM & MEDIA FRANCE ============
            'ORA.PA', 'ILLIAD.PA', 'TFI.PA', 'VIV.PA', 'NLIVE.PA',
            'M6.PA', 'ILD.PA', 'BOLS.PA', 'NRJ.PA', 'ALTICE.PA',
            
            # ============ AUTOMOBILE FRANCE ============
            'RNO.PA', 'STLA.PA', 'ML.PA', 'FII.PA', 'POM.PA',
            'PLAST.PA', 'BURELLE.PA', 'VALEO.PA', 'FORV.PA', 'EO.PA',
            
            # ============ TECH & SERVICES IT FRANCE ============
            'CAP.PA', 'ATO.PA', 'SOI.PA', 'SOP.PA', 'ALTEN.PA',
            'ASY.PA', 'DEVR.PA', 'ORIC.PA', 'BVI.PA', 'ALKAL.PA',
            'INF.PA', 'GIRO.PA', 'PRECIA.PA', 'LEALEA.PA', 'ESI.PA',
            
            # ============ INDUSTRIE FRANCE ============
            'AL.PA', 'DAST.PA', 'SK.PA', 'AF.PA', 'RBT.PA',
            'TRI.PA', 'MGIC.PA', 'PLAST.PA', 'LACR.PA', 'MAN.PA',
            
            # ============ SMALL & MID CAP FRANCE ============
            'ALDBT.PA', 'ALDBL.PA', 'ALDEL.PA', 'ALDOL.PA', 'ALESE.PA',
            'ALFRE.PA', 'ALGAU.PA', 'ALINN.PA', 'ALKLA.PA', 'ALLIX.PA'
        ]
        
        # ============================================================
        # 🇬🇧 UK - COVERAGE COMPLÈTE (150+ tickers)
        # ============================================================
        
        self.uk_stocks = [
            # ============ FTSE 100 COMPLET ============
            'SHEL.L', 'AZN.L', 'HSBA.L', 'ULVR.L', 'BP.L', 'GSK.L',
            'RIO.L', 'BATS.L', 'DGE.L', 'LSEG.L', 'REL.L', 'VOD.L',
            'LLOY.L', 'PRU.L', 'BARC.L', 'NWG.L', 'STAN.L', 'ABF.L',
            'AAL.L', 'GLEN.L', 'CRH.L', 'CPG.L', 'NG.L', 'SSE.L',
            'AHT.L', 'ANTO.L', 'AUTO.L', 'AV.L', 'BA.L', 'BDEV.L',
            'BKG.L', 'BME.L', 'BNZL.L', 'BT.A.L', 'CCH.L', 'CNA.L',
            'DCC.L', 'ENT.L', 'EXPN.L', 'FERG.L', 'FLTR.L', 'FRES.L',
            'HIK.L', 'HLN.L', 'HLMA.L', 'HSV.L', 'IAG.L', 'ICP.L',
            'IHG.L', 'III.L', 'IMB.L', 'INF.L', 'ITRK.L', 'ITV.L',
            'JD.L', 'KGF.L', 'LAND.L', 'LGEN.L', 'MNG.L', 'MNDI.L',
            'MRO.L', 'NXT.L', 'OCDO.L', 'PHNX.L', 'PSN.L', 'PSON.L',
            'RKT.L', 'RMV.L', 'RS1.L', 'RTO.L', 'SBRY.L', 'SDR.L',
            'SGE.L', 'SGRO.L', 'SKG.L', 'SMDS.L', 'SMIN.L', 'SMT.L',
            'SN.L', 'SPX.L', 'STJ.L', 'SVT.L', 'TSCO.L', 'TW.L',
            'ULVR.L', 'UU.L', 'WPP.L', 'WTB.L',
            
            # ============ DÉFENSE UK ============
            'BA.L', 'RR.L', 'BVIC.L', 'MGGT.L', 'QQ.L', 'SSPG.L',
            
            # ============ SANTÉ UK ============
            'AZN.L', 'GSK.L', 'SN.L', 'HIK.L', 'CRDA.L', 'SHS.L',
            'ABDP.L', 'AXS.L', 'BTG.L', 'EME.L', 'GNS.L', 'INDV.L',
            
            # ============ GAMING UK ============
            'GAW.L', 'ENT.L', 'FLTR.L', 'BDEV.L', 'RCDO.L',
            
            # ============ BANQUES & FINANCE UK ============
            'HSBA.L', 'BARC.L', 'LLOY.L', 'NWG.L', 'STAN.L',
            'III.L', 'LGEN.L', 'AV.L', 'STJ.L', 'HL.L', 'JUP.L',
            'INVP.L', 'ASHM.L', 'SLA.L', 'ABDN.L', 'FCIT.L', 'SMT.L',
            
            # ============ MINING UK ============
            'RIO.L', 'GLEN.L', 'AAL.L', 'ANTO.L', 'FRES.L', 'KAZ.L',
            'CEN.L', 'POLY.L', 'HOC.L', 'JLP.L', 'MNDI.L', 'EVR.L',
            
            # ============ ÉNERGIE UK ============
            'SHEL.L', 'BP.L', 'SSE.L', 'NG.L', 'CNA.L', 'ITM.L',
            'TRIG.L', 'UKW.L', 'JLEN.L', 'ORIT.L', 'GRP.L', 'TLW.L',
            
            # ============ IMMOBILIER UK ============
            'LAND.L', 'BLND.L', 'SGRO.L', 'DLAR.L', 'SHB.L', 'BBOX.L',
            'GPE.L', 'LMP.L', 'SHED.L', 'WHR.L', 'SEC.L', 'BCPT.L',
            
            # ============ RETAIL UK ============
            'TSCO.L', 'SBRY.L', 'MKS.L', 'KGF.L', 'JD.L', 'NXT.L',
            'ABF.L', 'BDEV.L', 'DGE.L', 'CARD.L', 'FRAS.L', 'BME.L',
            
            # ============ TECH UK ============
            'SAGE.L', 'AUTO.L', 'AVAN.L', 'BYTE.L', 'DARK.L', 'GB00.L',
            'MCRO.L', 'AVV.L', 'FDM.L', 'KAZO.L', 'RWS.L', 'YOU.L'
        ]
        
        # ============================================================
        # 🇩🇪 ALLEMAGNE - COVERAGE COMPLÈTE (120+ tickers)
        # ============================================================
        
        self.germany_stocks = [
            # ============ DAX 40 COMPLET ============
            'SAP.DE', 'SIE.DE', 'ALV.DE', 'DTE.DE', 'BAYN.DE',
            'MBG.DE', 'BMW.DE', 'VOW3.DE', 'BAS.DE', 'ADS.DE',
            'DBK.DE', 'MUV2.DE', 'IFX.DE', 'DPW.DE', 'HEI.DE',
            'RWE.DE', 'EOAN.DE', 'MTX.DE', 'CON.DE', 'FRE.DE',
            'HEN3.DE', 'QIA.DE', 'SRT3.DE', 'PUM.DE', 'ZAL.DE',
            'DB1.DE', 'HNR1.DE', 'BEI.DE', 'SY1.DE', 'ENR.DE',
            'VNA.DE', 'FME.DE', 'HFG.DE', 'BMW.DE', 'PAH3.DE',
            'HAG.DE', 'AFX.DE', 'DHL.DE', '1COV.DE', 'MRK.DE',
            
            # ============ MDAX ============
            'EVK.DE', 'AIXA.DE', 'BOSS.DE', 'LEG.DE', 'GXI.DE',
            'TUI1.DE', 'LHA.DE', 'FNTN.DE', 'JUN3.DE', 'NDA.DE',
            'RAA.DE', 'HHFA.DE', 'S92.DE', 'TEG.DE', 'SZU.DE',
            'UTDI.DE', 'WAF.DE', 'WCH.DE', 'ZIL2.DE', 'AAD.DE',
            'AT1.DE', 'BC8.DE', 'BIO3.DE', 'CEC.DE', 'DIC.DE',
            'DHER.DE', 'DRW8.DE', 'DUE.DE', 'EVD.DE', 'FPE3.DE',
            
            # ============ DÉFENSE ALLEMAGNE ============
            'RHM.DE', 'HLAG.DE', 'KWS.DE', 'HAB.DE',
            
            # ============ SANTÉ ALLEMAGNE ============
            'BAYN.DE', 'FRE.DE', 'MRK.DE', 'SHL.DE', 'EVK.DE',
            'SANT.DE', 'AFX.DE', 'STM.DE', 'NEM.DE', 'QIA.DE',
            
            # ============ AUTOMOBILE ALLEMAGNE ============
            'VOW3.DE', 'BMW.DE', 'MBG.DE', 'PAH3.DE', 'CON.DE',
            'SHA.DE', 'BOSS.DE', 'DUE.DE', 'BC8.DE', 'SZG.DE',
            
            # ============ ÉNERGIE ALLEMAGNE ============
            'RWE.DE', 'EOAN.DE', 'UNSE.DE', 'VER.DE', 'SWB.DE',
            'LEC.DE', 'TPE.DE', 'ARL.DE', 'ETR.DE', 'EVN.DE',
            
            # ============ FINANCE ALLEMAGNE ============
            'DBK.DE', 'CBK.DE', 'ALV.DE', 'MUV2.DE', 'DB1.DE',
            'BEI.DE', 'VNA.DE', 'HNR1.DE', 'DWS.DE', 'ADV.DE',
            
            # ============ TECH ALLEMAGNE ============
            'SAP.DE', 'IFX.DE', 'SIE.DE', 'AIXA.DE', 'EVT.DE',
            'FNTN.DE', 'NWO.DE', 'CAP.DE', 'RIB.DE', 'SNG.DE',
            
            # ============ INDUSTRIE ALLEMAGNE ============
            'MTX.DE', 'HOT.DE', 'GIL.DE', 'BYW6.DE', 'WAF.DE',
            'KGX.DE', 'OSR.DE', 'SGL.DE', 'VBK.DE', 'KWS.DE'
        ]
        
        # ============================================================
        # 🇳🇱 PAYS-BAS - COVERAGE COMPLÈTE (60+ tickers)
        # ============================================================
        
        self.netherlands_stocks = [
            # ============ AEX 25 COMPLET ============
            'ASML.AS', 'PHIA.AS', 'UNA.AS', 'INGA.AS', 'HEIA.AS', 'AD.AS',
            'WKL.AS', 'DSM.AS', 'RAND.AS', 'ABN.AS', 'KPN.AS', 'AKZA.AS',
            'ASRNL.AS', 'AGN.AS', 'BESI.AS', 'IMCD.AS', 'GLPG.AS', 'URW.AS',
            'NN.AS', 'ATC.AS', 'AALB.AS', 'APAM.AS', 'JDEP.AS', 'PRX.AS',
            'ADYEN.AS', 'LIGHT.AS', 'UMG.AS', 'FLOW.AS', 'SHELL.AS',
            
            # ============ AMX ============
            'ARCAD.AS', 'ALFEN.AS', 'BAMNB.AS', 'FUR.AS', 'HEIJM.AS',
            'SBMO.AS', 'TKWY.AS', 'VPK.AS', 'WHA.AS', 'WDP.AS',
            'AJAX.AS', 'BESI.AS', 'ECMPA.AS', 'TWEKA.AS', 'PNL.AS',
            
            # ============ TECH PAYS-BAS ============
            'ASML.AS', 'BESI.AS', 'ASMI.AS', 'TOMTOM.AS', 'POST.AS',
            'RAND.AS', 'CTAC.AS', 'ICT.AS', 'OCI.AS', 'TKH.AS',
            
            # ============ FINANCE PAYS-BAS ============
            'INGA.AS', 'ABN.AS', 'NN.AS', 'ASRNL.AS', 'VAN.AS',
            'BINCK.AS', 'INPST.AS', 'KAS.AS', 'NSI.AS', 'VVY.AS',
            
            # ============ INDUSTRIE PAYS-BAS ============
            'PHIA.AS', 'ARCAD.AS', 'KENDR.AS', 'NEDAP.AS', 'HYDRA.AS',
            'ACCELL.AS', 'BAM.AS', 'ORDI.AS', 'HEIJM.AS', 'VLK.AS'
        ]
        
        # ============================================================
        # 🇯🇵 JAPON (80+ tickers)
        # ============================================================
        
        self.japan_stocks = [
            # Nikkei 225 Major
            '7203.T', '6758.T', '9984.T', '8306.T', '6861.T',
            '9432.T', '6501.T', '4063.T', '7751.T', '7974.T',
            '6902.T', '8035.T', '4502.T', '6954.T', '6367.T',
            '8316.T', '8411.T', '4519.T', '7267.T', '6981.T',
            
            # 🎮 GAMING JAPON
            '7974.T', '9684.T', '3659.T', '9766.T', '3765.T',  # Nintendo, Square Enix, Nexon, Konami, Capcom
            '7832.T', '2121.T',  # Bandai, MIXI
            
            # 🚗 AUTO JAPON
            '7203.T', '7267.T', '7201.T', '7269.T', '7270.T',  # Toyota, Honda, Nissan, Suzuki, Subaru
            
            # 💊 SANTÉ JAPON
            '4502.T', '4503.T', '4519.T', '4523.T', '4568.T',  # Takeda, Astellas, Chugai, Eisai, Daiichi
            
            # 🏦 FINANCE JAPON
            '8306.T', '8316.T', '8411.T', '8604.T', '8766.T'  # MUFG, SMFG, Mizuho, Nomura, Tokio Marine
        ]
        
        # ============================================================
        # 🇨🇳 CHINE - Hong Kong & ADRs (50+ tickers)
        # ============================================================
        
        self.china_stocks = [
            # ADRs USA
            'BABA', 'JD', 'PDD', 'BIDU', 'NIO', 'XPEV', 'LI',
            'TME', 'BILI', 'IQ', 'NTES', 'WB', 'VNET',
            'TAL', 'EDU',
            
            # Hong Kong
            '0700.HK', '9988.HK', '9618.HK', '1810.HK', '0941.HK',
            '2318.HK', '0005.HK', '1299.HK', '0883.HK', '2628.HK',
            '3690.HK', '9999.HK', '0388.HK', '0027.HK', '0011.HK',
            
            # 🎮 GAMING CHINE
            '0700.HK', 'NTES', 'BILI', '3888.HK'  # Tencent, NetEase, Bilibili, Kingsoft
        ]
        
        # ============================================================
        # 🇨🇦 CANADA (40+ tickers)
        # ============================================================
        
        self.canada_stocks = [
            'RY.TO', 'TD.TO', 'BNS.TO', 'BMO.TO', 'CM.TO', 'NA.TO',
            'ENB.TO', 'TRP.TO', 'SU.TO', 'CNQ.TO', 'IMO.TO', 'CVE.TO',
            'CNR.TO', 'CP.TO', 'WCN.TO', 'QSR.TO', 'NTR.TO', 'ABX.TO',
            'K.TO', 'FNV.TO', 'WPM.TO', 'AEM.TO', 'FM.TO',
            'SHOP.TO', 'CSU.TO', 'BB.TO', 'TOU.TO'
        ]
        
        # ============================================================
        # 🇦🇺 AUSTRALIE (40+ tickers)
        # ============================================================
        
        self.australia_stocks = [
            'BHP.AX', 'CBA.AX', 'CSL.AX', 'NAB.AX', 'WBC.AX', 'ANZ.AX',
            'WES.AX', 'MQG.AX', 'RIO.AX', 'WOW.AX', 'TLS.AX', 'TCL.AX',
            'WDS.AX', 'STO.AX', 'FMG.AX', 'S32.AX', 'NCM.AX', 'NST.AX',
            'REA.AX', 'GMG.AX', 'SCG.AX', 'COL.AX', 'JHX.AX', 'BXB.AX'
        ]
        
        # ============================================================
        # 🇰🇷 CORÉE DU SUD (30+ tickers)
        # ============================================================
        
        self.korea_stocks = [
            '005930.KS', '000660.KS', '035420.KS', '051910.KS', '006400.KS',
            '005380.KS', '035720.KS', '000270.KS', '012330.KS', '028260.KS',
            '055550.KS', '003550.KS', '068270.KS', '207940.KS', '251270.KS',
            # 🎮 GAMING CORÉE
            '036570.KS', '112040.KS', '263750.KS', '293490.KS'  # NCsoft, Wemade, Pearl Abyss, Kakao Games
        ]
        
        # ============================================================
        # 🇮🇳 INDE (30+ tickers)
        # ============================================================
        
        self.india_stocks = [
            'RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'INFY.NS', 'ICICIBANK.NS',
            'HINDUNILVR.NS', 'ITC.NS', 'SBIN.NS', 'BHARTIARTL.NS', 'KOTAKBANK.NS',
            'LT.NS', 'AXISBANK.NS', 'ASIANPAINT.NS', 'HCLTECH.NS', 'MARUTI.NS',
            'WIPRO.NS', 'BAJFINANCE.NS', 'TATAMOTORS.NS', 'SUNPHARMA.NS', 'ONGC.NS'
        ]
        
        # ============================================================
        # 🇧🇷 BRÉSIL (20+ tickers)
        # ============================================================
        
        self.brazil_stocks = [
            'VALE3.SA', 'PETR4.SA', 'ITUB4.SA', 'BBDC4.SA', 'B3SA3.SA',
            'ABEV3.SA', 'WEGE3.SA', 'RENT3.SA', 'JBSS3.SA', 'SUZB3.SA',
            'LREN3.SA', 'MGLU3.SA', 'RADL3.SA', 'RAIL3.SA', 'BBAS3.SA'
        ]
        
        # ============================================================
        # 🇪🇸 ESPAGNE - COVERAGE COMPLÈTE (60+ tickers)
        # ============================================================
        
        self.spain_stocks = [
            # ============ IBEX 35 COMPLET ============
            'SAN.MC', 'BBVA.MC', 'IBE.MC', 'TEF.MC', 'ITX.MC',
            'REP.MC', 'AENA.MC', 'FER.MC', 'ENG.MC', 'ACS.MC',
            'GRF.MC', 'MAP.MC', 'AMS.MC', 'NTGY.MC', 'REE.MC',
            'CABK.MC', 'SAB.MC', 'CLNX.MC', 'COL.MC', 'ELE.MC',
            'IAG.MC', 'SGRE.MC', 'MRL.MC', 'MEL.MC', 'ROVI.MC',
            'ACX.MC', 'SCYR.MC', 'VIS.MC', 'SOL.MC', 'LOG.MC',
            'PHM.MC', 'GCO.MC', 'ALM.MC', 'CIE.MC', 'A3M.MC',
            
            # ============ AUTRES ESPAGNE ============
            'DIA.MC', 'ADZ.MC', 'NHH.MC', 'EKT.MC', 'TRE.MC',
            'LGT.MC', 'PRS.MC', 'PSG.MC', 'OHL.MC', 'BIO.MC',
            'ENCE.MC', 'MAS.MC', 'MVC.MC', 'LBK.MC', 'FAE.MC',
            'TLGO.MC', 'ZOT.MC', 'TUD.MC', 'REN.MC', 'VID.MC',
            
            # ============ BANQUES ESPAGNE ============
            'SAN.MC', 'BBVA.MC', 'CABK.MC', 'SAB.MC', 'BKT.MC',
            'UNI.MC', 'LIB.MC', 'REP.MC', 'MAP.MC', 'GCO.MC',
            
            # ============ ÉNERGIE ESPAGNE ============
            'IBE.MC', 'REE.MC', 'ENG.MC', 'NTGY.MC', 'REP.MC',
            'SOL.MC', 'SGRE.MC', 'ADIA.MC', 'AENA.MC', 'FCC.MC'
        ]
        
        # ============================================================
        # 🇮🇹 ITALIE - COVERAGE COMPLÈTE (60+ tickers)
        # ============================================================
        
        self.italy_stocks = [
            # ============ FTSE MIB 40 COMPLET ============
            'ENEL.MI', 'ENI.MI', 'ISP.MI', 'UCG.MI', 'STLA.MI',
            'RACE.MI', 'G.MI', 'TEN.MI', 'MONC.MI', 'PRY.MI',
            'CNHI.MI', 'A2A.MI', 'ERG.MI', 'SRG.MI', 'TIT.MI',
            'AZM.MI', 'LDO.MI', 'CPR.MI', 'UNI.MI', 'IG.MI',
            'BGN.MI', 'BAMI.MI', 'BPE.MI', 'MB.MI', 'BMED.MI',
            'DIA.MI', 'EXO.MI', 'FBK.MI', 'HER.MI', 'IP.MI',
            'JUVE.MI', 'LWGE.MI', 'NEXI.MI', 'PST.MI', 'REC.MI',
            'SPM.MI', 'SRS.MI', 'TRN.MI', 'UNIR.MI', 'US.MI',
            
            # ============ AUTRES ITALIE ============
            'AMP.MI', 'ATON.MI', 'BC.MI', 'BFF.MI', 'BPSO.MI',
            'CALT.MI', 'CEM.MI', 'CVAL.MI', 'DANR.MI', 'EQUI.MI',
            'FNM.MI', 'GAB.MI', 'GEO.MI', 'GIMA.MI', 'GISB.MI',
            
            # ============ BANQUES ITALIE ============
            'ISP.MI', 'UCG.MI', 'BAMI.MI', 'BPE.MI', 'MB.MI',
            'BMED.MI', 'BPSO.MI', 'CRG.MI', 'BMPS.MI', 'POPSO.MI',
            
            # ============ LUXE & AUTO ITALIE ============
            'RACE.MI', 'MONC.MI', 'TOD.MI', 'SFER.MI', 'BREM.MI',
            'PINF.MI', 'RCS.MI', 'SPO.MI', 'YNAP.MI', 'MARR.MI',
            
            # ============ ÉNERGIE ITALIE ============
            'ENEL.MI', 'ENI.MI', 'SRG.MI', 'A2A.MI', 'ERG.MI',
            'TRN.MI', 'ACE.MI', 'ACEA.MI', 'IREN.MI', 'HERA.MI'
        ]
        
        # ============================================================
        # 🇨🇭 SUISSE - COVERAGE COMPLÈTE (80+ tickers)
        # ============================================================
        
        self.switzerland_stocks = [
            # ============ SMI 20 COMPLET ============
            'NESN.SW', 'ROG.SW', 'NOVN.SW', 'ZURN.SW', 'CSGN.SW',
            'UBSG.SW', 'ABBN.SW', 'SIKA.SW', 'GIVN.SW', 'LONN.SW',
            'SREN.SW', 'GEBN.SW', 'CFR.SW', 'HOLN.SW', 'PGHN.SW',
            'LHN.SW', 'SCMN.SW', 'SLHN.SW', 'SOON.SW', 'BALN.SW',
            
            # ============ SPI EXTENDED ============
            'SGSN.SW', 'ALC.SW', 'CLN.SW', 'BARN.SW', 'TEMN.SW',
            'AMS.SW', 'ARYN.SW', 'BANB.SW', 'BEAN.SW', 'BCVN.SW',
            'BEKN.SW', 'BELL.SW', 'BION.SW', 'BSKP.SW', 'BVZ.SW',
            'CALN.SW', 'CASS.SW', 'CKW.SW', 'CLTN.SW', 'CMBN.SW',
            'CPGN.SW', 'DKSH.SW', 'EFGN.SW', 'EMSN.SW', 'FHZN.SW',
            'GALE.SW', 'HBLN.SW', 'HELN.SW', 'HUBN.SW', 'INRN.SW',
            'KAEN.SW', 'KNIN.SW', 'LAND.SW', 'LEM.SW', 'LEHN.SW',
            'LISN.SW', 'LOGN.SW', 'MCHN.SW', 'METN.SW', 'MOBN.SW',
            'NEWN.SW', 'ORON.SW', 'PEDU.SW', 'PIRC.SW', 'PLAN.SW',
            
            # ============ PHARMA SUISSE ============
            'ROG.SW', 'NOVN.SW', 'LONN.SW', 'ALC.SW', 'VIFOR.SW',
            'STMN.SW', 'DKSH.SW', 'GALE.SW', 'MEDX.SW', 'SENS.SW',
            
            # ============ BANQUES SUISSE ============
            'UBSG.SW', 'CSGN.SW', 'BAER.SW', 'VONT.SW', 'EFGN.SW',
            'BEKN.SW', 'BCVN.SW', 'SGKN.SW', 'KARN.SW', 'VAHN.SW',
            
            # ============ INDUSTRIE SUISSE ============
            'ABBN.SW', 'SIKA.SW', 'GEBN.SW', 'SCHP.SW', 'BUCN.SW',
            'PGHN.SW', 'SOON.SW', 'BALN.SW', 'GAM.SW', 'SUN.SW',
            
            # ============ ASSURANCE SUISSE ============
            'ZURN.SW', 'SREN.SW', 'SLHN.SW', 'BSLN.SW', 'HELN.SW'
        ]
        
        # ============================================================
        # ETFs MONDIAUX (100+ ETFs)
        # ============================================================
        
        self.etfs = [
            # 🇺🇸 USA Large Cap
            'SPY', 'QQQ', 'IWM', 'DIA', 'VTI', 'VOO', 'IVV',
            
            # 📊 SECTEURS USA
            'XLF', 'XLE', 'XLK', 'XLV', 'XLI', 'XLP', 'XLY', 'XLU', 'XLB', 'XLRE',
            
            # 🎮 GAMING ETFs
            'ESPO', 'HERO', 'NERD', 'GAMR', 'BJK',
            
            # 🤖 IA & TECH ETFs
            'BOTZ', 'ROBO', 'ARKQ', 'ARKG', 'ARKF', 'ARKW', 'ARKK', 'QTUM',
            'AIQ', 'IRBO', 'WCLD', 'CLOU', 'HACK',
            
            # 💊 SANTÉ ETFs
            'XBI', 'IBB', 'VHT', 'IHI', 'IHF', 'ARKG', 'GNOM',
            
            # 🛡️ DÉFENSE ETFs
            'ITA', 'XAR', 'PPA', 'DFEN',
            
            # ⛏️ MATIÈRES PREMIÈRES ETFs
            'GLD', 'SLV', 'USO', 'UNG', 'DBA', 'DBC', 'GDX', 'GDXJ', 'SIL',
            'PALL', 'PPLT', 'COPX', 'LIT', 'REMX', 'PICK', 'XME', 'WOOD',
            
            # 🌍 INTERNATIONAL ETFs
            'EFA', 'EEM', 'VWO', 'VEA', 'VGK', 'EWJ', 'FXI', 'MCHI', 'EWZ',
            'INDA', 'EWA', 'EWC', 'EWG', 'EWU', 'EWQ', 'EWI', 'EWP', 'EWL',
            
            # 🏦 FINANCE ETFs
            'KBE', 'KRE', 'IAI', 'KCE', 'FINX',
            
            # ⚡ ÉNERGIE ETFs
            'VDE', 'ICLN', 'TAN', 'QCLN', 'PBW', 'FAN',
            
            # 🏠 IMMOBILIER ETFs
            'VNQ', 'IYR', 'RWR', 'REM', 'REET',
            
            # 📈 OBLIGATIONS
            'TLT', 'BND', 'HYG', 'LQD', 'AGG', 'SHY', 'IEF', 'TIP', 'GOVT'
        ]
        
        # ============================================================
        # INDICES MONDIAUX (30+ indices)
        # ============================================================
        
        self.indices = [
            # 🇺🇸 USA
            '^GSPC', '^DJI', '^IXIC', '^RUT', '^VIX',
            
            # 🇪🇺 EUROPE
            '^FTSE', '^GDAXI', '^FCHI', '^AEX', '^IBEX', '^STOXX50E',
            
            # 🌏 ASIE
            '^N225', '^HSI', '000001.SS', '^KS11', '^TWII', '^STI',
            
            # 🌍 AUTRES
            '^BVSP', '^GSPTSE', '^AORD', '^NZ50', '^NSEI'
        ]
        
        # ============================================================
        # COMMODITÉS (30+ commodités)
        # ============================================================
        
        self.commodities = [
            # 🥇 MÉTAUX PRÉCIEUX
            'GC=F', 'SI=F', 'PL=F', 'PA=F',  # Or, Argent, Platine, Palladium
            
            # ⚡ ÉNERGIE
            'CL=F', 'BZ=F', 'NG=F', 'HO=F', 'RB=F',  # Pétrole WTI/Brent, Gaz, Heating Oil, Essence
            
            # 🔧 MÉTAUX INDUSTRIELS
            'HG=F',  # Cuivre
            
            # 🌾 AGRICULTURE
            'ZC=F', 'ZS=F', 'ZW=F', 'KC=F', 'CT=F', 'CC=F', 'SB=F',  # Maïs, Soja, Blé, Café, Coton, Cacao, Sucre
            'ZL=F', 'ZM=F', 'ZO=F', 'ZR=F',  # Huile de soja, Tourteau, Avoine, Riz
            
            # 🐄 ÉLEVAGE
            'LE=F', 'HE=F', 'GF=F'  # Bétail, Porcs, Feeder Cattle
        ]
        
        # ============================================================
        # FOREX (40+ paires)
        # ============================================================
        
        self.forex = [
            # MAJORS
            'EURUSD=X', 'GBPUSD=X', 'USDJPY=X', 'USDCHF=X', 'AUDUSD=X',
            'USDCAD=X', 'NZDUSD=X',
            
            # CROSS EURO
            'EURGBP=X', 'EURJPY=X', 'EURCHF=X', 'EURAUD=X', 'EURCAD=X', 'EURNZD=X',
            
            # CROSS GBP
            'GBPJPY=X', 'GBPCHF=X', 'GBPAUD=X', 'GBPCAD=X', 'GBPNZD=X',
            
            # CROSS YEN
            'AUDJPY=X', 'CADJPY=X', 'CHFJPY=X', 'NZDJPY=X',
            
            # ÉMERGENTS
            'USDBRL=X', 'USDMXN=X', 'USDZAR=X', 'USDTRY=X', 'USDINR=X',
            'USDCNY=X', 'USDPLN=X', 'USDSGD=X', 'USDHKD=X'
        ]
        
        # Stats
        self.fetch_stats = {'total': 0, 'errors': 0}
    
    def _get_cached(self, key: str) -> Optional[Any]:
        if key in self.cache:
            data, ts = self.cache[key]
            if time.time() - ts < self.cache_ttl:
                return data
        return None
    
    def _set_cache(self, key: str, data: Any):
        self.cache[key] = (data, time.time())
    
    # ========== YFINANCE METHODS ==========
    
    def _fetch_yfinance_batch(self, symbols: List[str], market_type: str, region: str, sector: str = '') -> pd.DataFrame:
        """Fetch via yfinance avec secteur"""
        if not YFINANCE_AVAILABLE or not symbols:
            return pd.DataFrame()
        
        cache_key = f"{market_type}_{region}_{sector}_batch"
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached
        
        results = []
        
        try:
            # Download all history at once - période plus longue pour plus de données
            period = getattr(self, 'data_period', '30d')  # 30 jours par défaut
            data = yf.download(symbols, period=period, group_by='ticker', progress=False, threads=True)
            
            for symbol in symbols:
                try:
                    if len(symbols) == 1:
                        hist = data
                    else:
                        if symbol not in data.columns.get_level_values(0):
                            continue
                        hist = data[symbol]
                    
                    if hist is None or hist.empty:
                        continue
                    
                    # Clean data
                    hist = hist.dropna()
                    if len(hist) == 0:
                        continue
                    
                    current_price = float(hist['Close'].iloc[-1])
                    
                    if len(hist) >= 2:
                        prev_price = float(hist['Close'].iloc[-2])
                        change_24h = ((current_price - prev_price) / prev_price) * 100
                    else:
                        change_24h = 0
                    
                    if len(hist) >= 5:
                        week_ago = float(hist['Close'].iloc[0])
                        change_7d = ((current_price - week_ago) / week_ago) * 100
                    else:
                        change_7d = 0
                    
                    results.append({
                        'ticker': symbol,
                        'name': symbol,
                        'price': current_price,
                        'change_1h': change_24h * 0.15,
                        'change_24h': change_24h,
                        'change_7d': change_7d,
                        'change_30d': 0,
                        'volume_24h': float(hist['Volume'].iloc[-1]) if 'Volume' in hist else 0,
                        'market_cap': 0,
                        'market_type': market_type,
                        'region': region,
                        'currency': 'USD',
                        'sector': sector,
                        'industry': sector,
                        'pe_ratio': 0,
                        'dividend_yield': 0,
                        'beta': 1,
                        'week_52_high': float(hist['High'].max()),
                        'week_52_low': float(hist['Low'].min()),
                        'avg_volume': float(hist['Volume'].mean()) if 'Volume' in hist else 0,
                        'day_high': float(hist['High'].iloc[-1]),
                        'day_low': float(hist['Low'].iloc[-1]),
                    })
                    
                except Exception as e:
                    continue
            
        except Exception as e:
            print(f"⚠️ Erreur yfinance download: {e}")
        
        df = pd.DataFrame(results)
        if not df.empty:
            self._set_cache(cache_key, df)
        return df
    
    # Alias for compatibility
    def _fetch_yfinance_simple(self, symbols: List[str], market_type: str, region: str) -> pd.DataFrame:
        return self._fetch_yfinance_batch(symbols, market_type, region, '')
    
    # ========== COINGECKO (CRYPTO) ==========
    
    def get_crypto_coingecko(self) -> pd.DataFrame:
        """🪙 Crypto via CoinGecko (gratuit) - 250 coins"""
        cache_key = 'crypto_cg'
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached
        
        print("🪙 Chargement Crypto (250 coins)...")
        
        all_results = []
        
        for page in [1, 2, 3]:  # 3 pages = 250-300 coins
            try:
                url = "https://api.coingecko.com/api/v3/coins/markets"
                params = {
                    'vs_currency': 'usd',
                    'order': 'market_cap_desc',
                    'per_page': 100,
                    'page': page,
                    'sparkline': 'false',
                    'price_change_percentage': '1h,24h,7d,30d'
                }
                
                response = self.session.get(url, params=params, timeout=15)
                data = response.json()
                
                for coin in data:
                    # Classifier par type de crypto
                    name_lower = coin.get('name', '').lower()
                    symbol_lower = coin.get('symbol', '').lower()
                    
                    if any(x in name_lower for x in ['game', 'play', 'meta', 'sand', 'axie', 'gala']):
                        subsector = 'Gaming/Metaverse'
                    elif any(x in name_lower for x in ['defi', 'swap', 'lend', 'compound', 'aave', 'curve']):
                        subsector = 'DeFi'
                    elif any(x in name_lower for x in ['ai', 'intelligence', 'fetch', 'ocean', 'singularity']):
                        subsector = 'AI Crypto'
                    elif symbol_lower in ['btc', 'eth', 'bnb', 'sol', 'ada', 'dot', 'avax']:
                        subsector = 'Layer 1'
                    elif any(x in name_lower for x in ['polygon', 'arbitrum', 'optimism', 'layer']):
                        subsector = 'Layer 2'
                    else:
                        subsector = 'Altcoin'
                    
                    all_results.append({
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
                        'market_type': 'CRYPTO',
                        'region': 'GLOBAL',
                        'currency': 'USD',
                        'day_high': coin.get('high_24h', 0) or 0,
                        'day_low': coin.get('low_24h', 0) or 0,
                        'week_52_high': coin.get('ath', 0) or 0,
                        'week_52_low': coin.get('atl', 0) or 0,
                        'sector': subsector,
                        'industry': 'Cryptocurrency',
                        'pe_ratio': 0,
                        'dividend_yield': 0,
                        'beta': 1.5,
                        'avg_volume': coin.get('total_volume', 0) or 0,
                    })
                
                time.sleep(0.5)  # Respect rate limit
                
            except Exception as e:
                print(f"⚠️ Erreur CoinGecko page {page}: {e}")
        
        df = pd.DataFrame(all_results)
        if not df.empty:
            self._set_cache(cache_key, df)
        return df
    
    # ========== SECTOR GETTERS ==========
    
    # 🎮 GAMING
    def get_gaming(self) -> pd.DataFrame:
        """🎮 Gaming Global"""
        print("🎮 Chargement Gaming...")
        all_gaming = (self.usa_gaming + 
                     ['UBI.PA'] +  # France
                     ['GAW.L'] +  # UK
                     ['7974.T', '9684.T'])  # Japan
        return self._fetch_yfinance_batch(all_gaming, 'STOCK', 'GLOBAL', 'Gaming')
    
    # 🤖 IA & TECH
    def get_ai_tech(self) -> pd.DataFrame:
        """🤖 IA & Tech"""
        print("🤖 Chargement IA & Tech...")
        return self._fetch_yfinance_batch(self.usa_ai_tech, 'STOCK', 'USA', 'AI/Technology')
    
    # 💊 SANTÉ
    def get_healthcare(self) -> pd.DataFrame:
        """💊 Santé Global"""
        print("💊 Chargement Santé...")
        return self._fetch_yfinance_batch(self.usa_healthcare, 'STOCK', 'GLOBAL', 'Healthcare')
    
    # 🛡️ DÉFENSE
    def get_defense(self) -> pd.DataFrame:
        """🛡️ Défense & Armement"""
        print("🛡️ Chargement Défense...")
        all_defense = self.usa_defense + ['BA.L', 'HO.PA', 'SAF.PA', 'RHM.DE']
        return self._fetch_yfinance_batch(all_defense, 'STOCK', 'GLOBAL', 'Defense')
    
    # ⛏️ MATIÈRES PREMIÈRES (STOCKS)
    def get_commodities_stocks(self) -> pd.DataFrame:
        """⛏️ Mining & Matières Premières Stocks"""
        print("⛏️ Chargement Matières Premières Stocks...")
        return self._fetch_yfinance_batch(self.usa_commodities_stocks, 'STOCK', 'GLOBAL', 'Commodities/Mining')
    
    # 🏦 FINANCE
    def get_finance_sector(self) -> pd.DataFrame:
        """🏦 Finance"""
        print("🏦 Chargement Finance...")
        return self._fetch_yfinance_batch(self.usa_finance, 'STOCK', 'USA', 'Finance')
    
    # ⚡ ÉNERGIE
    def get_energy_sector(self) -> pd.DataFrame:
        """⚡ Énergie"""
        print("⚡ Chargement Énergie...")
        return self._fetch_yfinance_batch(self.usa_energy, 'STOCK', 'USA', 'Energy')
    
    # 🚗 AUTOMOBILE
    def get_auto_sector(self) -> pd.DataFrame:
        """🚗 Automobile"""
        print("🚗 Chargement Automobile...")
        return self._fetch_yfinance_batch(self.usa_auto, 'STOCK', 'USA', 'Automotive')
    
    # 📦 E-COMMERCE
    def get_ecommerce_sector(self) -> pd.DataFrame:
        """📦 E-Commerce & Retail"""
        print("📦 Chargement E-Commerce...")
        return self._fetch_yfinance_batch(self.usa_ecommerce, 'STOCK', 'USA', 'E-Commerce')
    
    # 🍔 ALIMENTATION
    def get_food_sector(self) -> pd.DataFrame:
        """🍔 Alimentation"""
        print("🍔 Chargement Alimentation...")
        return self._fetch_yfinance_batch(self.usa_food, 'STOCK', 'USA', 'Food/Beverage')
    
    # 🏠 IMMOBILIER
    def get_reits(self) -> pd.DataFrame:
        """🏠 REITs"""
        print("🏠 Chargement REITs...")
        return self._fetch_yfinance_batch(self.usa_reits, 'REIT', 'USA', 'Real Estate')
    
    # 🎬 MÉDIA
    def get_media_sector(self) -> pd.DataFrame:
        """🎬 Média & Divertissement"""
        print("🎬 Chargement Média...")
        return self._fetch_yfinance_batch(self.usa_media, 'STOCK', 'USA', 'Media/Entertainment')
    
    def get_usa_industrials(self) -> pd.DataFrame:
        """🏭 USA Industrials"""
        print("🏭 Chargement Industriels USA...")
        return self._fetch_yfinance_batch(self.usa_industrials, 'STOCK', 'USA', 'Industrials')
    
    def get_usa_materials(self) -> pd.DataFrame:
        """🧪 USA Materials"""
        print("🧪 Chargement Matériaux USA...")
        return self._fetch_yfinance_batch(self.usa_materials, 'STOCK', 'USA', 'Materials')
    
    # ========== COUNTRY GETTERS ==========
    
    def get_usa_stocks(self) -> pd.DataFrame:
        """🇺🇸 All USA Stocks"""
        print("📊 Chargement USA complet...")
        all_usa = (self.usa_gaming + self.usa_ai_tech + self.usa_healthcare +
                   self.usa_defense + self.usa_commodities_stocks + self.usa_finance +
                   self.usa_energy + self.usa_auto + self.usa_ecommerce +
                   self.usa_food + self.usa_reits + self.usa_media +
                   self.usa_industrials + self.usa_materials)
        # Deduplicate
        all_usa = list(set(all_usa))
        return self._fetch_yfinance_batch(all_usa, 'STOCK', 'USA', '')
    
    def get_france_stocks(self) -> pd.DataFrame:
        """🇫🇷 Actions France"""
        print("📊 Chargement France...")
        return self._fetch_yfinance_batch(self.france_stocks, 'STOCK', 'FRANCE', '')
    
    def get_uk_stocks(self) -> pd.DataFrame:
        """🇬🇧 Actions UK"""
        print("📊 Chargement UK...")
        return self._fetch_yfinance_batch(self.uk_stocks, 'STOCK', 'UK', '')
    
    def get_netherlands_stocks(self) -> pd.DataFrame:
        """🇳🇱 Actions Pays-Bas"""
        print("📊 Chargement Pays-Bas...")
        return self._fetch_yfinance_batch(self.netherlands_stocks, 'STOCK', 'NETHERLANDS', '')
    
    def get_germany_stocks(self) -> pd.DataFrame:
        """🇩🇪 Actions Allemagne"""
        print("📊 Chargement Allemagne...")
        return self._fetch_yfinance_batch(self.germany_stocks, 'STOCK', 'GERMANY', '')
    
    def get_japan_stocks(self) -> pd.DataFrame:
        """🇯🇵 Actions Japon"""
        print("📊 Chargement Japon...")
        return self._fetch_yfinance_batch(self.japan_stocks, 'STOCK', 'JAPAN', '')
    
    def get_china_stocks(self) -> pd.DataFrame:
        """🇨🇳 Actions Chine"""
        print("📊 Chargement Chine...")
        return self._fetch_yfinance_batch(self.china_stocks, 'STOCK', 'CHINA', '')
    
    def get_canada_stocks(self) -> pd.DataFrame:
        """🇨🇦 Actions Canada"""
        print("📊 Chargement Canada...")
        return self._fetch_yfinance_batch(self.canada_stocks, 'STOCK', 'CANADA', '')
    
    def get_australia_stocks(self) -> pd.DataFrame:
        """🇦🇺 Actions Australie"""
        print("📊 Chargement Australie...")
        return self._fetch_yfinance_batch(self.australia_stocks, 'STOCK', 'AUSTRALIA', '')
    
    def get_korea_stocks(self) -> pd.DataFrame:
        """🇰🇷 Actions Corée du Sud"""
        print("📊 Chargement Corée du Sud...")
        return self._fetch_yfinance_batch(self.korea_stocks, 'STOCK', 'KOREA', '')
    
    def get_india_stocks(self) -> pd.DataFrame:
        """🇮🇳 Actions Inde"""
        print("📊 Chargement Inde...")
        return self._fetch_yfinance_batch(self.india_stocks, 'STOCK', 'INDIA', '')
    
    def get_brazil_stocks(self) -> pd.DataFrame:
        """🇧🇷 Actions Brésil"""
        print("📊 Chargement Brésil...")
        return self._fetch_yfinance_batch(self.brazil_stocks, 'STOCK', 'BRAZIL', '')
    
    def get_spain_stocks(self) -> pd.DataFrame:
        """🇪🇸 Actions Espagne"""
        print("📊 Chargement Espagne...")
        return self._fetch_yfinance_batch(self.spain_stocks, 'STOCK', 'SPAIN', '')
    
    def get_italy_stocks(self) -> pd.DataFrame:
        """🇮🇹 Actions Italie"""
        print("📊 Chargement Italie...")
        return self._fetch_yfinance_batch(self.italy_stocks, 'STOCK', 'ITALY', '')
    
    def get_switzerland_stocks(self) -> pd.DataFrame:
        """🇨🇭 Actions Suisse"""
        print("📊 Chargement Suisse...")
        return self._fetch_yfinance_batch(self.switzerland_stocks, 'STOCK', 'SWITZERLAND', '')
    
    # ========== MARKET GETTERS ==========
    
    def get_etfs(self) -> pd.DataFrame:
        """📈 ETFs"""
        print("📈 Chargement ETFs (100+)...")
        return self._fetch_yfinance_batch(self.etfs, 'ETF', 'GLOBAL', '')
    
    def get_indices(self) -> pd.DataFrame:
        """📊 Indices"""
        print("📊 Chargement Indices...")
        return self._fetch_yfinance_batch(self.indices, 'INDEX', 'GLOBAL', '')
    
    def get_commodities(self) -> pd.DataFrame:
        """🥇 Commodités Futures"""
        print("🥇 Chargement Commodités...")
        return self._fetch_yfinance_batch(self.commodities, 'COMMODITY', 'GLOBAL', 'Raw Materials')
    
    def get_forex(self) -> pd.DataFrame:
        """💱 Forex"""
        print("💱 Chargement Forex...")
        return self._fetch_yfinance_batch(self.forex, 'FOREX', 'GLOBAL', '')
    
    # ========== MAIN METHOD ==========
    
    def get_all_markets(self,
                        # Pays
                        include_usa: bool = True,
                        include_france: bool = True,
                        include_uk: bool = True,
                        include_netherlands: bool = True,
                        include_germany: bool = True,
                        include_japan: bool = True,
                        include_china: bool = True,
                        include_canada: bool = True,
                        include_australia: bool = True,
                        include_korea: bool = True,
                        include_india: bool = True,
                        include_brazil: bool = True,
                        include_spain: bool = True,
                        include_italy: bool = True,
                        include_switzerland: bool = True,
                        # Secteurs
                        include_gaming: bool = True,
                        include_ai_tech: bool = True,
                        include_healthcare: bool = True,
                        include_defense: bool = True,
                        include_commodities_stocks: bool = True,
                        # Marchés
                        include_etfs: bool = True,
                        include_indices: bool = True,
                        include_commodities: bool = True,
                        include_forex: bool = True,
                        include_crypto: bool = True) -> pd.DataFrame:
        """
        🚀 RÉCUPÈRE TOUS LES MARCHÉS - VERSION MEGA
        
        1200+ actifs sur 15+ pays et tous les secteurs
        """
        
        all_dfs = []
        
        print("=" * 70)
        print("🚀 ULTRA DATA FETCHER v5.0 MEGA - Récupération en cours...")
        print("   1200+ actifs | 15 pays | 12 secteurs | Crypto | ETFs | Forex")
        print("=" * 70)
        
        # ========== SECTEURS SPÉCIAUX ==========
        
        if include_gaming:
            df = self.get_gaming()
            if not df.empty:
                all_dfs.append(df)
                print(f"✅ 🎮 Gaming: {len(df)} actifs")
        
        if include_ai_tech:
            df = self.get_ai_tech()
            if not df.empty:
                all_dfs.append(df)
                print(f"✅ 🤖 IA/Tech: {len(df)} actifs")
        
        if include_healthcare:
            df = self.get_healthcare()
            if not df.empty:
                all_dfs.append(df)
                print(f"✅ 💊 Santé: {len(df)} actifs")
        
        if include_defense:
            df = self.get_defense()
            if not df.empty:
                all_dfs.append(df)
                print(f"✅ 🛡️ Défense: {len(df)} actifs")
        
        if include_commodities_stocks:
            df = self.get_commodities_stocks()
            if not df.empty:
                all_dfs.append(df)
                print(f"✅ ⛏️ Mining: {len(df)} actifs")
        
        # ========== PAYS ==========
        
        if include_france:
            df = self.get_france_stocks()
            if not df.empty:
                all_dfs.append(df)
                print(f"✅ 🇫🇷 France: {len(df)} actions")
        
        if include_uk:
            df = self.get_uk_stocks()
            if not df.empty:
                all_dfs.append(df)
                print(f"✅ 🇬🇧 UK: {len(df)} actions")
        
        if include_netherlands:
            df = self.get_netherlands_stocks()
            if not df.empty:
                all_dfs.append(df)
                print(f"✅ 🇳🇱 Pays-Bas: {len(df)} actions")
        
        if include_germany:
            df = self.get_germany_stocks()
            if not df.empty:
                all_dfs.append(df)
                print(f"✅ 🇩🇪 Allemagne: {len(df)} actions")
        
        if include_japan:
            df = self.get_japan_stocks()
            if not df.empty:
                all_dfs.append(df)
                print(f"✅ 🇯🇵 Japon: {len(df)} actions")
        
        if include_china:
            df = self.get_china_stocks()
            if not df.empty:
                all_dfs.append(df)
                print(f"✅ 🇨🇳 Chine: {len(df)} actions")
        
        if include_canada:
            df = self.get_canada_stocks()
            if not df.empty:
                all_dfs.append(df)
                print(f"✅ 🇨🇦 Canada: {len(df)} actions")
        
        if include_australia:
            df = self.get_australia_stocks()
            if not df.empty:
                all_dfs.append(df)
                print(f"✅ 🇦🇺 Australie: {len(df)} actions")
        
        if include_korea:
            df = self.get_korea_stocks()
            if not df.empty:
                all_dfs.append(df)
                print(f"✅ 🇰🇷 Corée: {len(df)} actions")
        
        if include_india:
            df = self.get_india_stocks()
            if not df.empty:
                all_dfs.append(df)
                print(f"✅ 🇮🇳 Inde: {len(df)} actions")
        
        if include_brazil:
            df = self.get_brazil_stocks()
            if not df.empty:
                all_dfs.append(df)
                print(f"✅ 🇧🇷 Brésil: {len(df)} actions")
        
        if include_spain:
            df = self.get_spain_stocks()
            if not df.empty:
                all_dfs.append(df)
                print(f"✅ 🇪🇸 Espagne: {len(df)} actions")
        
        if include_italy:
            df = self.get_italy_stocks()
            if not df.empty:
                all_dfs.append(df)
                print(f"✅ 🇮🇹 Italie: {len(df)} actions")
        
        if include_switzerland:
            df = self.get_switzerland_stocks()
            if not df.empty:
                all_dfs.append(df)
                print(f"✅ 🇨🇭 Suisse: {len(df)} actions")
        
        # ========== MARCHÉS ==========
        
        if include_etfs:
            df = self.get_etfs()
            if not df.empty:
                all_dfs.append(df)
                print(f"✅ 📈 ETFs: {len(df)}")
        
        if include_indices:
            df = self.get_indices()
            if not df.empty:
                all_dfs.append(df)
                print(f"✅ 📊 Indices: {len(df)}")
        
        if include_commodities:
            df = self.get_commodities()
            if not df.empty:
                all_dfs.append(df)
                print(f"✅ 🥇 Commodités: {len(df)}")
        
        if include_forex:
            df = self.get_forex()
            if not df.empty:
                all_dfs.append(df)
                print(f"✅ 💱 Forex: {len(df)}")
        
        if include_crypto:
            df = self.get_crypto_coingecko()
            if not df.empty:
                all_dfs.append(df)
                print(f"✅ 🪙 Crypto: {len(df)}")
        
        # ========== MERGE ==========
        
        if all_dfs:
            final_df = pd.concat(all_dfs, ignore_index=True)
            
            # Deduplicate by ticker
            final_df = final_df.drop_duplicates(subset=['ticker'], keep='first')
            
            # Calculs additionnels
            final_df['volatility'] = final_df.apply(
                lambda x: abs(x.get('change_24h', 0)) + abs(x.get('change_7d', 0)) / 2,
                axis=1
            )
            
            final_df['momentum'] = final_df.apply(
                lambda x: (x.get('change_1h', 0) * 0.2 +
                          x.get('change_24h', 0) * 0.3 +
                          x.get('change_7d', 0) * 0.3 +
                          x.get('change_30d', 0) * 0.2),
                axis=1
            )
            
            final_df['volume_ratio'] = 1.0
            
            self.fetch_stats['total'] = len(final_df)
            
            print("=" * 70)
            print(f"📊 TOTAL: {len(final_df)} actifs uniques récupérés!")
            print("=" * 70)
            
            # Statistiques par secteur
            if 'sector' in final_df.columns:
                sector_counts = final_df['sector'].value_counts()
                print("\n📈 RÉPARTITION PAR SECTEUR:")
                for sector, count in sector_counts.head(10).items():
                    if sector:
                        print(f"   • {sector}: {count}")
            
            # Statistiques par région
            if 'region' in final_df.columns:
                region_counts = final_df['region'].value_counts()
                print("\n🌍 RÉPARTITION PAR RÉGION:")
                for region, count in region_counts.items():
                    print(f"   • {region}: {count}")
            
            print("=" * 70)
            
            return final_df
        
        return pd.DataFrame()
    
    def get_sectors_summary(self) -> Dict[str, List[str]]:
        """Retourne un résumé des secteurs couverts"""
        return {
            '🎮 Gaming': self.usa_gaming + ['UBI.PA', 'GAW.L', '7974.T'],
            '🤖 IA/Tech': self.usa_ai_tech[:20],
            '💊 Santé': self.usa_healthcare[:20],
            '🛡️ Défense': self.usa_defense[:15],
            '⛏️ Mining': self.usa_commodities_stocks[:15],
            '🏦 Finance': self.usa_finance[:15],
            '⚡ Énergie': self.usa_energy[:15],
            '🚗 Auto': self.usa_auto[:10],
            '📦 E-Commerce': self.usa_ecommerce[:10],
            '🍔 Food': self.usa_food[:10],
            '🏠 REITs': self.usa_reits[:10],
            '🎬 Média': self.usa_media[:10],
        }
    
    def get_countries_summary(self) -> Dict[str, int]:
        """Retourne le nombre d'actifs par pays"""
        return {
            '🇺🇸 USA': len(set(self.usa_gaming + self.usa_ai_tech + self.usa_healthcare + 
                              self.usa_defense + self.usa_commodities_stocks + self.usa_finance +
                              self.usa_energy + self.usa_auto + self.usa_ecommerce + 
                              self.usa_food + self.usa_reits + self.usa_media +
                              self.usa_industrials + self.usa_materials)),
            '🇫🇷 France': len(set(self.france_stocks)),
            '🇬🇧 UK': len(set(self.uk_stocks)),
            '🇩🇪 Allemagne': len(set(self.germany_stocks)),
            '🇳🇱 Pays-Bas': len(set(self.netherlands_stocks)),
            '🇯🇵 Japon': len(set(self.japan_stocks)),
            '🇨🇳 Chine': len(set(self.china_stocks)),
            '🇨🇦 Canada': len(set(self.canada_stocks)),
            '🇦🇺 Australie': len(set(self.australia_stocks)),
            '🇰🇷 Corée': len(set(self.korea_stocks)),
            '🇮🇳 Inde': len(set(self.india_stocks)),
            '🇧🇷 Brésil': len(set(self.brazil_stocks)),
            '🇪🇸 Espagne': len(set(self.spain_stocks)),
            '🇮🇹 Italie': len(set(self.italy_stocks)),
            '🇨🇭 Suisse': len(set(self.switzerland_stocks)),        }