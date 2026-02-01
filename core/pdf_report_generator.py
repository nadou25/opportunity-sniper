"""
📄 GÉNÉRATEUR DE RAPPORT PDF EN ARABE
Guide complet de l'application Opportunity Sniper

Contenu:
- Guide d'utilisation (en arabe)
- Explication des modèles ML
- Comment lire les signaux
- Stratégies recommandées

Par Naknak pour Nadir
"""

import os
from datetime import datetime
from typing import Dict, List, Optional

# Check imports
try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch, cm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        PageBreak, Image, ListFlowable, ListItem
    )
    from reportlab.lib.enums import TA_RIGHT, TA_CENTER, TA_LEFT
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False

try:
    from arabic_reshaper import reshape
    from bidi.algorithm import get_display
    HAS_ARABIC = True
except ImportError:
    HAS_ARABIC = False


def arabic_text(text: str) -> str:
    """Convertit le texte arabe pour affichage correct (RTL)"""
    if HAS_ARABIC:
        reshaped = reshape(text)
        return get_display(reshaped)
    return text


class PDFReportGenerator:
    """
    📄 GÉNÉRATEUR DE RAPPORT PDF
    
    Génère un guide complet en arabe avec:
    - Introduction à l'application
    - Guide d'utilisation
    - Explication des modèles ML
    - Interprétation des signaux
    - Stratégies de trading
    """
    
    def __init__(self, output_path: str = "reports"):
        self.output_path = output_path
        os.makedirs(output_path, exist_ok=True)
        
        # Couleurs
        self.colors = {
            'primary': colors.HexColor('#1a73e8'),
            'secondary': colors.HexColor('#34a853'),
            'warning': colors.HexColor('#fbbc04'),
            'danger': colors.HexColor('#ea4335'),
            'dark': colors.HexColor('#202124'),
            'light': colors.HexColor('#f8f9fa'),
            'gold': colors.HexColor('#FFD700'),
        }
        
        # Styles
        self.styles = getSampleStyleSheet()
        self._setup_styles()
        
    def _setup_styles(self):
        """Configure les styles du document"""
        # Titre principal
        self.styles.add(ParagraphStyle(
            name='ArabicTitle',
            fontSize=24,
            textColor=self.colors['primary'],
            alignment=TA_RIGHT,
            spaceAfter=20,
            fontName='Helvetica-Bold'
        ))
        
        # Sous-titre
        self.styles.add(ParagraphStyle(
            name='ArabicSubtitle',
            fontSize=18,
            textColor=self.colors['dark'],
            alignment=TA_RIGHT,
            spaceAfter=12,
            fontName='Helvetica-Bold'
        ))
        
        # Texte normal
        self.styles.add(ParagraphStyle(
            name='ArabicNormal',
            fontSize=12,
            textColor=self.colors['dark'],
            alignment=TA_RIGHT,
            spaceAfter=8,
            leading=18
        ))
        
        # Note importante
        self.styles.add(ParagraphStyle(
            name='ArabicNote',
            fontSize=11,
            textColor=self.colors['warning'],
            alignment=TA_RIGHT,
            spaceAfter=8,
            backColor=colors.HexColor('#fff3cd'),
            borderPadding=10
        ))
        
        # Code/Technical
        self.styles.add(ParagraphStyle(
            name='Technical',
            fontSize=10,
            textColor=colors.HexColor('#2196F3'),
            alignment=TA_LEFT,
            fontName='Courier',
            spaceAfter=6
        ))
    
    def _create_title_page(self, elements: List):
        """Crée la page de titre"""
        elements.append(Spacer(1, 2*inch))
        
        # Titre principal
        title = arabic_text("🎯 دليل استخدام Opportunity Sniper")
        elements.append(Paragraph(title, self.styles['ArabicTitle']))
        
        elements.append(Spacer(1, 0.5*inch))
        
        # Sous-titre
        subtitle = arabic_text("النسخة 5.0 MEGA - قناص الفرص")
        elements.append(Paragraph(subtitle, self.styles['ArabicSubtitle']))
        
        elements.append(Spacer(1, inch))
        
        # Description
        desc = arabic_text("""
        تطبيق متقدم لتحليل الأسواق المالية باستخدام الذكاء الاصطناعي
        
        يشمل:
        • 15 دولة (أمريكا، فرنسا، بريطانيا، ألمانيا، اليابان، الصين...)
        • 12 قطاعاً (ألعاب، ذكاء اصطناعي، صحة، دفاع، تعدين...)
        • أكثر من 1200 أصل مالي
        • 7 نماذج تعلم آلي (5 PPO + 2 DQN)
        • تحليل أخبار متقدم
        • توقع أهداف الربح ووقف الخسارة
        """)
        elements.append(Paragraph(desc, self.styles['ArabicNormal']))
        
        elements.append(Spacer(1, inch))
        
        # Date
        date_text = arabic_text(f"تاريخ الإنشاء: {datetime.now().strftime('%Y-%m-%d')}")
        elements.append(Paragraph(date_text, self.styles['ArabicNormal']))
        
        # Auteur
        author = arabic_text("تم تطويره بواسطة: Naknak لـ Nadir")
        elements.append(Paragraph(author, self.styles['ArabicNormal']))
        
        elements.append(PageBreak())
    
    def _create_toc(self, elements: List):
        """Crée la table des matières"""
        toc_title = arabic_text("📑 فهرس المحتويات")
        elements.append(Paragraph(toc_title, self.styles['ArabicTitle']))
        
        elements.append(Spacer(1, 0.5*inch))
        
        toc_items = [
            ("1. مقدمة عن التطبيق", "Introduction"),
            ("2. كيفية تشغيل التطبيق", "Getting Started"),
            ("3. فهم واجهة المستخدم", "User Interface"),
            ("4. شرح نماذج الذكاء الاصطناعي", "ML Models"),
            ("5. كيفية قراءة الإشارات", "Signal Reading"),
            ("6. فهم TP و SL", "TP/SL Explanation"),
            ("7. تحليل الأخبار", "News Analysis"),
            ("8. استراتيجيات التداول", "Trading Strategies"),
            ("9. إدارة المخاطر", "Risk Management"),
            ("10. الأسئلة الشائعة", "FAQ"),
        ]
        
        for arabic, english in toc_items:
            text = arabic_text(arabic)
            elements.append(Paragraph(f"• {text}", self.styles['ArabicNormal']))
        
        elements.append(PageBreak())
    
    def _section_introduction(self, elements: List):
        """القسم 1: مقدمة"""
        title = arabic_text("1. 🌟 مقدمة عن التطبيق")
        elements.append(Paragraph(title, self.styles['ArabicTitle']))
        
        intro = arabic_text("""
        Opportunity Sniper هو تطبيق متقدم لتحليل الأسواق المالية يستخدم 
        تقنيات الذكاء الاصطناعي والتعلم الآلي لتحديد فرص التداول المحتملة.
        
        🎯 الهدف الرئيسي:
        مساعدة المتداولين على اتخاذ قرارات مدروسة من خلال تحليل البيانات 
        والأخبار والأنماط السعرية.
        
        ⚠️ تنبيه مهم:
        هذا التطبيق أداة مساعدة فقط وليس نصيحة مالية. 
        دائماً قم بأبحاثك الخاصة واستشر مستشاراً مالياً مرخصاً.
        """)
        elements.append(Paragraph(intro, self.styles['ArabicNormal']))
        
        elements.append(Spacer(1, 0.3*inch))
        
        # الميزات
        features_title = arabic_text("✨ الميزات الرئيسية:")
        elements.append(Paragraph(features_title, self.styles['ArabicSubtitle']))
        
        features = [
            "تغطية أكثر من 1200 أصل مالي",
            "15 دولة حول العالم",
            "12 قطاعاً اقتصادياً",
            "7 نماذج ذكاء اصطناعي",
            "تحليل الأخبار في الوقت الحقيقي",
            "حساب آلي لـ TP و SL",
            "مؤشر الثقة لكل إشارة",
        ]
        
        for f in features:
            text = arabic_text(f"• {f}")
            elements.append(Paragraph(text, self.styles['ArabicNormal']))
        
        elements.append(PageBreak())
    
    def _section_getting_started(self, elements: List):
        """القسم 2: كيفية التشغيل"""
        title = arabic_text("2. 🚀 كيفية تشغيل التطبيق")
        elements.append(Paragraph(title, self.styles['ArabicTitle']))
        
        steps = arabic_text("""
        الخطوة 1: تثبيت المتطلبات
        افتح موجه الأوامر (Command Prompt) وانتقل إلى مجلد التطبيق، ثم نفذ:
        """)
        elements.append(Paragraph(steps, self.styles['ArabicNormal']))
        
        elements.append(Paragraph("pip install -r requirements.txt", self.styles['Technical']))
        
        step2 = arabic_text("""
        الخطوة 2: تشغيل التطبيق
        يمكنك النقر مرتين على ملف run.bat أو تنفيذ:
        """)
        elements.append(Paragraph(step2, self.styles['ArabicNormal']))
        
        elements.append(Paragraph("python main.py", self.styles['Technical']))
        
        step3 = arabic_text("""
        الخطوة 3: اختيار الأصول
        • اختر القطاعات التي تريد تحليلها (ألعاب، تكنولوجيا، صحة...)
        • اختر الدول التي تريد متابعتها
        • حدد أنواع الأصول (أسهم، ETF، عملات...)
        
        الخطوة 4: بدء التحليل
        اضغط على زر "تحديث البيانات" لبدء جلب وتحليل البيانات.
        """)
        elements.append(Paragraph(step3, self.styles['ArabicNormal']))
        
        elements.append(PageBreak())
    
    def _section_ui_explanation(self, elements: List):
        """القسم 3: شرح الواجهة"""
        title = arabic_text("3. 🖥️ فهم واجهة المستخدم")
        elements.append(Paragraph(title, self.styles['ArabicTitle']))
        
        tabs = arabic_text("""
        التطبيق يتكون من عدة تبويبات:
        
        📊 تبويب الفرص (Opportunities):
        يعرض جميع الإشارات المكتشفة مع تفاصيلها:
        • اسم الأصل ونوعه
        • القطاع والمنطقة
        • نوع الإشارة (شراء/بيع/انتظار)
        • نسبة الثقة
        • السعر الحالي
        • هدف الربح (TP) ووقف الخسارة (SL)
        • نسبة المخاطرة/العائد
        • تقييم كل نموذج ML
        
        ⚙️ تبويب الإعدادات (Configuration):
        • اختيار القطاعات والدول
        • تحديد أنواع الأصول
        • ضبط معايير التصفية
        
        📈 تبويب نماذج ML:
        يعرض تفاصيل كل نموذج وتقييماته
        """)
        elements.append(Paragraph(tabs, self.styles['ArabicNormal']))
        
        elements.append(PageBreak())
    
    def _section_ml_models(self, elements: List):
        """القسم 4: شرح نماذج ML"""
        title = arabic_text("4. 🧠 شرح نماذج الذكاء الاصطناعي")
        elements.append(Paragraph(title, self.styles['ArabicTitle']))
        
        intro = arabic_text("""
        التطبيق يستخدم 7 نماذج ذكاء اصطناعي مختلفة تعمل معاً:
        """)
        elements.append(Paragraph(intro, self.styles['ArabicNormal']))
        
        # PPO Models
        ppo_title = arabic_text("🔷 نماذج PPO (خمسة نماذج):")
        elements.append(Paragraph(ppo_title, self.styles['ArabicSubtitle']))
        
        ppo_desc = arabic_text("""
        PPO = Proximal Policy Optimization
        هي خوارزمية تعلم معزز (Reinforcement Learning) متقدمة.
        
        كل نموذج PPO متخصص في جانب معين:
        
        PPO-1 (Trend Hunter):
        متخصص في اكتشاف الاتجاهات طويلة المدى
        يحلل: المتوسطات المتحركة، MACD، اتجاه السعر
        
        PPO-2 (Momentum Master):
        متخصص في قياس قوة الزخم
        يحلل: RSI، Stochastic، معدل التغير
        
        PPO-3 (Volatility Expert):
        متخصص في تحليل التقلبات
        يحلل: ATR، Bollinger Bands، نطاق التداول
        
        PPO-4 (Pattern Recognition):
        متخصص في التعرف على الأنماط
        يحلل: أنماط الشموع، مستويات الدعم/المقاومة
        
        PPO-5 (Risk Assessor):
        متخصص في تقييم المخاطر
        يحلل: السيولة، الفجوات السعرية، التقلب
        """)
        elements.append(Paragraph(ppo_desc, self.styles['ArabicNormal']))
        
        elements.append(Spacer(1, 0.3*inch))
        
        # DQN Models
        dqn_title = arabic_text("🔶 نماذج DQN (نموذجان):")
        elements.append(Paragraph(dqn_title, self.styles['ArabicSubtitle']))
        
        dqn_desc = arabic_text("""
        DQN = Deep Q-Network
        شبكة عصبية عميقة لاتخاذ القرارات.
        
        DQN-1 (Entry Optimizer):
        متخصص في تحديد أفضل نقاط الدخول
        يقيم: توقيت الدخول، نسبة النجاح المتوقعة
        
        DQN-2 (Exit Strategist):
        متخصص في تحديد نقاط الخروج المثلى
        يقيم: أفضل وقت للخروج، تعظيم الربح
        """)
        elements.append(Paragraph(dqn_desc, self.styles['ArabicNormal']))
        
        elements.append(Spacer(1, 0.3*inch))
        
        # كيف تعمل معاً
        ensemble_title = arabic_text("🔗 كيف تعمل النماذج معاً:")
        elements.append(Paragraph(ensemble_title, self.styles['ArabicSubtitle']))
        
        ensemble_desc = arabic_text("""
        النظام يستخدم تقنية "التجميع" (Ensemble):
        
        1. كل نموذج يعطي تقييمه المستقل
        2. يتم حساب المتوسط المرجح
        3. النماذج الأكثر دقة لها وزن أعلى
        4. النتيجة النهائية تجمع آراء جميع النماذج
        
        مثال:
        إذا 5 نماذج تقول "شراء" و 2 تقولان "انتظار"
        → الإشارة النهائية: شراء بثقة متوسطة-عالية
        """)
        elements.append(Paragraph(ensemble_desc, self.styles['ArabicNormal']))
        
        elements.append(PageBreak())
    
    def _section_signals(self, elements: List):
        """القسم 5: قراءة الإشارات"""
        title = arabic_text("5. 📊 كيفية قراءة الإشارات")
        elements.append(Paragraph(title, self.styles['ArabicTitle']))
        
        signals_desc = arabic_text("""
        أنواع الإشارات:
        
        🚀 شراء قوي (STRONG BUY):
        • ثقة عالية جداً (> 80%)
        • جميع النماذج متفقة
        • الزخم قوي وإيجابي
        
        📈 شراء (BUY):
        • ثقة جيدة (60-80%)
        • أغلب النماذج إيجابية
        • مؤشرات فنية داعمة
        
        ⏸️ انتظار (HOLD):
        • السوق غير واضح
        • النماذج غير متفقة
        • من الأفضل الانتظار
        
        📉 بيع (SELL):
        • إشارات سلبية واضحة
        • يُنصح بتقليص المراكز
        
        🔻 بيع قوي (STRONG SELL):
        • تحذير عالي
        • يُنصح بالخروج فوراً
        """)
        elements.append(Paragraph(signals_desc, self.styles['ArabicNormal']))
        
        elements.append(Spacer(1, 0.3*inch))
        
        # نسبة الثقة
        conf_title = arabic_text("📊 فهم نسبة الثقة:")
        elements.append(Paragraph(conf_title, self.styles['ArabicSubtitle']))
        
        conf_desc = arabic_text("""
        نسبة الثقة تعني:
        
        90%+ : إشارة قوية جداً، نادرة الحدوث
        80-90% : إشارة قوية، فرصة جيدة
        70-80% : إشارة جيدة، تحتاج تأكيد
        60-70% : إشارة متوسطة، كن حذراً
        < 60% : إشارة ضعيفة، تجنبها غالباً
        
        ⚠️ ملاحظة مهمة:
        حتى الإشارات بثقة 90%+ قد تفشل!
        دائماً استخدم وقف الخسارة.
        """)
        elements.append(Paragraph(conf_desc, self.styles['ArabicNormal']))
        
        elements.append(PageBreak())
    
    def _section_tp_sl(self, elements: List):
        """القسم 6: TP و SL"""
        title = arabic_text("6. 🎯 فهم هدف الربح (TP) ووقف الخسارة (SL)")
        elements.append(Paragraph(title, self.styles['ArabicTitle']))
        
        tpsl_desc = arabic_text("""
        ما هو TP (Take Profit)؟
        هو السعر المستهدف الذي تريد البيع عنده لجني الأرباح.
        
        ما هو SL (Stop Loss)؟
        هو السعر الذي تريد البيع عنده لتحديد الخسارة.
        
        كيف يحسبهما التطبيق؟
        
        1. تحليل التقلب (ATR):
        يقيس متوسط حركة السعر اليومية
        TP = السعر + (ATR × معامل)
        SL = السعر - (ATR × معامل)
        
        2. مستويات الدعم والمقاومة:
        يحدد مناطق السعر المهمة تاريخياً
        
        3. مستويات فيبوناتشي:
        يستخدم نسب فيبوناتشي الذهبية
        (23.6%, 38.2%, 50%, 61.8%, 78.6%)
        
        4. الشبكة العصبية:
        تتعلم من البيانات التاريخية
        """)
        elements.append(Paragraph(tpsl_desc, self.styles['ArabicNormal']))
        
        elements.append(Spacer(1, 0.3*inch))
        
        # نسبة المخاطرة/العائد
        rr_title = arabic_text("📐 نسبة المخاطرة/العائد (R:R):")
        elements.append(Paragraph(rr_title, self.styles['ArabicSubtitle']))
        
        rr_desc = arabic_text("""
        R:R = (TP - السعر) / (السعر - SL)
        
        مثال:
        السعر الحالي: $100
        TP: $110 (ربح محتمل: $10)
        SL: $95 (خسارة محتملة: $5)
        R:R = 10/5 = 2.0
        
        تفسير R:R:
        > 3.0 : ممتاز - العائد المحتمل 3 أضعاف المخاطرة
        2.0-3.0 : جيد جداً
        1.5-2.0 : مقبول
        1.0-1.5 : ضعيف
        < 1.0 : سيء - تجنب هذه الصفقات
        
        ✅ القاعدة الذهبية:
        لا تدخل صفقة إذا كان R:R < 1.5
        """)
        elements.append(Paragraph(rr_desc, self.styles['ArabicNormal']))
        
        elements.append(PageBreak())
    
    def _section_news_analysis(self, elements: List):
        """القسم 7: تحليل الأخبار"""
        title = arabic_text("7. 📰 تحليل الأخبار")
        elements.append(Paragraph(title, self.styles['ArabicTitle']))
        
        news_desc = arabic_text("""
        التطبيق يجمع ويحلل الأخبار من مصادر متعددة:
        
        🔷 مصادر الأخبار:
        • Yahoo Finance
        • Google Finance
        • Seeking Alpha
        • MarketWatch
        
        🔷 أنواع الأخبار المحللة:
        • نتائج مالية (Earnings)
        • توجيهات الإدارة (Guidance)
        • صفقات استحواذ (M&A)
        • أرباح موزعة (Dividends)
        • أخبار تنظيمية (Regulatory)
        • إطلاق منتجات جديدة
        
        🔷 تحليل المشاعر (Sentiment):
        التطبيق يحلل نبرة الأخبار:
        
        إيجابي جداً (Very Positive): أخبار ممتازة
        إيجابي (Positive): أخبار جيدة
        محايد (Neutral): أخبار عادية
        سلبي (Negative): أخبار مقلقة
        سلبي جداً (Very Negative): أخبار خطيرة
        
        ⚠️ كيف تؤثر الأخبار على TP/SL:
        • أخبار إيجابية → TP أعلى، SL أضيق
        • أخبار سلبية → TP أقل، SL أوسع
        """)
        elements.append(Paragraph(news_desc, self.styles['ArabicNormal']))
        
        elements.append(PageBreak())
    
    def _section_strategies(self, elements: List):
        """القسم 8: استراتيجيات"""
        title = arabic_text("8. 📈 استراتيجيات التداول")
        elements.append(Paragraph(title, self.styles['ArabicTitle']))
        
        strategies = arabic_text("""
        استراتيجيات مقترحة:
        
        🎯 استراتيجية 1: الثقة العالية فقط
        • ادخل فقط إشارات بثقة > 75%
        • استخدم R:R > 2
        • مناسبة للمبتدئين
        
        🎯 استراتيجية 2: متابعة الاتجاه
        • ركز على إشارات PPO-1 (الاتجاه)
        • ادخل مع الاتجاه العام
        • صفقات أطول مدة
        
        🎯 استراتيجية 3: الزخم
        • ركز على PPO-2 (الزخم)
        • صفقات قصيرة المدة
        • أرباح سريعة وصغيرة
        
        🎯 استراتيجية 4: توافق النماذج
        • انتظر حتى تتفق 6/7 نماذج
        • إشارات نادرة لكن قوية جداً
        • للمتداولين الصبورين
        
        🎯 استراتيجية 5: القطاعات الساخنة
        • تابع الأخبار
        • ركز على القطاعات النشطة
        • فرص أكثر لكن مخاطر أعلى
        """)
        elements.append(Paragraph(strategies, self.styles['ArabicNormal']))
        
        elements.append(PageBreak())
    
    def _section_risk_management(self, elements: List):
        """القسم 9: إدارة المخاطر"""
        title = arabic_text("9. ⚠️ إدارة المخاطر")
        elements.append(Paragraph(title, self.styles['ArabicTitle']))
        
        risk_desc = arabic_text("""
        قواعد ذهبية لإدارة المخاطر:
        
        1️⃣ لا تخاطر بأكثر من 1-2% من رأس المال في صفقة واحدة
        
        مثال:
        رأس المال: $10,000
        أقصى خسارة لكل صفقة: $100-200
        
        2️⃣ استخدم وقف الخسارة دائماً
        لا تدخل صفقة بدون SL محدد مسبقاً
        
        3️⃣ لا تحرك وقف الخسارة للأسفل أبداً
        إذا وصل السعر لـ SL، اخرج فوراً
        
        4️⃣ نوع محفظتك
        لا تضع كل البيض في سلة واحدة
        • قطاعات متعددة
        • أنواع أصول مختلفة
        • مناطق جغرافية متنوعة
        
        5️⃣ لا تتداول بالعواطف
        • لا تنتقم من السوق
        • لا تضاعف بعد الخسارة
        • خذ استراحة إذا خسرت 3 صفقات متتالية
        
        6️⃣ احتفظ بسجل للصفقات
        راجع أداءك أسبوعياً
        تعلم من أخطائك
        """)
        elements.append(Paragraph(risk_desc, self.styles['ArabicNormal']))
        
        elements.append(PageBreak())
    
    def _section_faq(self, elements: List):
        """القسم 10: الأسئلة الشائعة"""
        title = arabic_text("10. ❓ الأسئلة الشائعة")
        elements.append(Paragraph(title, self.styles['ArabicTitle']))
        
        faq = arabic_text("""
        س: هل يمكنني الوثوق 100% بالإشارات؟
        ج: لا. التطبيق أداة مساعدة وليس كرة بلورية.
        دائماً قم بتحليلك الخاص واستخدم إدارة مخاطر صارمة.
        
        س: كم مرة يجب تحديث البيانات؟
        ج: للتداول اليومي: كل 15-30 دقيقة
        للتداول المتأرجح: مرة أو مرتين يومياً
        
        س: لماذا تختلف إشارات النماذج أحياناً؟
        ج: كل نموذج يحلل جانباً مختلفاً.
        الاختلاف طبيعي ويعطي صورة شاملة.
        
        س: ما أفضل القطاعات للمبتدئين؟
        ج: ابدأ بالقطاعات الكبيرة والسائلة:
        - التكنولوجيا (AAPL, MSFT, GOOGL)
        - المالية (JPM, BAC)
        - الصحة (JNJ, PFE)
        
        س: كيف أتعامل مع سلسلة خسائر؟
        ج: 1) توقف عن التداول
        2) راجع صفقاتك
        3) تأكد من اتباعك للنظام
        4) عد غداً بذهن صافٍ
        
        س: هل التطبيق مجاني للاستخدام؟
        ج: نعم، التطبيق مجاني تماماً.
        البيانات من مصادر مجانية (Yahoo Finance, CoinGecko).
        """)
        elements.append(Paragraph(faq, self.styles['ArabicNormal']))
        
        elements.append(Spacer(1, inch))
        
        # الخاتمة
        conclusion = arabic_text("""
        🎯 الخلاصة:
        
        Opportunity Sniper أداة قوية لكنها ليست مثالية.
        استخدمها بحكمة، تعلم منها، وطور مهاراتك.
        
        التداول الناجح = 80% إدارة مخاطر + 20% تحليل
        
        بالتوفيق في رحلتك! 🚀
        
        ---
        تم تطويره بـ ❤️ بواسطة Naknak لـ Nadir
        """)
        elements.append(Paragraph(conclusion, self.styles['ArabicNormal']))
    
    def generate_guide(self, filename: str = "opportunity_sniper_guide_ar.pdf") -> str:
        """
        🎯 GÉNÈRE LE GUIDE COMPLET EN ARABE
        """
        if not HAS_REPORTLAB:
            return "Erreur: reportlab non installé. pip install reportlab"
        
        filepath = os.path.join(self.output_path, filename)
        
        doc = SimpleDocTemplate(
            filepath,
            pagesize=A4,
            rightMargin=72,
            leftMargin=72,
            topMargin=72,
            bottomMargin=72
        )
        
        elements = []
        
        # Construire le document
        self._create_title_page(elements)
        self._create_toc(elements)
        self._section_introduction(elements)
        self._section_getting_started(elements)
        self._section_ui_explanation(elements)
        self._section_ml_models(elements)
        self._section_signals(elements)
        self._section_tp_sl(elements)
        self._section_news_analysis(elements)
        self._section_strategies(elements)
        self._section_risk_management(elements)
        self._section_faq(elements)
        
        # Générer le PDF
        doc.build(elements)
        
        return filepath
    
    def generate_signal_report(self, signals: List[Dict], filename: str = None) -> str:
        """
        Génère un rapport des signaux actuels
        """
        if not HAS_REPORTLAB:
            return "Erreur: reportlab non installé"
        
        if filename is None:
            filename = f"signals_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        
        filepath = os.path.join(self.output_path, filename)
        
        doc = SimpleDocTemplate(filepath, pagesize=A4)
        elements = []
        
        # Titre
        title = arabic_text("📊 تقرير الإشارات")
        elements.append(Paragraph(title, self.styles['ArabicTitle']))
        
        date = arabic_text(f"التاريخ: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        elements.append(Paragraph(date, self.styles['ArabicNormal']))
        
        elements.append(Spacer(1, 0.5*inch))
        
        # Table des signaux
        if signals:
            # En-têtes
            headers = ['الرمز', 'النوع', 'الإشارة', 'الثقة', 'السعر', 'TP', 'SL', 'R:R']
            
            data = [headers]
            for sig in signals[:50]:  # Max 50
                row = [
                    sig.get('symbol', 'N/A'),
                    sig.get('type', 'N/A'),
                    sig.get('signal', 'N/A'),
                    f"{sig.get('confidence', 0):.1%}",
                    f"${sig.get('price', 0):.2f}",
                    f"${sig.get('tp', 0):.2f}",
                    f"${sig.get('sl', 0):.2f}",
                    f"{sig.get('rr', 0):.2f}"
                ]
                data.append(row)
            
            table = Table(data)
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), self.colors['primary']),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTSIZE', (0, 0), (-1, -1), 9),
                ('GRID', (0, 0), (-1, -1), 1, colors.grey),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, self.colors['light']]),
            ]))
            
            elements.append(table)
        else:
            no_signals = arabic_text("لا توجد إشارات حالياً")
            elements.append(Paragraph(no_signals, self.styles['ArabicNormal']))
        
        doc.build(elements)
        return filepath


# Singleton
_pdf_generator = None

def get_pdf_generator() -> PDFReportGenerator:
    """Retourne l'instance du générateur PDF"""
    global _pdf_generator
    if _pdf_generator is None:
        _pdf_generator = PDFReportGenerator()
    return _pdf_generator


if __name__ == "__main__":
    # Test
    gen = PDFReportGenerator()
    path = gen.generate_guide()
    print(f"Guide généré: {path}")
