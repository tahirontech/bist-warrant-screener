<img width="1016" height="960" alt="image" src="https://github.com/user-attachments/assets/9e1b7c67-c8d9-4c1d-8ebf-e726285c0b1a" /># BIST Dynamic Warrant Screener & BSM Simulator (`bist-warrant-screener`)

> **EN:** A modular quantitative warrant screener, Black-Scholes-Merton (BSM) pricing engine, scenario simulator, and Gemini Flash AI strategy layer for active Borsa Istanbul (BIST) European Call/Put warrants.  
> **TR:** Borsa İstanbul'da (BIST) işlem gören aktif Avrupa tipi Alım (Call) ve Satım (Put) varantları için modüler bir kantitatif tarama, Black-Scholes-Merton (BSM) fiyatlama, senaryo simülasyonu ve Gemini Flash AI strateji motoru.

---

## Dashboard Preview / Arayüz Önizlemesi

![BIST Dynamic Warrant Screener Dashboard](docs/dashboard_preview.png)

<img width="1016" height="960" alt="image" src="https://github.com/user-attachments/assets/34bdb7de-0f0f-420c-aeee-9dfbf8787637" />


*(Place your dashboard screenshot at `docs/dashboard_preview.png` / Ekran görüntüsünü `docs/dashboard_preview.png` konumuna ekleyebilirsiniz.)*

---

## Key Features / Temel Özellikler

### English
- **Live BIST Warrant Ingestion & Resilient Caching (`src/scraper.py`):** Fetches active BIST equity/index warrant contracts and market maker quotes directly from İş Varant (`isvarant.com`), persists snapshots to `data/warrants_cache.parquet`, and gracefully falls back to cached data or a realistic 30-warrant synthetic universe (`generate_mock_warrants()`) when offline.
- **BSM Pricing, `brentq` Implied Volatility & Greeks (`src/pricing.py`):** Vector-ready European Call/Put valuation with configurable BIST warrant multiplier (`multiplier`), continuous risk-free rate (`r`, default `0.45`), dividend yield (`q`), numerical IV root-finding via `scipy.optimize.brentq`, and analytical Greeks (Delta, Gamma, daily Theta decay, Vega).
- **Spread-Adjusted Scenario Simulator (`src/simulator.py`):** Simulates warrant prices after $X$ holding days, $\%Y$ underlying move, and optional IV shocks, computing net percentage return after entry/exit bid-ask spread costs and exact non-linear BSM Theta decay.
- **Directional & Liquidity Advisor (`src/advisor.py`):** Enforces directional alignment (only `put` for bearish scenarios, only `call` for bullish scenarios), filters illiquid warrants (`spread > max_spread_pct` or `expiry_days < min_expiry_days`), computes expiration breakeven prices, and ranks candidates by Theta-penalized net return (`advisor_score`).
- **AI Quantitative Strategy Layer (`src/llm_analyst.py`):** Uses the official `google-genai` SDK (`gemini-3.6-flash` with automatic fallback to `gemini-3.5-flash` / `gemini-3.1-flash-lite` / `gemini-2.5-flash`) to generate a structured 3-part Turkish tactical review (Aggressive, Balanced, Stop-Loss/Risk Warning) for the top 3 candidates.
- **Dark-Theme Streamlit Dashboard (`app.py`):** Interactive sidebar controls, position size & breakeven calculator, top 3 recommendation cards, Plotly `Net Return vs. Daily Theta` scatter plot, and sortable comparison table.

### Türkçe
- **Canlı Veri Çekme ve Önbellek Katmanı (`src/scraper.py`):** İş Varant (`isvarant.com`) üzerinden aktif TL cinsi BIST Pay/Endeks varant sözleşmelerini ve piyasa yapıcı kotasyonlarını çeker; `data/warrants_cache.parquet` dosyasına önbellekler. Bağlantı kesintilerinde önce önbelleğe, ardından 30 varantlı yedek veri setine (`generate_mock_warrants()`) düşer.
- **BSM Fiyatlama, `brentq` Zımni Oynaklık ve Greeks (`src/pricing.py`):** BIST varant çarpanı (`multiplier`), risksiz faiz oranı (`r=0.45`) ve temettü verimi (`q`) parametreli Avrupa tipi Call/Put teorik fiyatlaması, `scipy.optimize.brentq` ile IV geri çözümü ve Delta, Gamma, günlük Theta erimesi ile Vega hesaplamaları.
- **Makas Maliyetli Senaryo Simülatörü (`src/simulator.py`):** Dayanak varlıkta $X$ gün içinde $\%Y$ değişim ve IV şoku senaryolarında yeni teorik fiyatı, alış-satış makası düşüldükten sonraki net getiriyi ve tam zaman geçişine bağlı toplam Theta erimesini hesaplar.
- **Yön ve Likidite Odaklı Seçim Motoru (`src/advisor.py`):** Düşüş beklentisinde yalnızca `put`, yükseliş beklentisinde yalnızca `call` varantlarını havuza alır; makası geniş veya vadesi çok kısalmış varantları eler; vade sonu başabaş fiyatını hesaplayarak Theta cezalı net getiri skoruna göre sıralar.
- **Gemini Flash AI Karar Katmanı (`src/llm_analyst.py`):** Resmi `google-genai` SDK'sı ile en iyi 3 adayın sayısal metriklerini yorumlayarak *Agresif Seçim*, *Dengeli Seçim* ve *Kritik Uyarı / Stop-Loss* başlıkları altında özet üretir.
- **Koyu Tema Streamlit Arayüzü (`app.py`):** Bütçe bazlı alınabilecek varant adedi, net TL kârı, başabaş fiyatı kartları, Plotly scatter grafiği ve tam karşılaştırma tablosu sunar.

---

## Mathematical Methodology / Matematiksel Altyapı

1. **Black-Scholes-Merton Valuation (with BIST Multiplier $m$):**
   $$W_{\text{call}} = m \left( S e^{-qT} N(d_1) - K e^{-rT} N(d_2) \right), \quad W_{\text{put}} = m \left( K e^{-rT} N(-d_2) - S e^{-qT} N(-d_1) \right)$$
   $$d_1 = \frac{\ln(S/K) + (r - q + \frac{1}{2}\sigma^2)T}{\sigma\sqrt{T}}, \quad d_2 = d_1 - \sigma\sqrt{T}$$

2. **Implied Volatility (`brentq` Root-Finding):**
   Solves $W_{\text{BSM}}(S, K, T, r, \sigma, q) - P_{\text{market}} = 0$ over $\sigma \in [10^{-6}, 20.0]$ within European no-arbitrage bounds.

3. **Greeks & Daily Theta Decay:**
   - **Delta ($\Delta$):** $\frac{\partial W}{\partial S}$ (scaled by $m$)
   - **Gamma ($\Gamma$):** $\frac{\partial^2 W}{\partial S^2}$ (scaled by $m$)
   - **Daily Theta ($\Theta_{\text{daily}}$):** $\frac{\Theta_{\text{annual}}}{365}$
   - **Vega ($\nu$):** Price sensitivity per $+1\%$ ($0.01$) volatility shift

4. **Spread-Adjusted Net Return & Exact Theta Decay:**
   - **Entry:** Bought at `ask` ($P_{\text{ask}}$)
   - **Exit:** Estimated exit price after half-spread deduction ($\max(W_{\text{new}} - \frac{P_{\text{ask}} - P_{\text{bid}}}{2}, 0)$ before expiry)
   - **Net Return (%):** $\frac{P_{\text{exit}} - P_{\text{ask}}}{P_{\text{ask}}}$
   - **Total Theta Decay:** $W_{\text{BSM}}(S, K, T_{\text{new}}, r, \sigma) - W_{\text{BSM}}(S, K, T, r, \sigma)$
   - **Breakeven Price (at Expiry):** $K + \frac{P_{\text{ask}}}{m}$ (Call), $\max\left(K - \frac{P_{\text{ask}}}{m}, 0\right)$ (Put)
   - **Advisor Score:** $\text{Net Return} - w_\theta \cdot |\text{Total Theta Decay (\%)}|$

---

## Project Architecture / Klasör Yapısı

```text
bist-warrant-screener/
├── .streamlit/
│   └── config.toml          # Dark theme configuration
├── data/                    # Runtime parquet & metadata cache (gitignored)
├── docs/                    # Screenshots & documentation assets (e.g. dashboard_preview.png)
├── src/
│   ├── __init__.py
│   ├── pricing.py           # BSM pricing, brentq IV solver, Greeks (daily Theta)
│   ├── simulator.py         # Scenario simulator with spread cost & exact Theta decay
│   ├── scraper.py           # Live İş Varant parser, Parquet cache & mock fallback
│   ├── advisor.py           # Directional/liquidity filters, breakeven & ranking engine
│   └── llm_analyst.py       # Gemini Flash quantitative strategy commentary
├── app.py                   # Streamlit interactive dark-theme dashboard
├── .env.example             # Environment variable template (GEMINI_API_KEY)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Installation & Usage / Kurulum ve Çalıştırma

1. **Clone the repository & create a virtual environment / Depoyu klonlayın ve sanal ortam kurun:**
   ```bash
   git clone <your-repo-url>
   cd bist-warrant-screener
   python -m venv .venv
   ```

   **Windows (PowerShell):**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

   **macOS / Linux:**
   ```bash
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure Gemini API Key (Optional for AI commentary) / `.env` Yapılandırması:**
   ```bash
   cp .env.example .env
   ```
   Set `GEMINI_API_KEY=your_api_key_here` inside `.env` (or enter it directly in the Streamlit sidebar at runtime).

3. **Run the Streamlit Dashboard / Uygulamayı Başlatın:**
   ```bash
   streamlit run app.py
   ```
   Then open `http://localhost:8501` in your browser.

---

## Disclaimer / Yasal Uyarı

This project is built strictly for quantitative research, educational modeling, and derivatives simulation purposes. It does not constitute investment advice.  
*Bu proje yalnızca kantitatif analiz, eğitim ve türev simülasyonu amaçlı geliştirilmiştir; yatırım tavsiyesi niteliği taşımaz.*
