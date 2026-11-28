"""Gemini Flash tabanlı kantitatif varant strateji analisti modülü."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

MODEL_NAME: str = "gemini-3.6-flash"
FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash",
)
REQUEST_TIMEOUT_MS: int = 20_000
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_ENV_PATH: Path = PROJECT_ROOT / ".env"

_PLACEHOLDER_KEYS: set[str] = {"", "your_api_key_here", "YOUR_API_KEY_HERE"}


def _resolve_api_key(api_key: str | None = None, env_path: Path = DEFAULT_ENV_PATH) -> str | None:
    """Önce açıkça verilen anahtarı, yoksa .env / ortam değişkenindeki anahtarı döndürür."""
    if api_key is not None and api_key.strip() not in _PLACEHOLDER_KEYS:
        return api_key.strip()

    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)
    else:
        load_dotenv(override=False)

    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key in _PLACEHOLDER_KEYS:
        return None
    return env_key


def _format_top3_metrics(top3_df: pd.DataFrame, budget_tl: float) -> str:
    """En iyi 3 varantın sayısal metriklerini prompt için okunaklı tabloya dönüştürür."""
    lines: list[str] = []
    for idx, (_, row) in enumerate(top3_df.head(3).iterrows(), start=1):
        ask = float(row.get("ask", 0.0))
        quantity = int(row["quantity"]) if "quantity" in row else (int(budget_tl // ask) if ask > 0 else 0)
        net_profit_tl = (
            float(row["net_profit_tl"])
            if "net_profit_tl" in row
            else quantity * float(row.get("net_pnl_per_warrant", 0.0))
        )
        lines.append(
            f"{idx}. {row['code']} ({str(row['type']).upper()} | {row['underlying']}):\n"
            f"   - Kullanım Fiyatı: {float(row['strike']):.2f} TL | Çarpan: {float(row['multiplier']):g} | Vade: {int(row['expiry_days'])} gün\n"
            f"   - Alış / Satış: {float(row['bid']):.2f} / {ask:.2f} TL (Makas: %{float(row['spread_pct']) * 100:.2f})\n"
            f"   - Zımni Oynaklık (IV): %{float(row['implied_vol']) * 100:.1f} | Delta: {float(row['delta']):.3f} | Etkin Kaldıraç: {float(row['effective_leverage']):.1f}x\n"
            f"   - Senaryo Yeni Teorik Fiyat: {float(row['new_theo_price']):.3f} TL | Tahmini Çıkış: {float(row['estimated_exit_price']):.3f} TL\n"
            f"   - Makas Sonrası Net Getiri: %{float(row['net_return_pct']) * 100:+.2f} | Alınabilecek Adet: {quantity:,} | Net Kâr: {net_profit_tl:+,.0f} TL\n"
            f"   - Vade Sonu Başabaş Fiyatı: {float(row['breakeven_price']):.2f} TL (Spot'a uzaklık: %{float(row['breakeven_pct']) * 100:+.2f})\n"
            f"   - Günlük Theta Erimesi: %{float(row['daily_theta_pct']) * 100:.2f} ({float(row['daily_theta']):+.4f} TL/gün) | "
            f"Senaryo Toplam Theta Erimesi: %{float(row['total_theta_decay_pct']) * 100:.2f}"
        )
    return "\n".join(lines)


def _build_prompt(scenario_summary: dict[str, Any], top3_df: pd.DataFrame) -> str:
    """Gemini Flash için yapılandırılmış kantitatif strateji prompt'unu oluşturur."""
    budget = float(scenario_summary.get("budget_tl", 10_000.0))
    underlying = scenario_summary.get("underlying", "-")
    spot = float(scenario_summary.get("spot_price", 0.0))
    holding_days = float(scenario_summary.get("holding_days", 0.0))
    change_pct = float(scenario_summary.get("expected_change_pct", 0.0))
    max_spread_pct = float(scenario_summary.get("max_spread_pct", 5.0))
    iv_shock_pct = float(scenario_summary.get("iv_shock_pct", 0.0))

    warrants_block = _format_top3_metrics(top3_df, budget_tl=budget)

    return f"""Sen Borsa İstanbul (BIST) türev piyasaları ve varant fiyatlama (Black-Scholes-Merton, Greeks, zaman erimesi ve makas maliyeti) konusunda uzman bir kantitatif stratejistsin.

Aşağıdaki kullanıcı senaryosu ve elenmiş en iyi 3 varant adayı için somut, verilere dayalı ve kısa bir Türkçe karar analizi hazırla. Yatırım tavsiyesi olmadığını tek kısa cümlede not düşebilirsin, ancak ana odak tamamen verilen sayısal metriklerin karşılaştırılması olmalıdır.

### Kullanıcı Senaryosu
- Dayanak Varlık: {underlying} (Mevcut Spot Fiyat: {spot:.2f} TL)
- Hedef Elde Tutma Süresi: {holding_days:g} gün
- Beklenen Dayanak Fiyat Değişimi: %{change_pct:+.2f}
- Yatırım Bütçesi: {budget:,.0f} TL
- Maksimum Makas Filtresi: %{max_spread_pct:.2f} | IV Şoku: %{iv_shock_pct:+.1f} puan

### Seçilen En İyi 3 Varant Adayı
{warrants_block}

### İstenen Çıktı Formatı
Yanıtını tam olarak aşağıdaki 3 kısa başlık altında, madde işaretleri ve somut rakamlarla (varant kodlarını ve oranları açıkça anarak) yaz:

1) **Agresif / Maksimum Getiri Seçimi**
(En yüksek kaldıraç ve net getiri potansiyeline sahip adayın avantajını, net TL kârını ve yüksek günlük/toplam Theta erimesi riskini analiz et.)

2) **Dengeli / Güvenli Seçim**
(Başabaş hisse fiyatı, vadeye kalan gün sayısı, makas maliyeti ve düşük günlük Theta erimesi açısından daha güvenli alternatifi vurgula.)

3) **Kritik Uyarı & Stop-Loss Notu**
(Beklenen hareketin gecikmesi, sürenin uzaması veya dayanak varlığın ters yönde hareket etmesi durumunda Theta erimesi ve makas kaybı nedeniyle dikkat edilmesi gereken kritik eşikleri belirt.)
"""


def analyze_top_warrants(
    scenario_summary: dict[str, Any],
    top3_df: pd.DataFrame,
    api_key: str | None = None,
    env_path: Path = DEFAULT_ENV_PATH,
) -> str:
    """En iyi 3 varant için Gemini 2.5 Flash ile kantitatif strateji yorumu üretir.

    API anahtarı eksikse veya kota/bağlantı hatası oluşursa istisna fırlatmak
    yerine kullanıcı dostu bir uyarı mesajı döndürür.
    """
    if top3_df is None or top3_df.empty:
        return "⚠️ Yorumlanacak uygun ve kârlı varant adayı bulunamadı."

    resolved_key = _resolve_api_key(api_key=api_key, env_path=env_path)
    if not resolved_key:
        return (
            "⚠️ Gemini API anahtarı bulunamadı. `.env` dosyasındaki `GEMINI_API_KEY` "
            "alanını doldurun veya sol paneldeki 'Gemini API Key' kutusuna anahtarınızı girin."
        )

    prompt = _build_prompt(scenario_summary=scenario_summary, top3_df=top3_df)

    try:
        client = genai.Client(
            api_key=resolved_key,
            http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS),
        )
        gen_config = types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        )
        response = None
        last_api_error: genai_errors.APIError | None = None
        for candidate_model in FALLBACK_MODELS:
            try:
                response = client.models.generate_content(
                    model=candidate_model,
                    contents=prompt,
                    config=gen_config,
                )
                break
            except genai_errors.APIError as exc:
                status_code = getattr(exc, "code", None)
                if status_code in {404, 429, 500, 503, 504}:
                    last_api_error = exc
                    continue
                raise
        if response is None and last_api_error is not None:
            raise last_api_error
        text = ((response.text if response else "") or "").strip()
        if not text:
            return "⚠️ Gemini modelinden boş yanıt döndü. Lütfen tekrar deneyin."
        return text
    except genai_errors.APIError as exc:
        err_msg = str(exc)
        status_code = getattr(exc, "code", None)
        if status_code == 429 or "RESOURCE_EXHAUSTED" in err_msg or "quota" in err_msg.lower():
            return (
                "⚠️ Gemini API kota sınırına ulaşıldı (429 / RESOURCE_EXHAUSTED). "
                "Lütfen kısa süre bekleyip tekrar deneyin."
            )
        if status_code in {400, 401, 403} or "API_KEY_INVALID" in err_msg:
            return (
                "⚠️ Girilen Gemini API anahtarı geçersiz veya yetkisiz görünüyor. "
                "Lütfen `.env` dosyasındaki ya da sol paneldeki anahtarı kontrol edin."
            )
        return f"⚠️ Gemini API isteği sırasında hata oluştu ({status_code or 'APIError'}): {err_msg}"
    except Exception as exc:
        return f"⚠️ AI analiz servisine bağlanılamadı ({type(exc).__name__}): {exc}"
