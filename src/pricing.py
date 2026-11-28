"""Black-Scholes-Merton (BSM) fiyatlama, zımni oynaklık (IV) ve Greeks modülü.

BIST'te işlem gören Avrupa tipi Call ve Put varantları için teorik fiyat,
piyasa fiyatından brentq yöntemiyle IV hesaplama ve günlük Theta dahil
tüm duyarlılık katsayılarını (Greeks) içerir.
"""

from __future__ import annotations

import math
from typing import Literal

from scipy.optimize import brentq
from scipy.stats import norm

DEFAULT_RISK_FREE_RATE: float = 0.45
DEFAULT_MULTIPLIER: float = 1.0
DAYS_PER_YEAR: float = 365.0

OptionType = Literal["call", "put"]


def normalize_option_type(option_type: str) -> OptionType:
    """Varant tipini standart 'call' veya 'put' biçimine dönüştürür."""
    normalized = option_type.strip().lower()
    if normalized in {"call", "c", "alim", "alım"}:
        return "call"
    if normalized in {"put", "p", "satim", "satım"}:
        return "put"
    raise ValueError(f"Geçersiz varant tipi: {option_type!r}. 'call' veya 'put' olmalıdır.")


def days_to_years(days_to_maturity: float) -> float:
    """Vadeye kalan gün sayısını yıl cinsine çevirir."""
    return max(float(days_to_maturity), 0.0) / DAYS_PER_YEAR


def _validate_core_inputs(S: float, K: float, multiplier: float) -> None:
    if S <= 0:
        raise ValueError(f"Dayanak varlık fiyatı (S) pozitif olmalıdır, alınan: {S}")
    if K <= 0:
        raise ValueError(f"Kullanım fiyatı (K) pozitif olmalıdır, alınan: {K}")
    if multiplier <= 0:
        raise ValueError(f"Varant çarpanı (multiplier) pozitif olmalıdır, alınan: {multiplier}")


def _compute_d1_d2(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
) -> tuple[float, float]:
    """BSM modelindeki d1 ve d2 değerlerini hesaplar."""
    sqrt_t = math.sqrt(T)
    vol_sqrt_t = sigma * sqrt_t
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return d1, d2


def bsm_price(
    S: float,
    K: float,
    T: float,
    r: float = DEFAULT_RISK_FREE_RATE,
    sigma: float = 0.30,
    option_type: str = "call",
    multiplier: float = DEFAULT_MULTIPLIER,
    q: float = 0.0,
) -> float:
    """Avrupa tipi varant için Black-Scholes-Merton teorik fiyatını hesaplar.

    Parametreler:
        S: Dayanak varlık spot fiyatı.
        K: Kullanım (egzersiz) fiyatı.
        T: Vadeye kalan süre (yıl cinsinden, örn. 30 gün -> 30/365).
        r: Yıllık risksiz faiz oranı (sürekli bileşik, varsayılan 0.45).
        sigma: Yıllıklandırılmış oynaklık (volatilite, örn. 0.40 = %40).
        option_type: 'call' veya 'put'.
        multiplier: BIST varant çarpanı (varsayılan 1.0).
        q: Yıllık sürekli temettü verimi (varsayılan 0.0).

    Dönüş:
        Çarpan ile ölçeklenmiş teorik varant fiyatı.
    """
    _validate_core_inputs(S, K, multiplier)
    opt = normalize_option_type(option_type)

    if T <= 0.0:
        intrinsic = max(S - K, 0.0) if opt == "call" else max(K - S, 0.0)
        return multiplier * intrinsic

    if sigma <= 0.0:
        disc_s = S * math.exp(-q * T)
        disc_k = K * math.exp(-r * T)
        det_value = max(disc_s - disc_k, 0.0) if opt == "call" else max(disc_k - disc_s, 0.0)
        return multiplier * det_value

    d1, d2 = _compute_d1_d2(S, K, T, r, sigma, q)
    disc_s = S * math.exp(-q * T)
    disc_k = K * math.exp(-r * T)

    if opt == "call":
        unit_price = disc_s * norm.cdf(d1) - disc_k * norm.cdf(d2)
    else:
        unit_price = disc_k * norm.cdf(-d2) - disc_s * norm.cdf(-d1)

    return float(multiplier * unit_price)


def calculate_greeks(
    S: float,
    K: float,
    T: float,
    r: float = DEFAULT_RISK_FREE_RATE,
    sigma: float = 0.30,
    option_type: str = "call",
    multiplier: float = DEFAULT_MULTIPLIER,
    q: float = 0.0,
) -> dict[str, float]:
    """Varant için Delta, Gamma, günlük Theta ve Vega değerlerini hesaplar.

    Birimler (1 adet varant başına, `multiplier` ile ölçeklenmiştir):
        - delta: Dayanak varlıktaki 1 birimlik değişime karşılık varant fiyat değişimi.
        - gamma: Dayanak varlıktaki 1 birimlik değişime karşılık Delta değişimi.
        - theta: Günlük zaman erimesi (yıllık Theta / 365).
        - vega: Oynaklıktaki %1'lik (0.01) artışa karşılık varant fiyat değişimi.
    """
    _validate_core_inputs(S, K, multiplier)
    opt = normalize_option_type(option_type)

    if T <= 0.0 or sigma <= 0.0:
        if S > K:
            raw_delta = 1.0 if opt == "call" else 0.0
        elif S < K:
            raw_delta = 0.0 if opt == "call" else -1.0
        else:
            raw_delta = 0.5 if opt == "call" else -0.5
        return {
            "delta": float(multiplier * raw_delta),
            "gamma": 0.0,
            "theta": 0.0,
            "vega": 0.0,
        }

    sqrt_t = math.sqrt(T)
    d1, d2 = _compute_d1_d2(S, K, T, r, sigma, q)

    exp_qt = math.exp(-q * T)
    exp_rt = math.exp(-r * T)
    pdf_d1 = float(norm.pdf(d1))

    cdf_d1 = float(norm.cdf(d1))
    cdf_d2 = float(norm.cdf(d2))

    if opt == "call":
        unit_delta = exp_qt * cdf_d1
        annual_theta = (
            -(S * exp_qt * pdf_d1 * sigma) / (2.0 * sqrt_t)
            - r * K * exp_rt * cdf_d2
            + q * S * exp_qt * cdf_d1
        )
    else:
        unit_delta = exp_qt * (cdf_d1 - 1.0)
        annual_theta = (
            -(S * exp_qt * pdf_d1 * sigma) / (2.0 * sqrt_t)
            + r * K * exp_rt * (1.0 - cdf_d2)
            - q * S * exp_qt * (1.0 - cdf_d1)
        )

    unit_gamma = (exp_qt * pdf_d1) / (S * sigma * sqrt_t)
    unit_vega_per_1pct = (S * exp_qt * pdf_d1 * sqrt_t) * 0.01

    return {
        "delta": float(multiplier * unit_delta),
        "gamma": float(multiplier * unit_gamma),
        "theta": float(multiplier * (annual_theta / DAYS_PER_YEAR)),
        "vega": float(multiplier * unit_vega_per_1pct),
    }


def delta(
    S: float,
    K: float,
    T: float,
    r: float = DEFAULT_RISK_FREE_RATE,
    sigma: float = 0.30,
    option_type: str = "call",
    multiplier: float = DEFAULT_MULTIPLIER,
    q: float = 0.0,
) -> float:
    """Varant Delta değerini döndürür."""
    return calculate_greeks(S, K, T, r, sigma, option_type, multiplier, q)["delta"]


def gamma(
    S: float,
    K: float,
    T: float,
    r: float = DEFAULT_RISK_FREE_RATE,
    sigma: float = 0.30,
    option_type: str = "call",
    multiplier: float = DEFAULT_MULTIPLIER,
    q: float = 0.0,
) -> float:
    """Varant Gamma değerini döndürür."""
    return calculate_greeks(S, K, T, r, sigma, option_type, multiplier, q)["gamma"]


def theta(
    S: float,
    K: float,
    T: float,
    r: float = DEFAULT_RISK_FREE_RATE,
    sigma: float = 0.30,
    option_type: str = "call",
    multiplier: float = DEFAULT_MULTIPLIER,
    q: float = 0.0,
) -> float:
    """Varant günlük Theta (zaman erimesi) değerini döndürür."""
    return calculate_greeks(S, K, T, r, sigma, option_type, multiplier, q)["theta"]


def vega(
    S: float,
    K: float,
    T: float,
    r: float = DEFAULT_RISK_FREE_RATE,
    sigma: float = 0.30,
    option_type: str = "call",
    multiplier: float = DEFAULT_MULTIPLIER,
    q: float = 0.0,
) -> float:
    """Varant Vega değerini (%1 volatilite değişimi başına) döndürür."""
    return calculate_greeks(S, K, T, r, sigma, option_type, multiplier, q)["vega"]


def implied_volatility(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float = DEFAULT_RISK_FREE_RATE,
    option_type: str = "call",
    multiplier: float = DEFAULT_MULTIPLIER,
    q: float = 0.0,
    vol_low: float = 1e-6,
    vol_high: float = 10.0,
    xtol: float = 1e-6,
    maxiter: int = 200,
) -> float:
    """Piyasa fiyatından brentq yöntemiyle Zımni Oynaklık (Implied Volatility) hesaplar.

    Piyasa fiyatı arbitraj alt/üst sınırlarının dışındaysa veya vade dolmuşsa
    hata fırlatmak yerine `float('nan')` döndürür.
    """
    _validate_core_inputs(S, K, multiplier)
    opt = normalize_option_type(option_type)

    if T <= 0.0 or market_price <= 0.0:
        return float("nan")

    disc_s = S * math.exp(-q * T)
    disc_k = K * math.exp(-r * T)

    if opt == "call":
        lower_bound = multiplier * max(disc_s - disc_k, 0.0)
        upper_bound = multiplier * disc_s
    else:
        lower_bound = multiplier * max(disc_k - disc_s, 0.0)
        upper_bound = multiplier * disc_k

    eps = 1e-9
    if market_price <= lower_bound + eps or market_price >= upper_bound - eps:
        return float("nan")

    def objective(sigma: float) -> float:
        return bsm_price(S, K, T, r, sigma, opt, multiplier, q) - market_price

    low_val = objective(vol_low)
    if low_val > 0.0:
        return float("nan")

    high = vol_high
    high_val = objective(high)
    if high_val < 0.0:
        high = 20.0
        high_val = objective(high)
        if high_val < 0.0:
            return float("nan")

    return float(brentq(objective, vol_low, high, xtol=xtol, maxiter=maxiter))
