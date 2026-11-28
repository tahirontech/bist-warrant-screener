"""Varant senaryo simülatörü modülü.

Dayanak varlıktaki olası fiyat değişimi, elde tutma süresi ve zımni oynaklık (IV)
şoku altında varantın yeni teorik fiyatını, alış-satış makası (spread) maliyeti
düşüldükten sonraki net getirisini ve toplam Theta erimesini hesaplar.
"""

from __future__ import annotations

import math
from typing import Literal, Optional

from src.pricing import (
    DEFAULT_MULTIPLIER,
    DEFAULT_RISK_FREE_RATE,
    bsm_price,
    calculate_greeks,
    days_to_years,
    implied_volatility,
    normalize_option_type,
)

IVShockMode = Literal["absolute", "relative"]
SpreadMode = Literal["fixed", "proportional"]


def _resolve_shocked_iv(
    current_iv: float,
    iv_shock: float,
    iv_shock_mode: IVShockMode,
) -> float:
    if iv_shock_mode == "absolute":
        new_iv = current_iv + iv_shock
    elif iv_shock_mode == "relative":
        new_iv = current_iv * (1.0 + iv_shock)
    else:
        raise ValueError(
            f"Geçersiz iv_shock_mode: {iv_shock_mode!r}. 'absolute' veya 'relative' olmalıdır."
        )
    return max(new_iv, 1e-6)


def _estimate_exit_price(
    new_theo_price: float,
    bid: float,
    ask: float,
    new_days_to_maturity: float,
    exit_spread_mode: SpreadMode,
) -> float:
    """Çıkışta uygulanacak yarım makas (half-spread) sonrası tahmini satış fiyatını döndürür."""
    if new_days_to_maturity <= 0.0:
        return max(new_theo_price, 0.0)

    half_spread = max(ask - bid, 0.0) / 2.0
    if exit_spread_mode == "fixed":
        return max(new_theo_price - half_spread, 0.0)

    if exit_spread_mode == "proportional":
        mid = (bid + ask) / 2.0
        half_spread_ratio = (half_spread / mid) if mid > 0.0 else 0.0
        return max(new_theo_price * (1.0 - half_spread_ratio), 0.0)

    raise ValueError(
        f"Geçersiz exit_spread_mode: {exit_spread_mode!r}. 'fixed' veya 'proportional' olmalıdır."
    )


def simulate_warrant_scenario(
    S: float,
    K: float,
    days_to_maturity: float,
    option_type: str,
    bid: float,
    ask: float,
    holding_days: float,
    underlying_change_pct: float,
    iv_shock: float = 0.0,
    iv_shock_mode: IVShockMode = "absolute",
    multiplier: float = DEFAULT_MULTIPLIER,
    r: float = DEFAULT_RISK_FREE_RATE,
    q: float = 0.0,
    current_iv: Optional[float] = None,
    exit_spread_mode: SpreadMode = "fixed",
) -> dict[str, float | str]:
    """Kullanıcı senaryosuna göre varant getirisi ve Theta erimesini simüle eder.

    Parametreler:
        S: Mevcut dayanak varlık fiyatı.
        K: Varant kullanım fiyatı.
        days_to_maturity: Vadeye kalan takvim günü sayısı.
        option_type: 'call' veya 'put'.
        bid: Mevcut piyasa alış (satarken gerçekleşen) fiyatı.
        ask: Mevcut piyasa satış (alırken ödenen) fiyatı.
        holding_days: Senaryo süresi (X gün).
        underlying_change_pct: Dayanak varlık fiyatındaki beklenen değişim (ondalık, örn. 0.05 = +%5).
        iv_shock: Zımni oynaklık şoku (varsayılan 0.0 = IV sabit).
        iv_shock_mode: 'absolute' (IV + iv_shock) veya 'relative' (IV * (1 + iv_shock)).
        multiplier: BIST varant çarpanı (varsayılan 1.0).
        r: Yıllık risksiz faiz oranı (varsayılan 0.45).
        q: Yıllık sürekli temettü verimi (varsayılan 0.0).
        current_iv: Bilinen mevcut IV; verilmezse piyasa orta fiyatından brentq ile çözülür.
        exit_spread_mode: Çıkış spread modeli ('fixed' veya 'proportional').

    Dönüş:
        Senaryo çıktıları sözlüğü (yeni teorik fiyat, spread sonrası net % getiri,
        toplam Theta erimesi ve ara metrikler).
    """
    if bid < 0.0 or ask <= 0.0 or ask < bid:
        raise ValueError(f"Geçersiz bid/ask fiyatları: bid={bid}, ask={ask}")
    if days_to_maturity < 0.0:
        raise ValueError(f"Vadeye kalan gün negatif olamaz: {days_to_maturity}")
    if holding_days < 0.0:
        raise ValueError(f"Elde tutma süresi (holding_days) negatif olamaz: {holding_days}")
    if underlying_change_pct <= -1.0:
        raise ValueError(
            f"Dayanak varlık değişim oranı -%100 veya daha düşük olamaz: {underlying_change_pct}"
        )

    opt = normalize_option_type(option_type)
    current_T = days_to_years(days_to_maturity)
    current_mid = (bid + ask) / 2.0
    spread = ask - bid
    spread_pct = spread / ask

    resolved_iv = current_iv
    if resolved_iv is None:
        resolved_iv = implied_volatility(
            market_price=current_mid,
            S=S,
            K=K,
            T=current_T,
            r=r,
            option_type=opt,
            multiplier=multiplier,
            q=q,
        )
        if math.isnan(resolved_iv):
            resolved_iv = implied_volatility(
                market_price=ask,
                S=S,
                K=K,
                T=current_T,
                r=r,
                option_type=opt,
                multiplier=multiplier,
                q=q,
            )

    if resolved_iv is None or math.isnan(resolved_iv):
        raise ValueError(
            "Mevcut piyasa fiyatından geçerli bir Zımni Oynaklık (IV) çözülemedi; "
            "fiyat arbitraj sınırlarının dışında olabilir veya current_iv açıkça verilmelidir."
        )

    current_theo_price = bsm_price(S, K, current_T, r, resolved_iv, opt, multiplier, q)
    daily_theta = calculate_greeks(S, K, current_T, r, resolved_iv, opt, multiplier, q)["theta"]

    new_days = max(days_to_maturity - holding_days, 0.0)
    new_T = days_to_years(new_days)
    new_S = S * (1.0 + underlying_change_pct)
    new_iv = _resolve_shocked_iv(resolved_iv, iv_shock, iv_shock_mode)

    new_theo_price = bsm_price(new_S, K, new_T, r, new_iv, opt, multiplier, q)
    estimated_exit_price = _estimate_exit_price(
        new_theo_price=new_theo_price,
        bid=bid,
        ask=ask,
        new_days_to_maturity=new_days,
        exit_spread_mode=exit_spread_mode,
    )

    # Dayanak varlık fiyatı ve IV sabit tutularak yalnızca zaman geçişinin yarattığı toplam Theta erimesi
    time_only_price = bsm_price(S, K, new_T, r, resolved_iv, opt, multiplier, q)
    total_theta_decay = time_only_price - current_theo_price
    total_theta_decay_pct = (
        total_theta_decay / current_theo_price if current_theo_price > 0.0 else 0.0
    )

    entry_price = ask
    net_pnl = estimated_exit_price - entry_price
    net_return_pct = net_pnl / entry_price
    gross_theo_return_pct = (
        (new_theo_price - current_theo_price) / current_theo_price
        if current_theo_price > 0.0
        else 0.0
    )

    return {
        "option_type": opt,
        "entry_price": float(entry_price),
        "current_mid_price": float(current_mid),
        "current_theo_price": float(current_theo_price),
        "current_iv": float(resolved_iv),
        "spread": float(spread),
        "spread_pct": float(spread_pct),
        "new_underlying_price": float(new_S),
        "new_days_to_maturity": float(new_days),
        "new_iv": float(new_iv),
        "new_theo_price": float(new_theo_price),
        "estimated_exit_price": float(estimated_exit_price),
        "gross_theo_return_pct": float(gross_theo_return_pct),
        "net_pnl_per_warrant": float(net_pnl),
        "net_return_pct": float(net_return_pct),
        "daily_theta": float(daily_theta),
        "total_theta_decay": float(total_theta_decay),
        "total_theta_decay_pct": float(total_theta_decay_pct),
    }
