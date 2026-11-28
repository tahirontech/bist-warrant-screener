"""Varant tarama, yön/likidite eleme, başabaş ve sıralama (Advisor) motoru."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.pricing import (
    DEFAULT_RISK_FREE_RATE,
    calculate_greeks,
    days_to_years,
    normalize_option_type,
)
from src.simulator import IVShockMode, SpreadMode, simulate_warrant_scenario


def calculate_breakeven_price(
    strike: float,
    ask: float,
    multiplier: float,
    option_type: str,
) -> float:
    """Vade sonu başabaş (breakeven) dayanak varlık fiyatını hesaplar."""
    opt = normalize_option_type(option_type)
    cost_per_underlying = ask / multiplier
    if opt == "call":
        return float(strike + cost_per_underlying)
    return float(max(strike - cost_per_underlying, 0.0))


def _simulate_with_fallback(
    spot: float,
    strike: float,
    expiry_days: float,
    opt_type: str,
    bid: float,
    ask: float,
    holding_days: float,
    underlying_change_pct: float,
    iv_shock: float,
    iv_shock_mode: IVShockMode,
    multiplier: float,
    r: float,
    iv_val: float | None,
    exit_spread_mode: SpreadMode,
) -> dict[str, float | str] | None:
    """Önce piyasa orta fiyatından IV çözerek simüle eder; olmazsa verilen IV ile dener."""
    try:
        return simulate_warrant_scenario(
            S=spot,
            K=strike,
            days_to_maturity=expiry_days,
            option_type=opt_type,
            bid=bid,
            ask=ask,
            holding_days=holding_days,
            underlying_change_pct=underlying_change_pct,
            iv_shock=iv_shock,
            iv_shock_mode=iv_shock_mode,
            multiplier=multiplier,
            r=r,
            current_iv=None,
            exit_spread_mode=exit_spread_mode,
        )
    except ValueError:
        if iv_val is None or iv_val <= 0:
            return None
        try:
            return simulate_warrant_scenario(
                S=spot,
                K=strike,
                days_to_maturity=expiry_days,
                option_type=opt_type,
                bid=bid,
                ask=ask,
                holding_days=holding_days,
                underlying_change_pct=underlying_change_pct,
                iv_shock=iv_shock,
                iv_shock_mode=iv_shock_mode,
                multiplier=multiplier,
                r=r,
                current_iv=iv_val,
                exit_spread_mode=exit_spread_mode,
            )
        except ValueError:
            return None


def rank_warrants(
    warrants_df: pd.DataFrame,
    underlying: str,
    holding_days: float,
    underlying_change_pct: float,
    iv_shock: float = 0.0,
    iv_shock_mode: IVShockMode = "absolute",
    max_spread_pct: float = 0.05,
    min_expiry_days: float = 5.0,
    r: float = DEFAULT_RISK_FREE_RATE,
    theta_penalty_weight: float = 0.5,
    exit_spread_mode: SpreadMode = "fixed",
) -> pd.DataFrame:
    """Belirtilen senaryo için uygun varantları yön/likidite açısından eler ve sıralar.

    Eleme Kuralları:
        - Seçilen dayanak varlık (`underlying`) ile eşleşmeyenler elenir
          (`'ALL'` veya `'TÜMÜ'` verilirse tüm dayanak varlıklar taranır).
        - Yön Filtresi: `underlying_change_pct < 0` ise yalnızca `'put'`,
          `underlying_change_pct > 0` ise yalnızca `'call'` varantları havuza alınır.
        - Alış-satış makası `(ask - bid) / ask > max_spread_pct` olanlar elenir
          (varsayılan %5).
        - Vadeye kalan günü `expiry_days < min_expiry_days` olanlar elenir
          (varsayılan 5 gün).

    Sıralama Mantığı:
        Net yüzdesel getiri (`net_return_pct`) ile toplam Theta erimesinin
        büyüklüğünü (`abs(total_theta_decay_pct)`) birlikte değerlendiren
        `advisor_score = net_return_pct - theta_penalty_weight * abs(total_theta_decay_pct)`
        değerine göre büyükten küçüğe sıralanır.
    """
    empty_stats = {
        "total_candidates": 0,
        "filtered_direction": 0,
        "filtered_spread": 0,
        "filtered_expiry": 0,
        "eligible_count": 0,
    }
    if warrants_df.empty:
        empty_result = pd.DataFrame()
        empty_result.attrs["filter_stats"] = empty_stats
        return empty_result

    df = warrants_df.copy()
    target_underlying = underlying.strip().upper()
    if target_underlying not in {"ALL", "TÜMÜ"}:
        df = df[df["underlying"].astype(str).str.upper() == target_underlying]

    total_candidates = len(df)
    if total_candidates == 0:
        empty_result = pd.DataFrame()
        empty_result.attrs["filter_stats"] = empty_stats
        return empty_result

    df["norm_type"] = df["type"].astype(str).str.strip().str.lower()
    if underlying_change_pct < 0:
        direction_ok = df["norm_type"] == "put"
    elif underlying_change_pct > 0:
        direction_ok = df["norm_type"] == "call"
    else:
        direction_ok = df["norm_type"].isin({"call", "put"})

    filtered_direction = int((~direction_ok).sum())
    dir_df = df[direction_ok].copy()

    valid_quotes = (dir_df["bid"] > 0) & (dir_df["ask"] >= dir_df["bid"]) & (dir_df["ask"] > 0)
    dir_df["spread_pct_calc"] = (dir_df["ask"] - dir_df["bid"]) / dir_df["ask"].where(
        dir_df["ask"] > 0, other=1.0
    )
    spread_ok = dir_df["spread_pct_calc"] <= max_spread_pct
    expiry_ok = dir_df["expiry_days"] >= min_expiry_days

    filtered_spread = int((valid_quotes & ~spread_ok).sum() + (~valid_quotes).sum())
    filtered_expiry = int((valid_quotes & spread_ok & ~expiry_ok).sum())

    eligible_df = dir_df[valid_quotes & spread_ok & expiry_ok].copy()

    rows: list[dict[str, Any]] = []
    for _, row in eligible_df.iterrows():
        spot = float(row["spot_price"])
        strike = float(row["strike"])
        expiry_days = float(row["expiry_days"])
        multiplier = float(row["multiplier"])
        bid = float(row["bid"])
        ask = float(row["ask"])
        opt_type = str(row["norm_type"])
        raw_iv = row.get("implied_vol")
        iv_val = None if pd.isna(raw_iv) else float(raw_iv)

        sim = _simulate_with_fallback(
            spot=spot,
            strike=strike,
            expiry_days=expiry_days,
            opt_type=opt_type,
            bid=bid,
            ask=ask,
            holding_days=holding_days,
            underlying_change_pct=underlying_change_pct,
            iv_shock=iv_shock,
            iv_shock_mode=iv_shock_mode,
            multiplier=multiplier,
            r=r,
            iv_val=iv_val,
            exit_spread_mode=exit_spread_mode,
        )
        if sim is None:
            continue

        used_iv = float(sim["current_iv"])
        greeks = calculate_greeks(
            S=spot,
            K=strike,
            T=days_to_years(expiry_days),
            r=r,
            sigma=used_iv,
            option_type=opt_type,
            multiplier=multiplier,
        )

        mid_price = float(sim["current_mid_price"])
        daily_theta_tl = float(greeks["theta"])
        daily_theta_pct = (daily_theta_tl / mid_price) if mid_price > 0 else 0.0
        eff_leverage = (abs(greeks["delta"]) * spot / mid_price) if mid_price > 0 else 0.0
        breakeven_price = calculate_breakeven_price(strike, ask, multiplier, opt_type)
        breakeven_pct = ((breakeven_price - spot) / spot) if spot > 0 else 0.0

        net_ret = float(sim["net_return_pct"])
        total_theta_pct = float(sim["total_theta_decay_pct"])
        advisor_score = net_ret - theta_penalty_weight * abs(total_theta_pct)

        rows.append(
            {
                "code": str(row["code"]),
                "underlying": str(row["underlying"]),
                "type": str(sim["option_type"]),
                "strike": strike,
                "expiry_days": int(round(expiry_days)),
                "multiplier": multiplier,
                "spot_price": spot,
                "bid": bid,
                "ask": ask,
                "spread_pct": float(sim["spread_pct"]),
                "implied_vol": used_iv,
                "delta": float(greeks["delta"]),
                "gamma": float(greeks["gamma"]),
                "vega": float(greeks["vega"]),
                "effective_leverage": float(eff_leverage),
                "breakeven_price": breakeven_price,
                "breakeven_pct": float(breakeven_pct),
                "daily_theta": daily_theta_tl,
                "daily_theta_pct": float(daily_theta_pct),
                "new_theo_price": float(sim["new_theo_price"]),
                "estimated_exit_price": float(sim["estimated_exit_price"]),
                "net_pnl_per_warrant": float(sim["net_pnl_per_warrant"]),
                "net_return_pct": net_ret,
                "total_theta_decay": float(sim["total_theta_decay"]),
                "total_theta_decay_pct": total_theta_pct,
                "advisor_score": float(advisor_score),
            }
        )

    result_df = pd.DataFrame(rows)
    if not result_df.empty:
        result_df = (
            result_df.sort_values(
                by=["advisor_score", "net_return_pct"],
                ascending=[False, False],
            )
            .reset_index(drop=True)
        )

    result_df.attrs["filter_stats"] = {
        "total_candidates": total_candidates,
        "filtered_direction": filtered_direction,
        "filtered_spread": filtered_spread,
        "filtered_expiry": filtered_expiry,
        "eligible_count": len(result_df),
    }
    return result_df
