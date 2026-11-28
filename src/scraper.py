"""BIST aktif varant verilerini çekme, önbellekleme (cache) ve yedek veri modülü.

Öncelikli olarak İş Varant (`isvarant.com/piyasa-analiz/varant-izleme-ekrani`)
sayfasındaki tüm aktif BIST varant sözleşme bilgilerini ve piyasa fiyatlarını
çeker; başarılı çekimde `data/warrants_cache.parquet` dosyasına yazar.

Canlı bağlantı başarısız olursa (ör. ağ hatası veya piyasa dışı kesinti):
1. Varsa en son kaydedilen `data/warrants_cache.parquet` önbelleğini yükler.
2. Önbellek de yoksa `generate_mock_warrants()` yedek verisine düşer.
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from bs4 import BeautifulSoup

from src.pricing import (
    DEFAULT_RISK_FREE_RATE,
    bsm_price,
    days_to_years,
    implied_volatility,
    normalize_option_type,
)

REQUIRED_COLUMNS: list[str] = [
    "code",
    "underlying",
    "type",
    "strike",
    "expiry_days",
    "multiplier",
    "spot_price",
    "bid",
    "ask",
    "implied_vol",
]

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_PATH: Path = PROJECT_ROOT / "data" / "warrants_cache.parquet"
DEFAULT_CACHE_META_PATH: Path = PROJECT_ROOT / "data" / "warrants_cache_meta.json"

ISVARANT_WATCH_URL: str = "https://www.isvarant.com/piyasa-analiz/varant-izleme-ekrani"

_REQUEST_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
}


def _parse_tr_float(raw: Any) -> float | None:
    """Türkçe veya uluslararası sayı formatındaki değeri float'a çevirir."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return None if math.isnan(val) else val

    cleaned = str(raw).strip().replace("%", "").replace("TL", "").strip()
    if not cleaned or cleaned in {"-", "--", "N/A"}:
        return None
    cleaned = re.sub(r"[^\d,.\-]", "", cleaned)
    if not cleaned:
        return None
    if "," in cleaned and "." in cleaned:
        if cleaned.rfind(",") > cleaned.rfind("."):
            cleaned = cleaned.replace(".", "").replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")
    elif "," in cleaned:
        cleaned = cleaned.replace(",", ".")
    try:
        return float(cleaned)
    except ValueError:
        return None


def _extract_balanced_json_array(text: str, key: str) -> list[dict[str, Any]]:
    """Verilen JSON anahtarından sonra gelen köşeli parantez dizisini güvenli biçimde ayrıştırır."""
    idx = text.find(key)
    if idx == -1:
        return []
    start = text.find("[", idx)
    if start == -1:
        return []

    depth = 0
    in_str = False
    escaped = False
    for pos in range(start, len(text)):
        ch = text[pos]
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(text[start : pos + 1])
                        return parsed if isinstance(parsed, list) else []
                    except json.JSONDecodeError:
                        return []
    return []


def _decode_nextjs_rsc_payload(html: str) -> str:
    """Next.js App Router `self.__next_f.push` string parçalarını çözer."""
    chunks = re.findall(r'self\.__next_f\.push\(\[1,("(?:[^"\\]|\\.)*")\]\)', html, re.S)
    if not chunks:
        return ""
    parts: list[str] = []
    for chunk in chunks:
        try:
            parts.append(json.loads(chunk))
        except json.JSONDecodeError:
            continue
    return "".join(parts)


def _parse_isvarant_rsc(html: str) -> tuple[pd.DataFrame, str | None]:
    """İş Varant izleme sayfasındaki RSC JSON verisinden tüm aktif BIST varantlarını çıkarır."""
    joined = _decode_nextjs_rsc_payload(html)
    if not joined:
        return pd.DataFrame(columns=REQUIRED_COLUMNS), None

    snap_list = _extract_balanced_json_array(joined, '"snapData":')
    if not snap_list:
        return pd.DataFrame(columns=REQUIRED_COLUMNS), None

    snap_map: dict[str, dict[str, Any]] = {
        str(item["varantCode"]).strip().upper(): item
        for item in snap_list
        if isinstance(item, dict) and item.get("varantCode")
    }

    contracts: list[dict[str, Any]] = []
    pos = 0
    while True:
        idx = joined.find('"data":[{"id":', pos)
        if idx == -1:
            break
        arr = _extract_balanced_json_array(joined[idx:], '"data":')
        contracts.extend(arr)
        pos = idx + 20

    if not contracts:
        return pd.DataFrame(columns=REQUIRED_COLUMNS), None

    today = datetime.now().date()
    seen_codes: set[str] = set()
    rows_out: list[dict[str, Any]] = []
    latest_timestamp: str | None = None

    for contract in contracts:
        kisa_kod = str(contract.get("kisaKod", "")).strip().upper()
        if not kisa_kod or kisa_kod in seen_codes:
            continue

        # Yalnızca TL cinsinden fiyatlanan BIST Pay / Endeks varantları
        group = str(contract.get("group", "")).strip().upper()
        if group not in {"PAY", "ENDEKS"}:
            continue

        ozellik = str(contract.get("ozellikKodu", "V")).strip().upper()
        snap = snap_map.get(f"{kisa_kod}{ozellik}") or snap_map.get(kisa_kod)
        if not snap:
            continue

        kur_bilgisi = _parse_tr_float(snap.get("kurBilgisi")) or 1.0
        if kur_bilgisi > 1.05:
            continue

        bid = _parse_tr_float(snap.get("alis")) or _parse_tr_float(snap.get("piyasaAlis"))
        ask = _parse_tr_float(snap.get("satis")) or _parse_tr_float(snap.get("piyasaSatis"))
        if not bid or not ask or bid <= 0 or ask < bid:
            continue

        spot = _parse_tr_float(snap.get("egdeger"))
        if not spot or spot <= 0:
            d_alis = _parse_tr_float(snap.get("dayanakAlis"))
            d_satis = _parse_tr_float(snap.get("dayanakSatis"))
            if d_alis and d_satis and d_alis > 0 and d_satis > 0:
                spot = (d_alis + d_satis) / 2.0
        if not spot or spot <= 0:
            continue

        strike = _parse_tr_float(contract.get("islemeKoymaFiyatiSeviyesi"))
        multiplier = _parse_tr_float(contract.get("carpan"))
        if not strike or strike <= 0 or not multiplier or multiplier <= 0:
            continue

        vade_raw = str(contract.get("vade", "")).strip()
        try:
            expiry_date = datetime.strptime(vade_raw, "%d.%m.%Y").date()
        except ValueError:
            continue
        expiry_days = (expiry_date - today).days
        if expiry_days <= 0:
            continue

        raw_tur = str(contract.get("tur", "")).strip()
        try:
            opt_type = normalize_option_type(raw_tur)
        except ValueError:
            continue

        underlying = str(
            contract.get("dayanak") or snap.get("dayanakVarlik") or ""
        ).strip().upper()
        if not underlying:
            continue

        raw_iv = _parse_tr_float(contract.get("ortukOynaklık"))
        if raw_iv is not None and raw_iv > 3.0:
            raw_iv /= 100.0

        if raw_iv is None or raw_iv <= 0:
            mid = (bid + ask) / 2.0
            solved = implied_volatility(
                market_price=mid,
                S=spot,
                K=strike,
                T=days_to_years(expiry_days),
                r=DEFAULT_RISK_FREE_RATE,
                option_type=opt_type,
                multiplier=multiplier,
            )
            if math.isnan(solved):
                continue
            raw_iv = solved

        zaman_str = str(snap.get("zaman") or "").strip()
        if zaman_str and (latest_timestamp is None or zaman_str > latest_timestamp):
            latest_timestamp = zaman_str

        seen_codes.add(kisa_kod)
        rows_out.append(
            {
                "code": kisa_kod,
                "underlying": underlying,
                "type": opt_type,
                "strike": float(strike),
                "expiry_days": int(expiry_days),
                "multiplier": float(multiplier),
                "spot_price": float(spot),
                "bid": round(float(bid), 2),
                "ask": round(float(ask), 2),
                "implied_vol": round(float(raw_iv), 4),
            }
        )

    if not rows_out:
        return pd.DataFrame(columns=REQUIRED_COLUMNS), None
    return pd.DataFrame(rows_out, columns=REQUIRED_COLUMNS), latest_timestamp


def _extract_column_map(headers: list[str]) -> dict[str, int]:
    """Standart HTML tablo başlıklarını sütun adlarıyla eşleştirir."""
    mapping: dict[str, int] = {}
    patterns: dict[str, tuple[str, ...]] = {
        "code": ("kod", "varant", "sembol", "code"),
        "underlying": ("dayanak", "hisse", "underlying"),
        "type": ("tip", "tür", "call/put", "al/sat", "type"),
        "strike": ("kullanım", "egzersiz", "strike"),
        "expiry_days": ("kalan gün", "vade", "gün", "expiry"),
        "multiplier": ("çarpan", "dönüşüm", "multiplier"),
        "spot_price": ("spot", "dayanak fiyat", "dayanak son"),
        "bid": ("alış", "alis", "bid"),
        "ask": ("satış", "satis", "ask"),
        "implied_vol": ("zımni", "örtük", "volatilite", "oynaklık", "iv"),
    }
    for idx, header in enumerate(headers):
        h_low = header.strip().lower()
        for target_col, keys in patterns.items():
            if target_col not in mapping and any(k in h_low for k in keys):
                mapping[target_col] = idx
    return mapping


def _parse_html_tables(html: str) -> pd.DataFrame:
    """Yedek HTML tablo ayrıştırıcısı."""
    soup = BeautifulSoup(html, "html.parser")
    rows_out: list[dict[str, Any]] = []

    for table in soup.find_all("table"):
        header_cells = [th.get_text(" ", strip=True) for th in table.find_all("th")]
        col_map = _extract_column_map(header_cells)
        if not {"code", "strike", "bid", "ask"}.issubset(col_map.keys()):
            continue

        for tr in table.find_all("tr"):
            cells = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
            if len(cells) < len(header_cells) or not cells:
                continue

            code = cells[col_map["code"]].strip().upper()
            if not re.match(r"^[A-Z0-9]{4,8}$", code):
                continue

            bid = _parse_tr_float(cells[col_map["bid"]])
            ask = _parse_tr_float(cells[col_map["ask"]])
            strike = _parse_tr_float(cells[col_map["strike"]])
            spot_price = (
                _parse_tr_float(cells[col_map["spot_price"]])
                if "spot_price" in col_map
                else None
            )
            if not bid or not ask or not strike or not spot_price or bid <= 0 or ask < bid:
                continue

            underlying = (
                cells[col_map["underlying"]].strip().upper()
                if "underlying" in col_map
                else code[:5]
            )
            raw_type = cells[col_map["type"]] if "type" in col_map else "call"
            try:
                opt_type = normalize_option_type(raw_type)
            except ValueError:
                opt_type = "call"

            expiry_days = (
                _parse_tr_float(cells[col_map["expiry_days"]])
                if "expiry_days" in col_map
                else 30.0
            )
            multiplier = (
                _parse_tr_float(cells[col_map["multiplier"]])
                if "multiplier" in col_map
                else 1.0
            )
            days_val = float(expiry_days) if expiry_days and expiry_days > 0 else 30.0
            mult_val = float(multiplier) if multiplier and multiplier > 0 else 1.0

            raw_iv = (
                _parse_tr_float(cells[col_map["implied_vol"]])
                if "implied_vol" in col_map
                else None
            )
            if raw_iv is not None and raw_iv > 3.0:
                raw_iv /= 100.0
            if raw_iv is None or raw_iv <= 0:
                raw_iv = implied_volatility(
                    market_price=(bid + ask) / 2.0,
                    S=spot_price,
                    K=strike,
                    T=days_to_years(days_val),
                    r=DEFAULT_RISK_FREE_RATE,
                    option_type=opt_type,
                    multiplier=mult_val,
                )
            if raw_iv is None or math.isnan(raw_iv):
                continue

            rows_out.append(
                {
                    "code": code,
                    "underlying": underlying,
                    "type": opt_type,
                    "strike": float(strike),
                    "expiry_days": int(round(days_val)),
                    "multiplier": float(mult_val),
                    "spot_price": float(spot_price),
                    "bid": round(float(bid), 2),
                    "ask": round(float(ask), 2),
                    "implied_vol": round(float(raw_iv), 4),
                }
            )

    if not rows_out:
        return pd.DataFrame(columns=REQUIRED_COLUMNS)
    return pd.DataFrame(rows_out, columns=REQUIRED_COLUMNS)


def _round_tick(price: float, tick: float = 0.01) -> float:
    """BIST varant fiyat adımına (varsayılan 0.01 TL) yuvarlar."""
    return max(round(round(price / tick) * tick, 2), tick)


def generate_mock_warrants(r: float = DEFAULT_RISK_FREE_RATE) -> pd.DataFrame:
    """Gerçekçi BIST parametreleriyle 30 adet örnek Call/Put varant üretir."""
    specs: list[dict[str, Any]] = [
        # THYAO (spot ~ 310.0)
        {"code": "THYAA", "underlying": "THYAO", "type": "call", "spot": 310.0, "strike": 300.0, "days": 42, "mult": 0.1, "iv": 0.44, "spread_pct": 0.018},
        {"code": "THYAB", "underlying": "THYAO", "type": "call", "spot": 310.0, "strike": 320.0, "days": 30, "mult": 0.1, "iv": 0.46, "spread_pct": 0.025},
        {"code": "THYAC", "underlying": "THYAO", "type": "call", "spot": 310.0, "strike": 355.0, "days": 18, "mult": 0.1, "iv": 0.49, "spread_pct": 0.065},
        {"code": "THYPA", "underlying": "THYAO", "type": "put", "spot": 310.0, "strike": 315.0, "days": 38, "mult": 0.1, "iv": 0.45, "spread_pct": 0.022},
        {"code": "THYPB", "underlying": "THYAO", "type": "put", "spot": 310.0, "strike": 300.0, "days": 28, "mult": 0.1, "iv": 0.47, "spread_pct": 0.030},
        {"code": "THYPC", "underlying": "THYAO", "type": "put", "spot": 310.0, "strike": 308.0, "days": 4, "mult": 0.1, "iv": 0.52, "spread_pct": 0.025},

        # YKBNK (spot ~ 32.50)
        {"code": "YKBAA", "underlying": "YKBNK", "type": "call", "spot": 32.5, "strike": 31.0, "days": 45, "mult": 1.0, "iv": 0.50, "spread_pct": 0.019},
        {"code": "YKBAB", "underlying": "YKBNK", "type": "call", "spot": 32.5, "strike": 33.5, "days": 30, "mult": 1.0, "iv": 0.52, "spread_pct": 0.027},
        {"code": "YKBAC", "underlying": "YKBNK", "type": "call", "spot": 32.5, "strike": 33.0, "days": 4, "mult": 1.0, "iv": 0.55, "spread_pct": 0.025},
        {"code": "YKBPA", "underlying": "YKBNK", "type": "put", "spot": 32.5, "strike": 33.5, "days": 40, "mult": 1.0, "iv": 0.51, "spread_pct": 0.021},
        {"code": "YKBPB", "underlying": "YKBNK", "type": "put", "spot": 32.5, "strike": 31.5, "days": 26, "mult": 1.0, "iv": 0.53, "spread_pct": 0.028},
        {"code": "YKBPC", "underlying": "YKBNK", "type": "put", "spot": 32.5, "strike": 28.5, "days": 19, "mult": 1.0, "iv": 0.56, "spread_pct": 0.072},

        # GARAN (spot ~ 124.0)
        {"code": "GARAA", "underlying": "GARAN", "type": "call", "spot": 124.0, "strike": 120.0, "days": 50, "mult": 0.25, "iv": 0.48, "spread_pct": 0.017},
        {"code": "GARAB", "underlying": "GARAN", "type": "call", "spot": 124.0, "strike": 128.0, "days": 32, "mult": 0.25, "iv": 0.50, "spread_pct": 0.026},
        {"code": "GARAC", "underlying": "GARAN", "type": "call", "spot": 124.0, "strike": 144.0, "days": 16, "mult": 0.25, "iv": 0.54, "spread_pct": 0.068},
        {"code": "GARPA", "underlying": "GARAN", "type": "put", "spot": 124.0, "strike": 127.0, "days": 44, "mult": 0.25, "iv": 0.49, "spread_pct": 0.020},
        {"code": "GARPB", "underlying": "GARAN", "type": "put", "spot": 124.0, "strike": 120.0, "days": 27, "mult": 0.25, "iv": 0.51, "spread_pct": 0.029},
        {"code": "GARPC", "underlying": "GARAN", "type": "put", "spot": 124.0, "strike": 123.0, "days": 3, "mult": 0.25, "iv": 0.55, "spread_pct": 0.025},

        # AKBNK (spot ~ 64.0)
        {"code": "AKBAA", "underlying": "AKBNK", "type": "call", "spot": 64.0, "strike": 62.0, "days": 48, "mult": 0.5, "iv": 0.49, "spread_pct": 0.018},
        {"code": "AKBAB", "underlying": "AKBNK", "type": "call", "spot": 64.0, "strike": 66.5, "days": 29, "mult": 0.5, "iv": 0.51, "spread_pct": 0.028},
        {"code": "AKBAC", "underlying": "AKBNK", "type": "call", "spot": 64.0, "strike": 74.0, "days": 21, "mult": 0.5, "iv": 0.54, "spread_pct": 0.075},
        {"code": "AKBPA", "underlying": "AKBNK", "type": "put", "spot": 64.0, "strike": 66.0, "days": 41, "mult": 0.5, "iv": 0.50, "spread_pct": 0.022},
        {"code": "AKBPB", "underlying": "AKBNK", "type": "put", "spot": 64.0, "strike": 61.5, "days": 26, "mult": 0.5, "iv": 0.52, "spread_pct": 0.031},
        {"code": "AKBPC", "underlying": "AKBNK", "type": "put", "spot": 64.0, "strike": 63.5, "days": 4, "mult": 0.5, "iv": 0.56, "spread_pct": 0.025},

        # EREGL (spot ~ 52.0)
        {"code": "EREAA", "underlying": "EREGL", "type": "call", "spot": 52.0, "strike": 50.0, "days": 55, "mult": 0.5, "iv": 0.43, "spread_pct": 0.016},
        {"code": "EREAB", "underlying": "EREGL", "type": "call", "spot": 52.0, "strike": 53.5, "days": 34, "mult": 0.5, "iv": 0.45, "spread_pct": 0.024},
        {"code": "EREAC", "underlying": "EREGL", "type": "call", "spot": 52.0, "strike": 59.0, "days": 20, "mult": 0.5, "iv": 0.48, "spread_pct": 0.062},
        {"code": "EREPA", "underlying": "EREGL", "type": "put", "spot": 52.0, "strike": 53.5, "days": 46, "mult": 0.5, "iv": 0.44, "spread_pct": 0.020},
        {"code": "EREPB", "underlying": "EREGL", "type": "put", "spot": 52.0, "strike": 50.0, "days": 28, "mult": 0.5, "iv": 0.46, "spread_pct": 0.030},
        {"code": "EREPC", "underlying": "EREGL", "type": "put", "spot": 52.0, "strike": 52.5, "days": 4, "mult": 1.0, "iv": 0.50, "spread_pct": 0.025},
    ]

    records: list[dict[str, Any]] = []
    for item in specs:
        mid = bsm_price(
            S=item["spot"],
            K=item["strike"],
            T=days_to_years(item["days"]),
            r=r,
            sigma=item["iv"],
            option_type=item["type"],
            multiplier=item["mult"],
        )
        half_sp = max(mid * item["spread_pct"] / 2.0, 0.01)
        bid = _round_tick(max(mid - half_sp, 0.01))
        ask = _round_tick(max(mid + half_sp, bid + 0.01))

        rounded_mid = (bid + ask) / 2.0
        solved_iv = implied_volatility(
            market_price=rounded_mid,
            S=item["spot"],
            K=item["strike"],
            T=days_to_years(item["days"]),
            r=r,
            option_type=item["type"],
            multiplier=item["mult"],
        )
        final_iv = item["iv"] if math.isnan(solved_iv) else solved_iv

        records.append(
            {
                "code": item["code"],
                "underlying": item["underlying"],
                "type": item["type"],
                "strike": float(item["strike"]),
                "expiry_days": int(item["days"]),
                "multiplier": float(item["mult"]),
                "spot_price": float(item["spot"]),
                "bid": float(bid),
                "ask": float(ask),
                "implied_vol": round(float(final_iv), 4),
            }
        )

    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    df = pd.DataFrame(records, columns=REQUIRED_COLUMNS)
    df.attrs["data_source"] = "mock"
    df.attrs["fetched_at"] = now_iso
    df.attrs["market_timestamp"] = now_iso
    return df


def _save_cache(
    df: pd.DataFrame,
    cache_path: Path,
    meta_path: Path,
    fetched_at: str,
    market_timestamp: str,
    source_url: str,
) -> None:
    """Çekilen canlı veriyi parquet dosyasına ve zaman damgasını meta JSON'a kaydeder."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    meta = {
        "fetched_at": fetched_at,
        "market_timestamp": market_timestamp,
        "source_url": source_url,
        "row_count": len(df),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_cache(cache_path: Path, meta_path: Path) -> pd.DataFrame | None:
    """Varsa kaydedilmiş gerçek varant önbelleğini ve zaman damgasını yükler."""
    if not cache_path.exists():
        return None
    try:
        df = pd.read_parquet(cache_path)
    except Exception:
        return None
    if df.empty:
        return None

    mtime_str = datetime.fromtimestamp(cache_path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    fetched_at = mtime_str
    market_timestamp = mtime_str
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            fetched_at = str(meta.get("fetched_at") or mtime_str)
            market_timestamp = str(meta.get("market_timestamp") or fetched_at)
        except Exception:
            pass

    df.attrs["data_source"] = "cache"
    df.attrs["fetched_at"] = fetched_at
    df.attrs["market_timestamp"] = market_timestamp
    return df


def fetch_warrants(
    timeout: int = 12,
    use_mock_fallback: bool = True,
    cache_path: Path = DEFAULT_CACHE_PATH,
    meta_path: Path = DEFAULT_CACHE_META_PATH,
) -> pd.DataFrame:
    """Aktif BIST varantlarını çeker; önbellek ve mock yedek katmanlarını yönetir.

    Akış:
        1. İş Varant canlı izleme sayfasından veriyi çekmeyi dener; başarılıysa
           `data/warrants_cache.parquet` dosyasına kaydeder.
        2. Bağlantı başarısızsa önce son kaydedilen önbelleği (`cache`) yükler.
        3. Önbellek de yoksa `generate_mock_warrants()` yedeğine (`mock`) düşer.
    """
    try:
        resp = requests.get(ISVARANT_WATCH_URL, headers=_REQUEST_HEADERS, timeout=timeout)
        if resp.status_code == 200 and resp.text:
            parsed_df, market_ts = _parse_isvarant_rsc(resp.text)
            if parsed_df.empty:
                parsed_df = _parse_html_tables(resp.text)

            if not parsed_df.empty:
                fetched_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                display_market_ts = (
                    market_ts.replace("T", " ") if market_ts else fetched_at
                )
                _save_cache(
                    df=parsed_df,
                    cache_path=cache_path,
                    meta_path=meta_path,
                    fetched_at=fetched_at,
                    market_timestamp=display_market_ts,
                    source_url=ISVARANT_WATCH_URL,
                )
                parsed_df.attrs["data_source"] = "live"
                parsed_df.attrs["fetched_at"] = fetched_at
                parsed_df.attrs["market_timestamp"] = display_market_ts
                parsed_df.attrs["source_url"] = ISVARANT_WATCH_URL
                return parsed_df
    except requests.RequestException:
        pass

    cached_df = _load_cache(cache_path=cache_path, meta_path=meta_path)
    if cached_df is not None:
        return cached_df

    if use_mock_fallback:
        return generate_mock_warrants()

    empty_df = pd.DataFrame(columns=REQUIRED_COLUMNS)
    empty_df.attrs["data_source"] = "empty"
    empty_df.attrs["fetched_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    empty_df.attrs["market_timestamp"] = empty_df.attrs["fetched_at"]
    return empty_df
