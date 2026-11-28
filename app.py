"""BIST Dinamik Varant Tarayıcı ve Seçim Motoru - Streamlit Dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.advisor import rank_warrants
from src.llm_analyst import analyze_top_warrants
from src.pricing import DEFAULT_RISK_FREE_RATE
from src.scraper import fetch_warrants


def _inject_dark_theme_css() -> None:
    """Koyu tema ile uyumlu kart, üst boşluk ve tipografi stillerini enjekte eder."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #0e1117;
            color: #e6edf3;
        }
        .block-container {
            padding-top: 2.5rem;
            padding-bottom: 2rem;
        }
        .ai-insight-card {
            background: linear-gradient(145deg, #131c2b 0%, #172234 100%);
            border: 1px solid #2f4b7c;
            border-left: 4px solid #58a6ff;
            border-radius: 12px;
            padding: 18px 20px;
            margin-top: 10px;
            margin-bottom: 16px;
        }
        .ai-insight-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #79c0ff;
            margin-bottom: 8px;
        }
        .warrant-card {
            background: linear-gradient(145deg, #161b22 0%, #1c222d 100%);
            border: 1px solid #30363d;
            border-radius: 12px;
            padding: 16px 18px;
            margin-bottom: 10px;
        }
        .warrant-card-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 8px;
        }
        .warrant-code {
            font-size: 1.25rem;
            font-weight: 700;
            color: #f0f6fc;
            letter-spacing: 0.5px;
        }
        .badge-call {
            background-color: rgba(46, 160, 67, 0.2);
            color: #3fb950;
            border: 1px solid rgba(63, 185, 80, 0.45);
            padding: 2px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
        }
        .badge-put {
            background-color: rgba(248, 81, 73, 0.2);
            color: #ff7b72;
            border: 1px solid rgba(255, 123, 114, 0.45);
            padding: 2px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
        }
        .card-sub {
            color: #8b949e;
            font-size: 0.85rem;
            margin-bottom: 10px;
        }
        .card-metric-row {
            display: flex;
            justify-content: space-between;
            font-size: 0.88rem;
            padding: 4px 0;
            border-top: 1px solid rgba(48, 54, 61, 0.6);
        }
        .metric-pos { color: #3fb950; font-weight: 700; }
        .metric-neg { color: #ff7b72; font-weight: 700; }
        .metric-accent { color: #58a6ff; font-weight: 700; }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(ttl=300, show_spinner="BIST varant verileri yükleniyor...")
def _load_warrant_universe() -> tuple[pd.DataFrame, dict[str, str]]:
    df = fetch_warrants(use_mock_fallback=True)
    meta = {
        "data_source": str(df.attrs.get("data_source", "mock")),
        "fetched_at": str(df.attrs.get("fetched_at", "-")),
        "market_timestamp": str(df.attrs.get("market_timestamp", "-")),
    }
    return df, meta


def _render_data_source_banner(meta: dict[str, str], row_count: int) -> None:
    source = meta.get("data_source", "mock")
    market_ts = meta.get("market_timestamp", "-")
    fetched_at = meta.get("fetched_at", "-")

    if source == "live":
        st.success(
            f"Canlı BIST varant verisi aktif (İş Varant) — {row_count} aktif varant | "
            f"Piyasa Verisi Zamanı: {market_ts} | Son Çekim: {fetched_at}"
        )
    elif source == "cache":
        st.info(
            f"Canlı bağlantıya ulaşılamadığı için önbelleğe alınmış son gerçek BIST verisi "
            f"(`data/warrants_cache.parquet`) kullanılıyor — {row_count} varant | "
            f"Piyasa Verisi Zamanı: {market_ts} | Önbellek Kaydı: {fetched_at}"
        )
    else:
        st.warning(
            f"Canlı veri ve yerel önbellek bulunamadığı için örnek piyasa parametreleriyle "
            f"üretilmiş yedek veri seti ({row_count} varant) kullanılıyor | Tarih: {fetched_at}"
        )


def _render_top_cards(ranked_df: pd.DataFrame, investment_amount: float) -> pd.DataFrame:
    profitable_df = ranked_df[ranked_df["net_return_pct"] > 0.0].head(3).copy()
    if profitable_df.empty:
        st.warning(
            "Seçili yön ve süre senaryosunda makas maliyeti düşüldükten sonra pozitif net kâr "
            "üreten varant bulunamadı. Hedef değişimi artırmayı veya süreyi kısaltmayı deneyin."
        )
        return profitable_df

    cols = st.columns(3)
    for idx, (_, row) in enumerate(profitable_df.iterrows()):
        opt_type = str(row["type"]).upper()
        badge_cls = "badge-call" if opt_type == "CALL" else "badge-put"
        net_ret_pct = row["net_return_pct"] * 100.0
        daily_theta_pct = row["daily_theta_pct"] * 100.0
        spread_pct = row["spread_pct"] * 100.0

        ask_price = float(row["ask"])
        quantity = int(investment_amount // ask_price) if ask_price > 0 else 0
        net_profit_tl = quantity * float(row["net_pnl_per_warrant"])
        breakeven_price = float(row["breakeven_price"])
        breakeven_pct = float(row["breakeven_pct"]) * 100.0

        with cols[idx]:
            st.markdown(
                f"""
                <div class="warrant-card">
                    <div class="warrant-card-header">
                        <span class="warrant-code">#{idx + 1} {row['code']}</span>
                        <span class="{badge_cls}">{opt_type}</span>
                    </div>
                    <div class="card-sub">
                        {row['underlying']} (Spot: {row['spot_price']:.2f} TL) &bull;
                        Kullanım: {row['strike']:.2f} TL &bull; Vade: {int(row['expiry_days'])} gün
                    </div>
                    <div class="card-metric-row">
                        <span>Net Getiri (Makas Sonrası)</span>
                        <span class="metric-pos">{net_ret_pct:+.2f}%</span>
                    </div>
                    <div class="card-metric-row">
                        <span>Alınabilecek Adet</span>
                        <span class="metric-accent">{quantity:,} adet</span>
                    </div>
                    <div class="card-metric-row">
                        <span>Senaryo Net Kârı</span>
                        <span class="metric-pos">{net_profit_tl:+,.0f} TL</span>
                    </div>
                    <div class="card-metric-row">
                        <span>Vade Sonu Başabaş Fiyatı</span>
                        <span>{breakeven_price:.2f} TL ({breakeven_pct:+.2f}%)</span>
                    </div>
                    <div class="card-metric-row">
                        <span>Günlük Theta Erimesi</span>
                        <span class="metric-neg">{daily_theta_pct:.2f}% ({row['daily_theta']:+.4f} TL)</span>
                    </div>
                    <div class="card-metric-row">
                        <span>Alış / Satış (Makas)</span>
                        <span>{row['bid']:.2f} / {row['ask']:.2f} TL ({spread_pct:.2f}%)</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    return profitable_df


def _render_scatter_chart(ranked_df: pd.DataFrame) -> None:
    plot_df = ranked_df.copy()
    plot_df["Net Getiri (%)"] = plot_df["net_return_pct"] * 100.0
    plot_df["Günlük Theta Erimesi (%)"] = plot_df["daily_theta_pct"].abs() * 100.0
    plot_df["Makas (%)"] = plot_df["spread_pct"] * 100.0
    plot_df["Zımni Oynaklık (%)"] = plot_df["implied_vol"] * 100.0
    plot_df["Tip"] = plot_df["type"].str.upper()

    fig = px.scatter(
        plot_df,
        x="Günlük Theta Erimesi (%)",
        y="Net Getiri (%)",
        color="Tip",
        size="effective_leverage",
        text="code",
        color_discrete_map={"CALL": "#3fb950", "PUT": "#ff7b72"},
        hover_data={
            "code": True,
            "underlying": True,
            "strike": ":.2f",
            "expiry_days": True,
            "ask": ":.2f",
            "Makas (%)": ":.2f",
            "Zımni Oynaklık (%)": ":.1f",
            "breakeven_price": ":.2f",
            "new_theo_price": ":.3f",
            "Net Getiri (%)": ":.2f",
            "Günlük Theta Erimesi (%)": ":.2f",
            "effective_leverage": ":.1f",
            "Tip": False,
        },
        template="plotly_dark",
        title="Net Getiri (%) vs. Günlük Theta Erimesi (%)",
    )
    fig.update_traces(
        textposition="top center",
        marker=dict(opacity=0.88, line=dict(width=1, color="#e6edf3")),
    )
    fig.add_hline(y=0.0, line_dash="dash", line_color="#8b949e", opacity=0.6)
    fig.update_layout(
        paper_bgcolor="#0e1117",
        plot_bgcolor="#161b22",
        font=dict(color="#e6edf3"),
        height=470,
        margin=dict(l=20, r=20, t=75, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1),
    )
    st.plotly_chart(fig, width="stretch", theme=None)


def _render_comparison_table(ranked_df: pd.DataFrame, investment_amount: float) -> None:
    quantities = (investment_amount // ranked_df["ask"]).astype(int)
    net_profits_tl = quantities * ranked_df["net_pnl_per_warrant"]

    table_df = pd.DataFrame(
        {
            "Varant": ranked_df["code"],
            "Dayanak": ranked_df["underlying"],
            "Tip": ranked_df["type"].str.upper(),
            "Kullanım": ranked_df["strike"],
            "Vade (Gün)": ranked_df["expiry_days"],
            "Çarpan": ranked_df["multiplier"],
            "Alış": ranked_df["bid"],
            "Satış": ranked_df["ask"],
            "Makas (%)": ranked_df["spread_pct"] * 100.0,
            "IV (%)": ranked_df["implied_vol"] * 100.0,
            "Delta": ranked_df["delta"],
            "Etkin Kaldıraç": ranked_df["effective_leverage"],
            "Başabaş": ranked_df["breakeven_price"],
            "Alınacak Adet": quantities,
            "Net Kâr (TL)": net_profits_tl,
            "Günlük Theta (%)": ranked_df["daily_theta_pct"] * 100.0,
            "Toplam Theta Erimesi (%)": ranked_df["total_theta_decay_pct"] * 100.0,
            "Tahmini Çıkış": ranked_df["estimated_exit_price"],
            "Net Getiri (%)": ranked_df["net_return_pct"] * 100.0,
            "Danışman Skoru": ranked_df["advisor_score"] * 100.0,
        }
    )

    st.dataframe(
        table_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Kullanım": st.column_config.NumberColumn(format="%.2f TL"),
            "Alış": st.column_config.NumberColumn(format="%.2f TL"),
            "Satış": st.column_config.NumberColumn(format="%.2f TL"),
            "Makas (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "IV (%)": st.column_config.NumberColumn(format="%.1f%%"),
            "Delta": st.column_config.NumberColumn(format="%.3f"),
            "Etkin Kaldıraç": st.column_config.NumberColumn(format="%.1fx"),
            "Başabaş": st.column_config.NumberColumn(format="%.2f TL"),
            "Alınacak Adet": st.column_config.NumberColumn(format="%d"),
            "Net Kâr (TL)": st.column_config.NumberColumn(format="%+,.0f TL"),
            "Günlük Theta (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Toplam Theta Erimesi (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Tahmini Çıkış": st.column_config.NumberColumn(format="%.3f TL"),
            "Net Getiri (%)": st.column_config.NumberColumn(format="%+.2f%%"),
            "Danışman Skoru": st.column_config.NumberColumn(format="%.2f"),
        },
    )


def main() -> None:
    st.set_page_config(
        page_title="BIST Dinamik Varant Tarayıcı",
        page_icon="📈",
        layout="wide",
    )
    _inject_dark_theme_css()

    st.title("BIST Dinamik Varant Tarayıcı ve Seçim Motoru")

    warrants_df, data_meta = _load_warrant_universe()
    underlyings = sorted(warrants_df["underlying"].astype(str).unique().tolist())

    with st.sidebar:
        st.header("Senaryo & Filtreler")
        if st.button("Verileri Yenile", width="stretch"):
            _load_warrant_universe.clear()
            warrants_df, data_meta = _load_warrant_universe()
            underlyings = sorted(warrants_df["underlying"].astype(str).unique().tolist())

        selected_underlying = st.selectbox(
            "Dayanak Varlık",
            options=underlyings + ["TÜMÜ"],
            index=underlyings.index("YKBNK") if "YKBNK" in underlyings else 0,
        )
        investment_amount = st.number_input(
            "Yatırım Tutarı (TL)",
            min_value=100.0,
            max_value=10_000_000.0,
            value=10_000.0,
            step=500.0,
        )
        holding_days = st.slider(
            "Hedef Süre (Gün)",
            min_value=1,
            max_value=30,
            value=3,
            step=1,
        )
        expected_change_pct = st.slider(
            "Beklenen Fiyat Değişimi (%)",
            min_value=-20.0,
            max_value=20.0,
            value=-4.0,
            step=0.5,
        )
        max_spread_pct = st.slider(
            "Maksimum Makas (%)",
            min_value=1.0,
            max_value=15.0,
            value=5.0,
            step=0.5,
        )
        with st.expander("Gelişmiş Parametreler"):
            min_expiry_days = st.slider(
                "Minimum Vade (Gün)",
                min_value=1,
                max_value=30,
                value=5,
                step=1,
            )
            iv_shock_pct = st.slider(
                "IV Şoku (% Puan)",
                min_value=-15.0,
                max_value=15.0,
                value=0.0,
                step=0.5,
            )
            risk_free_pct = st.number_input(
                "Risksiz Faiz Oranı (%)",
                min_value=0.0,
                max_value=100.0,
                value=DEFAULT_RISK_FREE_RATE * 100.0,
                step=1.0,
            )

        st.divider()
        gemini_api_key = st.text_input(
            "Gemini API Key (Opsiyonel - .env varsa otomatik okur)",
            type="password",
            placeholder="AIza...",
        )

    _render_data_source_banner(data_meta, len(warrants_df))

    ranked_df = rank_warrants(
        warrants_df=warrants_df,
        underlying=selected_underlying,
        holding_days=float(holding_days),
        underlying_change_pct=expected_change_pct / 100.0,
        iv_shock=iv_shock_pct / 100.0,
        max_spread_pct=max_spread_pct / 100.0,
        min_expiry_days=float(min_expiry_days),
        r=risk_free_pct / 100.0,
    )

    stats = ranked_df.attrs.get("filter_stats", {})
    col_s1, col_s2, col_s3, col_s4, col_s5 = st.columns(5)
    col_s1.metric("Toplam Aday", stats.get("total_candidates", 0))
    col_s2.metric("Yön Elemesi", stats.get("filtered_direction", 0))
    col_s3.metric("Makas Elemesi", stats.get("filtered_spread", 0))
    col_s4.metric("Kısa Vade Elemesi", stats.get("filtered_expiry", 0))
    col_s5.metric("Uygun Varant", stats.get("eligible_count", 0))

    if ranked_df.empty:
        st.warning(
            "Seçili filtre kriterlerine uygun varant bulunamadı. "
            "Maksimum makas veya minimum vade filtrelerini esnetmeyi deneyebilirsiniz."
        )
        return

    st.subheader(f"En İyi 3 Varant Önerisi ({investment_amount:,.0f} TL Bütçe)")
    top3_df = _render_top_cards(ranked_df, float(investment_amount))

    if not top3_df.empty:
        scenario_key = (
            selected_underlying,
            float(investment_amount),
            int(holding_days),
            float(expected_change_pct),
            float(max_spread_pct),
            int(min_expiry_days),
            float(iv_shock_pct),
            float(risk_free_pct),
        )
        if st.button("AI Kantitatif Strateji Yorumu Oluştur", type="primary"):
            top3_for_ai = top3_df.copy()
            top3_for_ai["quantity"] = (float(investment_amount) // top3_for_ai["ask"]).astype(int)
            top3_for_ai["net_profit_tl"] = (
                top3_for_ai["quantity"] * top3_for_ai["net_pnl_per_warrant"]
            )
            scenario_summary = {
                "underlying": selected_underlying,
                "spot_price": float(top3_for_ai.iloc[0]["spot_price"]),
                "holding_days": float(holding_days),
                "expected_change_pct": float(expected_change_pct),
                "budget_tl": float(investment_amount),
                "max_spread_pct": float(max_spread_pct),
                "iv_shock_pct": float(iv_shock_pct),
            }
            with st.spinner("Gemini Flash kantitatif strateji yorumu üretiliyor..."):
                ai_text = analyze_top_warrants(
                    scenario_summary=scenario_summary,
                    top3_df=top3_for_ai,
                    api_key=gemini_api_key or None,
                )
            st.session_state["ai_analysis_result"] = (scenario_key, ai_text)

        cached_ai = st.session_state.get("ai_analysis_result")
        if cached_ai and cached_ai[0] == scenario_key:
            ai_output = cached_ai[1]
            if ai_output.startswith("⚠️"):
                st.warning(ai_output)
            else:
                with st.container(border=True):
                    st.markdown(
                        '<div class="ai-insight-title">Gemini Flash — Kantitatif Strateji Yorumu</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(ai_output)

    st.subheader("Risk / Getiri Analizi")
    _render_scatter_chart(ranked_df)

    st.subheader("Tüm Uygun Varantların Karşılaştırmalı Tablosu")
    _render_comparison_table(ranked_df, float(investment_amount))


if __name__ == "__main__":
    main()
