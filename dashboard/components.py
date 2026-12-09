import html
import streamlit as st
from pathlib import Path
import base64
import plotly.express as px

def get_base64_image(image_path):
    """Converts a local image to a clean Base64 string (no line breaks)"""
    if Path(image_path).exists():
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode().replace("\n", "").strip()
    return ""

def sidebar_content():
    logo_path = Path(__file__).resolve().parent / "logos" / "keyrus_ai.png"
    st.image(str(logo_path), width="stretch")
    st.markdown('<div class="nav-item-active">Overview</div>', unsafe_allow_html=True)

def companies_carousel():
    """Builds the scrolling logo strip using the native st.html function"""
    logos_dir = Path(__file__).resolve().parent / "logos"
    
    nv = get_base64_image(logos_dir / "nvidia.png")
    ts = get_base64_image(logos_dir / "tesla.png")
    ap = get_base64_image(logos_dir / "apple.png")
    ms = get_base64_image(logos_dir / "microsoft.png")
    tte = get_base64_image(logos_dir / "TTE.png")
    jpm = get_base64_image(logos_dir / "JPM.png")
    jj = get_base64_image(logos_dir / "jj.png")
    meta = get_base64_image(logos_dir / "meta.png")
    goo = get_base64_image(logos_dir / "google.png")
    wlt = get_base64_image(logos_dir / "wl.png")
    ntflx = get_base64_image(logos_dir / "netflix.png")
    ds = get_base64_image(logos_dir / "disney.png")
    bnp = get_base64_image(logos_dir / "bnp.png")

    html_content = (
        '<div class="carousel-container">'
        '<p class="carousel-title">Companies Tracked</p>'
        '<div class="slider">'
        '<div class="slide-track">'
        f'<div class="slide"><img src="data:image/png;base64,{nv}" alt="Nvidia"></div>'
        f'<div class="slide"><img src="data:image/png;base64,{ts}" alt="Tesla"></div>'
        f'<div class="slide"><img src="data:image/png;base64,{ap}" alt="Apple"></div>'
        f'<div class="slide"><img src="data:image/png;base64,{ms}" alt="Microsoft"></div>'
        f'<div class="slide"><img src="data:image/png;base64,{tte}" alt="TTE"></div>'
        f'<div class="slide"><img src="data:image/png;base64,{jpm}" alt="JPM"></div>'
        f'<div class="slide"><img src="data:image/png;base64,{jj}" alt="JJ"></div>'
        f'<div class="slide"><img src="data:image/png;base64,{meta}" alt="Meta"></div>'
        f'<div class="slide"><img src="data:image/png;base64,{goo}" alt="Google"></div>'
        f'<div class="slide"><img src="data:image/png;base64,{wlt}" alt="Walmart"></div>'
        f'<div class="slide"><img src="data:image/png;base64,{ntflx}" alt="Netflix"></div>'
        f'<div class="slide"><img src="data:image/png;base64,{ds}" alt="Disney"></div>'
        f'<div class="slide"><img src="data:image/png;base64,{bnp}" alt="BNP"></div>'
        f'<div class="slide"><img src="data:image/png;base64,{nv}" alt="Nvidia"></div>'
        f'<div class="slide"><img src="data:image/png;base64,{ts}" alt="Tesla"></div>'
        f'<div class="slide"><img src="data:image/png;base64,{ap}" alt="Apple"></div>'
        f'<div class="slide"><img src="data:image/png;base64,{ms}" alt="Microsoft"></div>'
        f'<div class="slide"><img src="data:image/png;base64,{tte}" alt="TTE"></div>'
        f'<div class="slide"><img src="data:image/png;base64,{jpm}" alt="JPM"></div>'
        f'<div class="slide"><img src="data:image/png;base64,{jj}" alt="JJ"></div>'
        f'<div class="slide"><img src="data:image/png;base64,{meta}" alt="Meta"></div>'
        f'<div class="slide"><img src="data:image/png;base64,{goo}" alt="Google"></div>'
        f'<div class="slide"><img src="data:image/png;base64,{wlt}" alt="Walmart"></div>'
        f'<div class="slide"><img src="data:image/png;base64,{ntflx}" alt="Netflix"></div>'
        f'<div class="slide"><img src="data:image/png;base64,{ds}" alt="Disney"></div>'
        f'<div class="slide"><img src="data:image/png;base64,{bnp}" alt="BNP"></div>'
        '</div>'
        '</div>'
        '</div>'
    )
    st.html(html_content)

def kpi_cards(count, best_model, accuracy_val, rag_name, rag_score):
    """Displays the dynamically loaded KPI cards, with the sources block on the same row"""
    
    # Format the percentage cleanly (e.g. 0.618 -> 61.8%)
    acc_formatted = f"{accuracy_val * 100:.1f}%" if accuracy_val <= 1.0 else f"{accuracy_val:.1f}%"
        
    html_kpis = (
        '<div class="kpi-row">'
            '<!-- Card 1: Total Articles -->'
            '<div class="kpi-card">'
                '<div class="kpi-content">'
                    '<p class="kpi-title">Total Articles</p>'
                    f'<h3 class="kpi-value">{count}</h3>'
                    '<p class="kpi-subtitle">With native sentiment</p>'
                '</div>'
            '</div>'

            '<!-- Card 2: Best Model (Sentiment) -->'
            '<div class="kpi-card">'
                '<div class="kpi-content">'
                    '<p class="kpi-title">Best Model (Sentiment)</p>'
                    f'<h3 class="kpi-value model-name">{best_model}</h3>'
                    f'<p class="kpi-subtitle">Accuracy: <span class="bold-sub">{acc_formatted}</span></p>'
                '</div>'
            '</div>'

            '<!-- Card 3: Best Global Score (RAG) -->'
            '<div class="kpi-card">'
                '<div class="kpi-content">'
                    '<p class="kpi-title">Best Global Score (RAG)</p>'
                    f'<h3 class="kpi-value">{rag_score:.2f} <span class="value-max">/ 5</span></h3>'
                    f'<p class="kpi-subtitle">{rag_name}</p>'
                '</div>'
            '</div>'
            '<!-- Card 4: Data Sources (single horizontal row, larger) -->'
            '<div class="kpi-card" style="min-width: 320px !important;">'
                '<div class="kpi-content" style="width: 100%;"> '
                    '<p class="kpi-title" style="margin-bottom: 8px !important;">Data Sources</p>'
                    '<div class="sources-premium-flex">'
                        '<span class="src-pill pill-av">AlphaVantage</span>'
                        '<span class="src-pill pill-ma">MarketAux</span>'
                        '<span class="src-pill pill-yf">Yahoo Finance</span>'
                    '</div>'
                '</div>'
            '</div>'

            '</div>'
        '</div>'
    )
    st.html(html_kpis)


def sentiment_benchmark_table(df):
    """Builds the classification table as static HTML, styled like the RAG table"""
    st.markdown("<h6 style='margin:0 0 4px 0; font-size:13px; font-weight:600;'>Sentiment Model Comparison</h6>", unsafe_allow_html=True)
    
    if df.empty:
        st.info("No data available for the benchmark table.")
        return

    # Force lowercase column names so calculations stay consistent
    df.columns = df.columns.str.lower()
    
    # Automatically fix the scale if values are decimals
    if "accuracy" in df.columns and df["accuracy"].max() <= 1.0:
        df["accuracy"] = df["accuracy"] * 100
    if "macro_f1" in df.columns and df["macro_f1"].max() <= 1.0:
        df["macro_f1"] = df["macro_f1"] * 100

    # Select the columns in the right order and rename the headers
    df_display = df[["methode", "accuracy", "macro_f1", "cohen_kappa", "mcc"]].copy()
    df_display.columns = ["Model", "Accuracy", "Macro-F1", "Cohen-Kappa", "MCC"]

    # Format values as text for clean display
    df_display["Accuracy"] = df_display["Accuracy"].apply(lambda x: f"{x:.1f}%")
    df_display["Macro-F1"] = df_display["Macro-F1"].apply(lambda x: f"{x:.1f}%")
    df_display["Cohen-Kappa"] = df_display["Cohen-Kappa"].apply(lambda x: f"{x:.3f}")
    df_display["MCC"] = df_display["MCC"].apply(lambda x: f"{x:.3f}")
    # Use the "Model" column as the index to hide row numbers
    df_display = df_display.set_index("Model")
    # Use st.table to get the same style without scrollbars
    st.table(df_display)


def rag_benchmark_table(df):
    """Displays the full RAG table, fully visible without scrolling and with the real model names"""
    st.markdown("<h6 style='margin:0 0 4px 0; font-size:13px; font-weight:600;'>🔮 Justification Quality Benchmark (RAG vs No-RAG)</h6>", unsafe_allow_html=True)
    
    if df.empty:
        st.info("No data available.")
        return
        
    # Exact column order, using the full real names
    cols = ["Metric", "Llama3.1", "Mistral", "Finance-Llama", "Llama3.1-RAG", "Mistral-RAG", "Finance-Llama-RAG"]
    
    # Keep only the wanted columns, in the right order
    df_display = df[cols].copy()
    
    # Format numbers to 2 decimals in every model column
    for col in cols[1:]:
        df_display[col] = df_display[col].apply(lambda x: f"{x:.2f}")
        
    # st.table ensures no row or column is hidden or truncated
    st.table(df_display)


def sentiment_distribution_chart(df):
    """Builds a compact Plotly donut chart in the official Keyrus logo colors"""
    st.markdown("##### Native Sentiment Distribution")
    
    if df.empty:
        st.info("No sentiment data available.")
        return

    # KEYRUS LOGO COLORS: navy blue, bright blue, orange
    # Mapped to the 3 sentiment classes
    color_map = {
        "Positive": "#53D4FF",  # Navy blue (main Keyrus color)
        "Neutral": "#e78300",   # Bright blue (secondary Keyrus color)
        "Negative": "#c34517"   # Orange (Keyrus accent color)
    }

    fig = px.pie(
        df, 
        values="Count", 
        names="Sentiment", 
        hole=0.65,  # Slightly thinner ring for a modern look
        color="Sentiment",
        color_discrete_map=color_map
    )

    fig.update_traces(
        textinfo="percent+label", 
        textposition="outside",
        hovertemplate="<b>%{label}</b><br>Articles: %{value}<br>Proportion: %{percent}<extra></extra>"
    )
    
    fig.update_layout(
        showlegend=False,
        # Minimal margins to fit the narrow column
        margin=dict(t=0, b=0, l=0, r=0), 
        height=160, # Compact height
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})



def latest_financial_news_carousel(articles_list):
    st.markdown("<h6 style='margin:0 0 6px 0; font-size:15px; font-weight:700;'>📰 Latest Financial News</h6>", unsafe_allow_html=True)

    search_query = st.text_input(
        "Search for a company",
        placeholder="e.g. TotalEnergies, Apple, Sanofi...",
        key="company_search",
        label_visibility="collapsed"
    )

    if search_query.strip():
        filtered_list = [
            a for a in articles_list
            if search_query.strip().lower() in a.get("company", "").lower()
        ]
    else:
        filtered_list = articles_list

    if "last_search" not in st.session_state or st.session_state.last_search != search_query:
        st.session_state.news_index = 0
        st.session_state.last_search = search_query

    if not filtered_list:
        st.info(f'No article found for "{search_query}".')
        return

    if "news_index" not in st.session_state:
        st.session_state.news_index = 0

    total_art = len(filtered_list)
    if st.session_state.news_index >= total_art:
        st.session_state.news_index = 0

    current_art = filtered_list[st.session_state.news_index]
    sent = str(current_art.get("sentiment", "Neutral"))

    badge_color = "#10b981" if sent.upper() == "POSITIVE" else "#ef4444" if sent.upper() == "NEGATIVE" else "#64748b"
    bg_badge = "#f0fdf4" if sent.upper() == "POSITIVE" else "#fef2f2" if sent.upper() == "NEGATIVE" else "#f8fafc"

    # Escaped: these strings come from model outputs and are inserted into HTML
    sector_text = html.escape(str(current_art.get('sector') or 'N/A'))
    companies_text = html.escape(str(current_art.get('companies') or 'N/A'))
    event_text = html.escape(str(current_art.get('event') or 'N/A'))
    risks_text = html.escape(str(current_art.get('risks') or 'None stated'))
    text_content = str(current_art.get('text', ''))

    html_card = f"""
    <div class="news-premium-box-full">
        <div class="news-meta-row">
            <span class="news-source-tag">{current_art['source']}</span>
            <span class="news-sentiment-badge" style="color: {badge_color}; background-color: {bg_badge}; border: 1px solid {badge_color}40;">{sent.upper()}</span>
        </div>
        <h2 class="news-premium-title-full">{current_art['title']}</h2>
        <p class="news-body-text-full">{text_content}</p>
        <div class="entities-container-row">
            <span class="entity-mini-tag"><b>Sector:</b> {sector_text}</span>
            <span class="entity-mini-tag"><b>Companies:</b> {companies_text}</span>
            <span class="entity-mini-tag"><b>Event:</b> {event_text}</span>
            <span class="entity-mini-tag risks-tag"><b>Risks:</b> {risks_text}</span>
        </div>
        <div class="news-divider"></div>
        <div class="news-justification-section-full">
            <span class="justification-tag">SENTIMENT JUSTIFICATION</span>
            <p class="justification-text-full">{current_art['justification']}</p>
        </div>
    </div>
    """

    col_nl, col_card, col_nr = st.columns([0.12, 3, 0.12])

    with col_nl:
        if st.button("←", key="prev_news_btn"):
            st.session_state.news_index = (st.session_state.news_index - 1) % total_art
            st.rerun()

    with col_card:
        st.html(html_card)
        st.markdown(f"<p style='text-align:center; font-size:11px; color:#94a3b8; margin-top:6px;'>Article {st.session_state.news_index + 1} of {total_art}</p>", unsafe_allow_html=True)

    with col_nr:
        if st.button("→", key="next_news_btn"):
            st.session_state.news_index = (st.session_state.news_index + 1) % total_art
            st.rerun()
