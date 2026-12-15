"""Light-theme styling and small HTML components for the Streamlit app (design in ../ui-ux)."""
from html import escape

import streamlit as st

# Character colors are text-safe on white (WCAG AA for the label text); bars use the same hue.
CHARACTER_STYLE = {
    "classical": {"name": "Tenang", "sub": "Akustik", "desc": "Akustik dan lembut",
                  "color": "#0369A1", "bar": "#0EA5E9", "icon": "wave"},
    "grindcore": {"name": "Keras", "sub": "Agresif", "desc": "Agresif dan intens",
                  "color": "#BE123C", "bar": "#F43F5E", "icon": "bolt"},
    "salsa": {"name": "Ceria", "sub": "Dansa", "desc": "Dansa dan energik",
              "color": "#A16207", "bar": "#EAB308", "icon": "sun"},
}
MOOD_COLOR = {
    "Senang / bersemangat": "#F97316",
    "Santai / damai": "#0EA5E9",
    "Sedih / melankolis": "#8B5CF6",
    "Tegang / marah": "#F43F5E",
}

ICONS = {
    "wave": '<path d="M2 10v4M6 6v12M10 3v18M14 8v8M18 5v14M22 10v4"/>',
    "bolt": '<path d="M13 2 3 14h9l-1 8 10-12h-9l1-8z"/>',
    "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 '
           '1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "alert": '<path d="M12 9v4M12 17h.01"/><path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 '
             '1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
}


def icon(name, color="currentColor", size=20):
    return (f'<svg aria-hidden="true" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
            f'{ICONS[name]}</svg>')


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&family=Righteous&display=swap');
:root {
  --bg: #F7F7FB; --card: #FFFFFF; --muted-surface: #F1F1F7; --border: #E3E3EE;
  --text: #14142B; --muted: #5B6178; --accent: #F97316; --accent-text: #C2410C;
}
html, body, p, li, label, input, textarea, td, th, .stMarkdown, .stButton button, .stDownloadButton button,
[data-baseweb="tab"] p { font-family: 'Poppins', sans-serif; }
.block-container { max-width: 1120px; padding-top: 2.5rem; padding-bottom: 3rem; }
h1, h2, h3, .km-title, .km-section h2, .km-dist h3, .km-side-brand {
  font-family: 'Righteous', 'Poppins', sans-serif !important; color: var(--text); font-weight: 400 !important; }
[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid var(--border); }
[data-testid="stSidebar"] .block-container, [data-testid="stSidebarContent"] { padding-top: 1.5rem; }

.km-eyebrow { color: var(--accent-text); font-size: 0.75rem !important; font-weight: 600; letter-spacing: .06em;
  text-transform: uppercase; margin: 0 0 .5rem; }
.km-title { font-family: 'Righteous', sans-serif; font-size: 2.6rem; line-height: 1.15; margin: 0 0 .75rem;
  color: var(--text); max-width: 16ch; }
.km-lead { color: var(--muted); font-size: 1.05rem !important; margin: 0 0 1.5rem; max-width: 65ch; }
.km-section { margin: 2.25rem 0 .25rem; }
.km-section h2 { font-size: 1.45rem; margin: 0; }
.km-section p { color: var(--muted); margin: .2rem 0 0; font-size: .92rem !important; }

.km-card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 20px;
  height: 100%; }
.km-char-card .km-badge { width: 44px; height: 44px; border-radius: 10px; display: flex;
  align-items: center; justify-content: center; margin-bottom: 14px; }
.km-char-card h3 { font-family: 'Poppins', sans-serif !important; font-size: 1.05rem; font-weight: 600;
  margin: 0 0 .2rem; }
.km-char-card p { color: var(--muted); margin: 0; font-size: .9rem !important; }

.km-banner { display: flex; gap: 12px; border-radius: 12px; padding: 18px 20px; border: 1px solid;
  margin: .5rem 0; }
.km-banner strong { display: block; font-size: 1rem; margin-bottom: 4px; }
.km-banner span { font-size: .9rem; }
.km-success { background: #ECFDF3; border-color: #86EFAC; color: #14532D; }
.km-warning { background: #FFFBEB; border-color: #FCD34D; color: #713F12; }
.km-error { background: #FEF2F2; border-color: #FCA5A5; color: #7F1D1D; }
.km-info { background: #EFF6FF; border-color: #93C5FD; color: #1E3A8A; }
.km-banner svg { flex: none; margin-top: 2px; }

.km-dist h3 { font-size: 1.15rem; margin: 0; }
.km-dist .km-sub { color: var(--muted); font-size: .82rem !important; margin: 2px 0 14px; }
.km-row { margin-bottom: 14px; }
.km-row-head { display: flex; justify-content: space-between; font-size: .9rem; margin-bottom: 6px; }
.km-row-head b { font-weight: 600; }
.km-track { background: var(--muted-surface); border-radius: 99px; height: 6px; overflow: hidden; }
.km-fill { height: 100%; border-radius: 99px; }

.km-metric span { color: var(--muted); font-size: .82rem; }
.km-metric b { display: block; font-family: 'Poppins', sans-serif; font-weight: 600; font-size: 1.45rem;
  margin-top: 4px; color: var(--text); }

.km-progress h3 { font-family: 'Poppins', sans-serif !important; font-size: 1.05rem; font-weight: 600;
  margin: 0 0 .6rem; display: flex; gap: 10px; align-items: center; }
.km-skeleton { display: flex; gap: 14px; align-items: center; background: var(--card);
  border: 1px solid var(--border); border-radius: 12px; padding: 18px; margin-bottom: 12px; }
.km-skel { background: linear-gradient(90deg, #EEEEF5 25%, #F6F6FA 50%, #EEEEF5 75%);
  background-size: 200% 100%; border-radius: 6px; animation: km-shimmer 1.4s infinite; }
@keyframes km-shimmer { from { background-position: 200% 0; } to { background-position: -200% 0; } }
@media (prefers-reduced-motion: reduce) { .km-skel { animation: none; } }

.km-side-brand { display: flex; align-items: center; gap: 10px; font-family: 'Righteous', sans-serif;
  font-size: 1.3rem; color: var(--text); }
.km-side-tag { color: var(--muted); font-size: .7rem !important; font-weight: 600; letter-spacing: .06em;
  margin: 6px 0 0; }
.km-side-label { color: var(--muted); font-size: .72rem !important; font-weight: 600; letter-spacing: .06em;
  text-transform: uppercase; margin: 6px 0 10px; }
.km-mini { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
.km-mini div { background: var(--muted-surface); border-radius: 10px; padding: 10px 12px; }
.km-mini span { color: var(--muted); font-size: .75rem; }
.km-mini b { display: block; font-size: 1.15rem; font-weight: 600; color: var(--text); }
.km-note { color: var(--muted); font-size: .72rem !important; margin-top: 6px; }
.km-legend { display: flex; gap: 12px; align-items: center; margin-bottom: 12px; }
.km-legend b { display: block; font-size: .92rem; font-weight: 600; }
.km-legend span { color: var(--muted); font-size: .78rem; }
.km-footer { border-top: 1px solid var(--border); margin-top: 3rem; padding-top: 1rem; color: var(--muted);
  font-size: .8rem !important; }

/* Tabs as segmented buttons (Streamlit renders tabs with react-aria: role="tablist" / role="tab") */
.stTabs [role="tablist"] { gap: 10px; border-bottom: none; }
.stTabs [role="tab"] { flex: 1; display: flex; justify-content: center; align-items: center;
  background: var(--card); border: 1px solid var(--border); border-radius: 10px; min-height: 46px;
  font-weight: 600; cursor: pointer; transition: background .15s, border-color .15s; }
.stTabs [role="tab"]:hover { border-color: #FDBA74; }
.stTabs [role="tab"][aria-selected="true"] { background: #FFF7ED; border-color: var(--accent);
  color: var(--accent-text); }
.stTabs [role="tab"] p { font-weight: 600; }
.stTabs [role="tab"]:focus-visible { outline: 2px solid var(--accent-text); outline-offset: 2px; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"],
.stTabs [role="tablist"] + div[aria-hidden="true"] { display: none; }
[data-testid="stHeaderActionElements"] { display: none !important; }

/* Buttons and inputs */
.stButton > button, .stDownloadButton > button { border-radius: 10px; min-height: 48px; font-weight: 600; }
.stButton > button[kind="primary"], .stDownloadButton > button {
  background: var(--accent); border-color: var(--accent); color: #1C1917; }
.stButton > button[kind="primary"]:hover, .stDownloadButton > button:hover {
  background: #EA580C; border-color: #EA580C; color: #1C1917; }
.stTextInput input { min-height: 48px; border-radius: 10px; }
[data-testid="stExpander"] details { border-radius: 12px; background: var(--card); }
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def html(markup):
    st.markdown(markup, unsafe_allow_html=True)


def hero():
    html('<p class="km-eyebrow">Analisis playlist YouTube</p>'
         '<h1 class="km-title">Pengelompok Karakter Musik dari Playlist YouTube</h1>'
         '<p class="km-lead">Kenali karakter dan mood setiap lagu dalam playlist YouTube Anda.</p>')


def section(title, subtitle=""):
    sub = f"<p>{escape(subtitle)}</p>" if subtitle else ""
    html(f'<div class="km-section"><h2>{escape(title)}</h2>{sub}</div>')


def banner(kind, title, text=""):
    icon_name = {"success": "check", "warning": "alert", "error": "alert", "info": "info"}[kind]
    body = f"<span>{escape(text)}</span>" if text else ""
    html(f'<div class="km-banner km-{kind}" role="status">{icon(icon_name)}'
         f'<div><strong>{escape(title)}</strong>{body}</div></div>')


def character_cards(genres):
    cols = st.columns(len(genres))
    for col, genre in zip(cols, genres):
        s = CHARACTER_STYLE.get(genre)
        if not s:
            continue
        col.markdown(
            f'<div class="km-card km-char-card"><div class="km-badge" style="background:{s["bar"]}1F">'
            f'{icon(s["icon"], s["color"], 22)}</div><h3>{s["name"]}</h3><p>{s["desc"]}</p></div>',
            unsafe_allow_html=True)


def distribution_card(title, counts, colors):
    """counts: list of (label, value). Bars are scaled to the largest value."""
    top = max((v for _, v in counts), default=0) or 1
    rows = "".join(
        f'<div class="km-row"><div class="km-row-head"><span>{escape(label)}</span><b>{value}</b></div>'
        f'<div class="km-track"><div class="km-fill" style="width:{value / top * 100:.0f}%;'
        f'background:{colors.get(label, "#94A3B8")}"></div></div></div>'
        for label, value in counts)
    return (f'<div class="km-card km-dist"><h3>{escape(title)}</h3>'
            f'<p class="km-sub">Jumlah lagu</p>{rows}</div>')


def metric_card(label, value):
    return f'<div class="km-card km-metric"><span>{escape(label)}</span><b>{escape(value)}</b></div>'


def progress_card(text):
    return (f'<div class="km-card km-progress"><h3>{icon("clock", "#C2410C")}Sedang memproses playlist</h3>'
            f'<p style="margin:0">{escape(text)}</p></div>')


def skeletons(n=2):
    block = ('<div class="km-skeleton"><div class="km-skel" style="width:40px;height:40px"></div>'
             '<div style="flex:1"><div class="km-skel" style="width:40%;height:12px;margin-bottom:10px">'
             '</div><div class="km-skel" style="width:65%;height:10px"></div></div>'
             '<div class="km-skel" style="width:100px;height:18px"></div></div>')
    return block * n


def decimal(value, digits):
    """Indonesian decimal comma: 0.964 -> '0,96'."""
    return f"{value:.{digits}f}".replace(".", ",")


def sidebar(bundle, genres):
    accuracy = decimal(bundle["test_accuracy"] * 100, 1)
    macro_f1 = decimal(bundle["test_macro_f1"], 2)
    html(f'<div class="km-side-brand">{icon("wave", "#F97316", 24)}Karakter Musik</div>'
         '<p class="km-side-tag">ANALISIS PLAYLIST</p><hr style="margin:16px 0">')
    html('<p class="km-side-label">Performa model</p>'
         f'<div class="km-mini"><div><span>Akurasi</span><b>{accuracy}%</b></div>'
         f'<div><span>Macro-F1</span><b>{macro_f1}</b></div></div>'
         '<p class="km-note">Model utama (10 fitur) pada data uji.</p><hr style="margin:16px 0">')
    legend = "".join(
        f'<div class="km-legend">{icon(s["icon"], s["color"], 22)}<div><b>{s["name"]}</b>'
        f'<span>{s["sub"]} · mirip {g}</span></div></div>'
        for g in genres if (s := CHARACTER_STYLE.get(g)))
    html(f'<p class="km-side-label">Legenda karakter</p>{legend}<hr style="margin:16px 0">'
         '<p class="km-side-label">Pengaturan</p>')


def footer():
    html('<div class="km-footer">Karakter Musik • Analisis playlist YouTube • Hanya untuk keperluan '
         'akademik</div>')


def playlist_map(result, genres):
    """Interactive 2D map: x = energy (calm -> hard), y = valence (sad -> cheerful).

    The axes are the same two Spotify features behind the mood label, so the four quadrants are the
    four moods. Colour and shape show the character predicted by the model. Returns (chart, number of
    songs left out because they have no energy/valence)."""
    import altair as alt
    import pandas as pd

    data = result.dropna(subset=["energy", "valence"]).copy()
    hidden = len(result) - len(data)
    if data.empty:
        return None, hidden
    data["karakter_nama"] = data["genre_prediksi"].map(lambda g: CHARACTER_STYLE.get(g, {}).get("name", g))
    data["lagu"] = data["lagu_dikenali"].fillna("-")
    # vega-tooltip renders a field named "image" as a picture above the other tooltip rows.
    video_id = data["url"].str.extract(r"[?&]v=([\w-]{11})", expand=False)
    data["image"] = "https://i.ytimg.com/vi/" + video_id + "/mqdefault.jpg"
    for column, source in [("kemiripan", "peluang"), ("energy_r", "energy"), ("valence_r", "valence")]:
        data[column] = data[source].map(lambda v: decimal(v, 2))

    names = [CHARACTER_STYLE[g]["name"] for g in genres if g in CHARACTER_STYLE]
    colors = [CHARACTER_STYLE[g]["bar"] for g in genres if g in CHARACTER_STYLE]
    axis = dict(grid=False, labelColor="#5B6178", titleColor="#14142B", titleFontWeight=600,
                titleFont="Poppins", labelFont="Poppins", tickCount=5)

    quadrants = pd.DataFrame([
        {"x": 0.97, "y": 0.97, "label": "Senang / bersemangat", "align": "right", "baseline": "top"},
        {"x": 0.03, "y": 0.97, "label": "Santai / damai", "align": "left", "baseline": "top"},
        {"x": 0.03, "y": 0.03, "label": "Sedih / melankolis", "align": "left", "baseline": "bottom"},
        {"x": 0.97, "y": 0.03, "label": "Tegang / marah", "align": "right", "baseline": "bottom"},
    ])
    labels = alt.layer(*[
        alt.Chart(quadrants.iloc[[i]]).mark_text(
            align=row["align"], baseline=row["baseline"], fontSize=12, font="Poppins",
            color="#9AA0B4", fontWeight=600).encode(x="x:Q", y="y:Q", text="label:N")
        for i, row in quadrants.iterrows()
    ])
    midlines = alt.Chart(pd.DataFrame({"v": [0.5]})).mark_rule(color="#D5D5E3", strokeDash=[4, 4])
    rules = midlines.encode(x="v:Q") + midlines.encode(y="v:Q")

    points = alt.Chart(data).mark_point(filled=True, size=280, opacity=0.9, stroke="#FFFFFF",
                                        strokeWidth=1.2).encode(
        x=alt.X("energy:Q", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(title="Tenang  ←  energy  →  Keras", **axis)),
        y=alt.Y("valence:Q", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(title="Sedih  ←  valence  →  Ceria", **axis)),
        color=alt.Color("karakter_nama:N", scale=alt.Scale(domain=names, range=colors),
                        legend=alt.Legend(title="Karakter", orient="top", labelFont="Poppins",
                                          titleFont="Poppins", symbolSize=160, labelFontSize=13)),
        shape=alt.Shape("karakter_nama:N", scale=alt.Scale(domain=names,
                                                           range=["circle", "triangle-up", "diamond"]),
                        legend=None),
        href="url:N",
        tooltip=[
            alt.Tooltip("image:N", title="image"),
            alt.Tooltip("judul_video:N", title="Judul video"),
            alt.Tooltip("lagu:N", title="Lagu dikenali"),
            alt.Tooltip("artis:N", title="Artis"),
            alt.Tooltip("karakter_nama:N", title="Karakter"),
            alt.Tooltip("mood:N", title="Mood"),
            alt.Tooltip("kemiripan:N", title="Kemiripan"),
            alt.Tooltip("energy_r:N", title="Energy"),
            alt.Tooltip("valence_r:N", title="Valence"),
            alt.Tooltip("sumber_fitur:N", title="Sumber fitur"),
        ],
    )
    chart = (rules + labels + points).properties(height=520).configure_view(
        stroke="#E3E3EE", fill="#FFFFFF").configure(background="transparent")
    return chart, hidden
