"""
LeadRank — Clasificador inteligente de leads con IA
Groq (Llama 3.3-70b) + Google Sheets + Streamlit
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LeadRank · IA",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
LEVEL_COLORS = {
    "A": {"bg": "#d1fae5", "text": "#065f46", "border": "#10b981"},
    "B": {"bg": "#dbeafe", "text": "#1e40af", "border": "#3b82f6"},
    "C": {"bg": "#fef3c7", "text": "#92400e", "border": "#f59e0b"},
    "D": {"bg": "#fee2e2", "text": "#991b1b", "border": "#ef4444"},
}

LEVEL_CHART_COLORS = ["#10b981", "#3b82f6", "#f59e0b", "#ef4444"]

SOURCE_COLORS = {
    "LinkedIn":  "#0077b5",
    "Instagram": "#e1306c",
    "Referido":  "#8b5cf6",
    "Web":       "#06b6d4",
}

REQUIRED_COLS = [
    "Nombre",
    "Fuente",
    "Interés expresado",
    "Última interacción (días)",
    "Presupuesto estimado",
]

# ─────────────────────────────────────────────────────────────────────────────
# Sample data (demo mode)
# ─────────────────────────────────────────────────────────────────────────────
SAMPLE_LEADS = pd.DataFrame([
    {"Nombre": "Carlos Mendoza",  "Fuente": "LinkedIn",  "Interés expresado": "Quiere automatizar proceso de ventas para empresa de tecnología (50 empleados)",             "Última interacción (días)": 1,  "Presupuesto estimado": "$8,000"},
    {"Nombre": "María Rodríguez", "Fuente": "Instagram", "Interés expresado": "Preguntó por precios de consultoría de marketing digital para su marca personal",            "Última interacción (días)": 2,  "Presupuesto estimado": "$2,500"},
    {"Nombre": "Juan Pérez",      "Fuente": "Referido",  "Interés expresado": "Referido por cliente satisfecho, necesita implementar CRM antes de fin de mes",              "Última interacción (días)": 0,  "Presupuesto estimado": "$15,000"},
    {"Nombre": "Ana García",      "Fuente": "Web",       "Interés expresado": "Descargó ebook, formulario genérico sin especificar necesidad concreta",                     "Última interacción (días)": 12, "Presupuesto estimado": "$500"},
    {"Nombre": "Pedro Martínez",  "Fuente": "LinkedIn",  "Interés expresado": "Interesado en capacitación del equipo de ventas de 10 personas",                             "Última interacción (días)": 5,  "Presupuesto estimado": "$4,000"},
    {"Nombre": "Lucía Torres",    "Fuente": "Instagram", "Interés expresado": "Vio un reel, preguntó precios generales, no especificó necesidad",                           "Última interacción (días)": 20, "Presupuesto estimado": "$300"},
    {"Nombre": "Roberto Silva",   "Fuente": "Referido",  "Interés expresado": "Necesita urgente estrategia de expansión internacional, empresa con trayectoria sólida",     "Última interacción (días)": 1,  "Presupuesto estimado": "$25,000"},
    {"Nombre": "Diana Castro",    "Fuente": "Web",       "Interés expresado": "Solicitó demo de la plataforma, startup en etapa de crecimiento buscando escalar",           "Última interacción (días)": 3,  "Presupuesto estimado": "$6,000"},
    {"Nombre": "Felipe Herrera",  "Fuente": "LinkedIn",  "Interés expresado": "Quiere mentoría en liderazgo comercial para mejorar resultados de su equipo de ventas",      "Última interacción (días)": 8,  "Presupuesto estimado": "$1,500"},
    {"Nombre": "Valentina Ruiz",  "Fuente": "Instagram", "Interés expresado": "Comentó en publicación, quiere información general de servicios disponibles",                "Última interacción (días)": 30, "Presupuesto estimado": "$200"},
])

# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────
CSS = """
<style>
/* ── Layout ── */
.main { background: #f1f5f9; }
.block-container { padding: 1.5rem 2rem 2rem !important; max-width: 1400px !important; }

/* ── Header ── */
.app-header {
    background: linear-gradient(135deg, #1e1b4b 0%, #3730a3 55%, #6366f1 100%);
    color: white;
    padding: 26px 32px;
    border-radius: 16px;
    margin-bottom: 24px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.app-header h1 { font-size: 26px; font-weight: 800; margin: 0; letter-spacing: -.5px; }
.app-header p  { font-size: 13px; color: rgba(255,255,255,.7); margin: 4px 0 0; }
.header-pill {
    background: rgba(255,255,255,.15);
    border: 1px solid rgba(255,255,255,.25);
    border-radius: 8px;
    padding: 8px 16px;
    text-align: center;
}
.header-pill .num { font-size: 26px; font-weight: 800; line-height: 1; }
.header-pill .lbl { font-size: 11px; color: rgba(255,255,255,.65); margin-top: 2px; }

/* ── Metric cards ── */
.metric-card {
    background: white;
    border-radius: 12px;
    padding: 18px 20px;
    box-shadow: 0 1px 3px rgba(0,0,0,.06), 0 1px 2px rgba(0,0,0,.04);
    border-top: 3px solid var(--c);
    height: 100%;
}
.metric-card .val { font-size: 36px; font-weight: 800; color: #0f172a; line-height: 1; margin: 6px 0 2px; }
.metric-card .lbl { font-size: 11px; font-weight: 700; color: #64748b; text-transform: uppercase; letter-spacing: .5px; }
.metric-card .sub { font-size: 12px; color: #94a3b8; margin-top: 3px; }

/* ── Section title ── */
.sec-title {
    font-size: 14px; font-weight: 700; color: #1e293b;
    padding-bottom: 8px; border-bottom: 2px solid #e2e8f0; margin-bottom: 14px;
}

/* ── Demo banner ── */
.demo-banner {
    background: #fef9c3; border: 1px solid #fde047;
    border-radius: 10px; padding: 10px 16px;
    font-size: 13px; color: #854d0e; margin-bottom: 20px;
}

/* ── Filter card ── */
.filter-card {
    background: white; border-radius: 12px;
    padding: 16px 20px; margin-bottom: 20px;
    box-shadow: 0 1px 3px rgba(0,0,0,.06);
}

/* ── Lead table ── */
.lead-table { width: 100%; border-collapse: collapse; font-size: 13px; }
.lead-table th {
    padding: 10px 14px; text-align: left;
    font-size: 11px; font-weight: 700; color: #64748b;
    text-transform: uppercase; letter-spacing: .5px;
    background: #f8fafc; border-bottom: 2px solid #e2e8f0;
}
.lead-table td { padding: 11px 14px; border-bottom: 1px solid #f1f5f9; }
.lead-table tr:hover td { background: #f8fafc; }
.lvl-badge {
    display: inline-block; padding: 3px 12px; border-radius: 20px;
    font-size: 12px; font-weight: 700; letter-spacing: .4px;
}
.score-bar-bg {
    background: #e2e8f0; border-radius: 4px; height: 6px; width: 80px; display: inline-block; vertical-align: middle;
}
.score-bar { height: 6px; border-radius: 4px; }

/* ── Detail card ── */
.detail-card {
    background: white; border-radius: 12px; padding: 22px 24px;
    box-shadow: 0 1px 3px rgba(0,0,0,.06); border-left: 4px solid var(--c);
}
.detail-card h3 { font-size: 17px; font-weight: 800; color: #0f172a; margin: 0 0 2px; }
.detail-card .meta { font-size: 12px; color: #64748b; margin-bottom: 16px; }
.info-box {
    border-radius: 8px; padding: 12px 14px; margin-bottom: 10px;
}
.info-box .box-label {
    font-size: 10px; font-weight: 700; text-transform: uppercase;
    letter-spacing: .6px; margin-bottom: 5px;
}
.info-box .box-text { font-size: 13px; line-height: 1.5; }

/* ── Streamlit overrides ── */
.stButton > button {
    border-radius: 8px !important; font-weight: 600 !important; font-size: 13px !important;
}
[data-testid="stSelectbox"] label,
[data-testid="stMultiSelect"] label { font-size: 12px !important; font-weight: 600 !important; color: #475569 !important; }
[data-testid="stTextInput"] label    { font-size: 12px !important; font-weight: 600 !important; color: #475569 !important; }
</style>
"""

# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=300, show_spinner=False)
def load_from_sheets() -> tuple[pd.DataFrame, bool]:
    sheet_id = os.getenv("GOOGLE_SHEETS_ID", "")
    creds_path = os.getenv("GOOGLE_CREDENTIALS_PATH", "credentials.json")

    if not sheet_id or sheet_id == "tu_sheet_id":
        return SAMPLE_LEADS.copy(), True

    try:
        import gspread
        from google.oauth2.service_account import Credentials as GCreds

        scope = [
            "https://spreadsheets.google.com/feeds",
            "https://www.googleapis.com/auth/drive",
        ]
        creds = GCreds.from_service_account_file(creds_path, scopes=scope)
        gc = gspread.authorize(creds)
        ws = gc.open_by_key(sheet_id).sheet1
        df = pd.DataFrame(ws.get_all_records())
        missing = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing:
            st.error(f"Columnas faltantes en el Sheet: {missing}")
            return SAMPLE_LEADS.copy(), True
        return df[REQUIRED_COLS], False
    except Exception as exc:
        st.warning(f"Google Sheets no disponible ({exc}). Usando datos de muestra.")
        return SAMPLE_LEADS.copy(), True


# ─────────────────────────────────────────────────────────────────────────────
# Groq classification
# ─────────────────────────────────────────────────────────────────────────────
def classify_leads(df: pd.DataFrame) -> pd.DataFrame:
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key or api_key == "tu_key_aqui":
        st.error("⚠️ Configura GROQ_API_KEY en tu archivo .env")
        st.stop()

    leads_json = json.dumps(df[REQUIRED_COLS].to_dict(orient="records"), ensure_ascii=False, indent=2)

    prompt = f"""Eres un experto en ventas y CRM. Clasifica cada lead con estos criterios exactos:

NIVELES:
- A (Caliente):  Interés claro + ≤3 días sin contacto + presupuesto alto  → Acción INMEDIATA
- B (Tibio):     Buen interés + ≤7 días sin contacto o presupuesto medio   → Contactar esta semana
- C (Frío):      Interés vago o 8–14 días sin contacto o presupuesto bajo  → Nutrir con contenido
- D (Inactivo):  Bajo interés o >14 días sin contacto o sin presupuesto    → Campaña masiva o archivar

Para cada lead devuelve exactamente estos 6 campos:
- nombre:              nombre del lead (cópialo literal)
- nivel:               "A", "B", "C" o "D"
- puntaje:             entero 0–100 (A=75–100, B=50–74, C=25–49, D=0–24)
- razon:               por qué tiene ese nivel (1 oración directa)
- siguiente_accion:    acción concreta con verbo imperativo, menciona el nombre del lead
- mensaje_seguimiento: mensaje de WhatsApp listo para enviar, cálido, 2–3 oraciones en español colombiano

LEADS:
{leads_json}

Responde SOLO con el JSON array sin texto extra ni markdown:
[{{"nombre":"","nivel":"","puntaje":0,"razon":"","siguiente_accion":"","mensaje_seguimiento":""}}]"""

    client = Groq(api_key=api_key)
    resp = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=4096,
        temperature=0.2,
    )
    raw = resp.choices[0].message.content.strip()
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    results = json.loads(match.group() if match else raw)

    df_res = pd.DataFrame(results)
    return df.merge(df_res, left_on="Nombre", right_on="nombre", how="left")


# ─────────────────────────────────────────────────────────────────────────────
# HTML helpers
# ─────────────────────────────────────────────────────────────────────────────
def badge(level: str) -> str:
    c = LEVEL_COLORS.get(level, LEVEL_COLORS["D"])
    return f'<span class="lvl-badge" style="background:{c["bg"]};color:{c["text"]}">Nivel {level}</span>'


def score_bar(score: int, color: str) -> str:
    pct = max(0, min(100, score))
    return (
        f'<span style="font-weight:700;color:{color};margin-right:6px">{score}</span>'
        f'<span class="score-bar-bg"><span class="score-bar" style="width:{pct}%;background:{color}"></span></span>'
    )


def days_color(days: int) -> str:
    if days <= 3:   return "#10b981"
    if days <= 7:   return "#f59e0b"
    if days <= 14:  return "#ef4444"
    return "#991b1b"


# ─────────────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────────────
if "df_raw" not in st.session_state:
    st.session_state.df_raw = None
    st.session_state.is_demo = True
if "df_classified" not in st.session_state:
    st.session_state.df_classified = None

# ─────────────────────────────────────────────────────────────────────────────
# Render — header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(CSS, unsafe_allow_html=True)

st.markdown("""
<div class="app-header">
  <div>
    <h1>🎯 LeadRank</h1>
    <p>Clasificación inteligente de leads · Groq AI + Google Sheets</p>
  </div>
  <div style="display:flex;gap:12px">
    <div class="header-pill">
      <div class="num">A→D</div>
      <div class="lbl">Niveles IA</div>
    </div>
    <div class="header-pill">
      <div class="num">Llama 3.3</div>
      <div class="lbl">Modelo</div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Load data
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state.df_raw is None:
    with st.spinner("Cargando leads..."):
        df_raw, is_demo = load_from_sheets()
        st.session_state.df_raw = df_raw
        st.session_state.is_demo = is_demo

df_raw: pd.DataFrame = st.session_state.df_raw
is_demo: bool = st.session_state.is_demo

if is_demo:
    st.markdown("""<div class="demo-banner">
    ⚠️ <strong>Modo demo:</strong> Configura <code>GOOGLE_SHEETS_ID</code> y
    <code>GOOGLE_CREDENTIALS_PATH</code> en tu .env para conectar con datos reales.
    Las columnas requeridas son: <em>Nombre, Fuente, Interés expresado,
    Última interacción (días), Presupuesto estimado</em>.
    </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Action buttons
# ─────────────────────────────────────────────────────────────────────────────
b1, b2, _ = st.columns([2, 2, 8])
with b1:
    classify_btn = st.button("⚡ Clasificar con IA", type="primary", use_container_width=True)
with b2:
    if st.button("🔄 Recargar datos", use_container_width=True):
        st.cache_data.clear()
        st.session_state.df_raw = None
        st.session_state.df_classified = None
        st.rerun()

# Auto-classify on first load
run_classify = classify_btn or st.session_state.df_classified is None

if run_classify:
    with st.spinner("🤖 Analizando leads con Llama 3.3-70b..."):
        try:
            st.session_state.df_classified = classify_leads(df_raw)
        except Exception as e:
            st.error(f"Error en la clasificación: {e}")
            st.stop()

df: pd.DataFrame = st.session_state.df_classified

# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────
total = len(df)
counts = {lvl: int((df["nivel"] == lvl).sum()) for lvl in ["A", "B", "C", "D"]}
avg_score = float(df["puntaje"].mean()) if "puntaje" in df.columns else 0

st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
mc = st.columns(5)
metric_defs = [
    ("#6366f1", "Total leads",          str(total),         f"Score promedio: {avg_score:.0f}/100"),
    (LEVEL_COLORS["A"]["border"], "🔥 Nivel A · Calientes", str(counts["A"]), "Acción inmediata"),
    (LEVEL_COLORS["B"]["border"], "💼 Nivel B · Tibios",    str(counts["B"]), "Contactar esta semana"),
    (LEVEL_COLORS["C"]["border"], "❄️ Nivel C · Fríos",     str(counts["C"]), "Nutrir con contenido"),
    (LEVEL_COLORS["D"]["border"], "💤 Nivel D · Inactivos",  str(counts["D"]), "Campaña masiva"),
]
for col, (color, label, value, sub) in zip(mc, metric_defs):
    with col:
        st.markdown(f"""
        <div class="metric-card" style="--c:{color}">
          <div class="lbl">{label}</div>
          <div class="val" style="color:{color}">{value}</div>
          <div class="sub">{sub}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Charts
# ─────────────────────────────────────────────────────────────────────────────
ch1, ch2 = st.columns(2)

with ch1:
    st.markdown('<div class="sec-title">Distribución por nivel</div>', unsafe_allow_html=True)
    lvl_df = df.groupby("nivel", sort=False).size().reset_index(name="n")
    lvl_df = lvl_df.sort_values("nivel")
    fig1 = go.Figure(go.Pie(
        labels=[f"Nivel {l}" for l in lvl_df["nivel"]],
        values=lvl_df["n"],
        hole=0.62,
        marker_colors=[LEVEL_COLORS[l]["border"] for l in lvl_df["nivel"]],
        textinfo="label+percent",
        textfont_size=12,
        hovertemplate="<b>%{label}</b><br>%{value} leads (%{percent})<extra></extra>",
    ))
    fig1.update_layout(
        showlegend=False,
        margin=dict(t=10, b=10, l=10, r=10),
        paper_bgcolor="white",
        height=260,
        annotations=[dict(
            text=f"<b>{total}</b><br><span style='font-size:11px'>leads</span>",
            x=0.5, y=0.5, font_size=18, showarrow=False,
        )],
    )
    st.plotly_chart(fig1, use_container_width=True)

with ch2:
    st.markdown('<div class="sec-title">Leads por fuente</div>', unsafe_allow_html=True)
    src_df = (
        df.groupby("Fuente")
        .agg(n=("Nombre", "count"), avg=("puntaje", "mean"))
        .reset_index()
        .sort_values("n", ascending=True)
    )
    fig2 = go.Figure(go.Bar(
        x=src_df["n"],
        y=src_df["Fuente"],
        orientation="h",
        marker_color=[SOURCE_COLORS.get(s, "#94a3b8") for s in src_df["Fuente"]],
        text=[f"  {n} lead{'s' if n != 1 else ''}" for n in src_df["n"]],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>%{x} leads<br>Score prom: %{customdata:.0f}<extra></extra>",
        customdata=src_df["avg"],
    ))
    fig2.update_layout(
        xaxis=dict(showgrid=False, visible=False),
        yaxis=dict(showgrid=False, tickfont=dict(size=13)),
        margin=dict(t=10, b=10, l=10, r=60),
        paper_bgcolor="white", plot_bgcolor="white",
        height=260,
    )
    st.plotly_chart(fig2, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# Filters
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="filter-card">', unsafe_allow_html=True)
f1, f2, f3 = st.columns([2, 2, 4])
with f1:
    lvl_filter = st.multiselect(
        "Filtrar por nivel", ["A", "B", "C", "D"], default=["A", "B", "C", "D"]
    )
with f2:
    sources = sorted(df["Fuente"].dropna().unique().tolist())
    src_filter = st.multiselect("Filtrar por fuente", sources, default=sources)
with f3:
    search = st.text_input("🔍 Buscar por nombre", placeholder="Escribe para filtrar...")
st.markdown("</div>", unsafe_allow_html=True)

df_view = df[df["nivel"].isin(lvl_filter) & df["Fuente"].isin(src_filter)].copy()
if search:
    df_view = df_view[df_view["Nombre"].str.contains(search, case=False, na=False)]
df_view = df_view.sort_values(["nivel", "puntaje"], ascending=[True, False])

# ─────────────────────────────────────────────────────────────────────────────
# Leads table
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="sec-title">Leads priorizados</div>', unsafe_allow_html=True)

if df_view.empty:
    st.info("No hay leads con los filtros seleccionados.")
else:
    rows_html = ""
    for _, r in df_view.iterrows():
        level = str(r.get("nivel", "D"))
        c = LEVEL_COLORS.get(level, LEVEL_COLORS["D"])
        score = int(r.get("puntaje", 0))
        days = int(r.get("Última interacción (días)", 0))
        src = str(r.get("Fuente", ""))
        src_c = SOURCE_COLORS.get(src, "#94a3b8")
        accion = str(r.get("siguiente_accion", "—"))
        accion_short = accion[:55] + "…" if len(accion) > 55 else accion

        rows_html += f"""
        <tr>
          <td style="border-left:3px solid {c['border']};font-weight:600;color:#0f172a">{r['Nombre']}</td>
          <td><span style="color:{src_c};font-weight:600">{src}</span></td>
          <td>{badge(level)}</td>
          <td>{score_bar(score, c['border'])}</td>
          <td style="color:{days_color(days)};font-weight:600">{days}d</td>
          <td style="color:#475569">{r.get('Presupuesto estimado','')}</td>
          <td style="color:#334155;font-size:12px">{accion_short}</td>
        </tr>"""

    st.markdown(f"""
    <div style="background:white;border-radius:12px;padding:4px 0;box-shadow:0 1px 3px rgba(0,0,0,.06);overflow:hidden;margin-bottom:20px">
      <table class="lead-table">
        <thead>
          <tr>
            <th>Nombre</th><th>Fuente</th><th>Nivel</th>
            <th>Score</th><th>Días</th><th>Presupuesto</th><th>Siguiente acción</th>
          </tr>
        </thead>
        <tbody>{rows_html}</tbody>
      </table>
    </div>
    """, unsafe_allow_html=True)

    # ─────────────────────────────────────────────────────────────────────────
    # Lead detail
    # ─────────────────────────────────────────────────────────────────────────
    st.markdown('<div class="sec-title">Detalle del lead</div>', unsafe_allow_html=True)
    names = df_view["Nombre"].tolist()
    selected = st.selectbox("Selecciona un lead", names, key="sel_lead")

    if selected:
        r = df_view[df_view["Nombre"] == selected].iloc[0]
        level = str(r.get("nivel", "D"))
        c = LEVEL_COLORS.get(level, LEVEL_COLORS["D"])
        score = int(r.get("puntaje", 0))
        days = int(r.get("Última interacción (días)", 0))

        d1, d2 = st.columns([1, 1])

        with d1:
            st.markdown(f"""
            <div class="detail-card" style="--c:{c['border']}">
              <div style="display:flex;align-items:center;gap:10px;margin-bottom:4px">
                <h3>{r['Nombre']}</h3>
                {badge(level)}
              </div>
              <div class="meta">
                {r.get('Fuente','')} · {days} días sin contacto · {r.get('Presupuesto estimado','')} · Score: {score}/100
              </div>

              <div class="info-box" style="background:#f8fafc;border-left:3px solid {c['border']}">
                <div class="box-label" style="color:{c['text']}">Interés expresado</div>
                <div class="box-text" style="color:#334155">{r.get('Interés expresado','—')}</div>
              </div>

              <div class="info-box" style="background:#f8fafc;border-left:3px solid {c['border']}">
                <div class="box-label" style="color:{c['text']}">Por qué este nivel</div>
                <div class="box-text" style="color:#334155">{r.get('razon','—')}</div>
              </div>

              <div class="info-box" style="background:#eff6ff;border-left:3px solid #3b82f6">
                <div class="box-label" style="color:#1e40af">⚡ Siguiente acción</div>
                <div class="box-text" style="color:#1e3a5f;font-weight:600">{r.get('siguiente_accion','—')}</div>
              </div>
            </div>
            """, unsafe_allow_html=True)

        with d2:
            msg = str(r.get("mensaje_seguimiento", "—"))
            st.markdown(f"""
            <div class="detail-card" style="--c:#10b981;height:100%">
              <h3 style="margin-bottom:4px">💬 Mensaje de seguimiento</h3>
              <div class="meta">Listo para copiar y enviar por WhatsApp o email</div>

              <div class="info-box" style="background:#f0fdf4;border:1px solid #bbf7d0;border-radius:10px">
                <div class="box-text" style="color:#166534;font-style:italic;line-height:1.6;font-size:14px">{msg}</div>
              </div>

              <div style="margin-top:10px;font-size:11px;color:#94a3b8">
                📋 Selecciona el texto de arriba y cópialo directamente en WhatsApp o tu cliente de email.
              </div>
            </div>
            """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div style="text-align:center;font-size:12px;color:#94a3b8;padding:28px 0 8px">
  LeadRank · Powered by Groq + Llama 3.3-70b-versatile ·
  Última actualización: {datetime.now().strftime('%d/%m/%Y %H:%M')}
</div>
""", unsafe_allow_html=True)
