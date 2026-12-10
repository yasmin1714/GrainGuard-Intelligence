from pathlib import Path
import html
import json
import os
import requests
from dotenv import load_dotenv
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_autorefresh import st_autorefresh

# =====================================================================
# CONFIG
# =====================================================================
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / '.env')
RAW_FILE = ROOT / 'data/raw/warehouse_sensor_data.csv'
PRED_FILE = ROOT / 'data/live_inference/live_predictions.csv'
EVENT_FILE = ROOT / 'data/live_inference/anomaly_events.csv'
GRAIN_META = ROOT / 'models/environmental_risk_metadata.json'
BEEF_META = ROOT / 'models/beef_experiment/model_metadata.json'
ANOMALY_DIR = ROOT / 'models/live_anomaly'
NODES = ['NODE_01', 'NODE_02', 'NODE_03']
SENSORS = {
    'Temperature': ('temperature', '°C'),
    'Humidity': ('humidity', '%'),
    'MQ135 raw response': ('mq135_raw', 'ADC'),
}
TZ = 'Asia/Kolkata'
ACTIVE_SECONDS, DELAYED_SECONDS = 180, 600

# ---- Prototype warehouse geometry (all values in cm) ------------------
# Outer box is 48 x 30 x 11 cm with ~2.5 cm foam walls and a ~1.5 cm base.
WAREHOUSE_LENGTH_CM = 48.0
WAREHOUSE_WIDTH_CM = 30.0
WAREHOUSE_HEIGHT_CM = 11.0
WALL_THICKNESS_CM = 2.5
BASE_THICKNESS_CM = 1.5

# Nodes are mounted flat on the floor of each bay. Update after any re-placement.
WAREHOUSE_LAYOUT = {
    'NODE_01': {'x': 6.5,  'y': 16.0, 'z': 2.0, 'zone': 'Left bay (Front-left)'},
    'NODE_02': {'x': 21.5, 'y': 13.0, 'z': 2.0, 'zone': 'Middle bay (Center)'},
    'NODE_03': {'x': 35.5, 'y': 13.0, 'z': 2.0, 'zone': 'Right bay (Rear-right)'},
}
# USB power cables exit together at the front-right corner (direct ESP32 -> Wi-Fi, no gateway ESP32).
CABLE_EXIT = {'x': 41.0, 'y': 1.5, 'z': 2.0}

# Staggered foam dividers: (x0, y0, z0, x1, y1, z1, name)
PARTITIONS = [
    (14.5, 2.5, 1.5, 17.0, 16.0, 9.0, 'Partition A (Left)'),
    (27.5, 10.0, 1.5, 30.0, 27.5, 9.0, 'Partition B (Right)'),
]
# Perimeter walls: (x0, y0, z0, x1, y1, z1, opacity, name)
WALLS = [
    (0, 0, 1.5, 48, 2.5, 11, 0.25, 'Front Wall (GrainGuard)'),
    (0, 27.5, 1.5, 48, 30, 11, 0.45, 'Rear Wall'),
    (0, 2.5, 1.5, 2.5, 27.5, 11, 0.45, 'Left Wall'),
    (45.5, 2.5, 1.5, 48, 27.5, 11, 0.45, 'Right Wall'),
]
# Simulated grain bags, 6 x 4 x 3 cm (optionally rotated): (x0, y0, dx, dy)
BAG_HEIGHT_CM = 3.0
SIM_BAGS = {
    'NODE_01': [(3, 4, 6, 4), (3, 9, 6, 4), (9.5, 4, 4, 6), (9.5, 10.5, 4, 6)],
    'NODE_02': [(18, 4, 6, 4), (18, 18, 6, 4), (25, 4, 4, 6)],
    'NODE_03': [(32, 4, 6, 4), (39, 4, 6, 4), (32, 18, 6, 4), (39, 18, 6, 4)],
}

# ---- Blynk device HTTPS API (tokens come from the project-root .env) --
BLYNK_BASE_URL = os.getenv('BLYNK_SERVER_URL', 'https://blynk.cloud').rstrip('/')
BLYNK_TOKENS = {
    'NODE_01': os.getenv('BLYNK_TOKEN_NODE_01', '').strip(),
    'NODE_02': os.getenv('BLYNK_TOKEN_NODE_02', '').strip(),
    'NODE_03': os.getenv('BLYNK_TOKEN_NODE_03', '').strip(),
}

st.set_page_config(page_title='GrainGuard | Warehouse Intelligence', page_icon='🌱', layout='wide')
st_autorefresh(interval=5000, key='grainguard_refresh')

# =====================================================================
# THEME (dark / light, switchable with a click)
# =====================================================================
THEMES = {
    'dark': {
        'bg1': '#08111f', 'bg2': '#0d1b2e', 'glow1': 'rgba(43,91,128,.30)', 'glow2': 'rgba(53,212,154,.10)',
        'text': '#edf4fc', 'muted': '#a9bdd4', 'soft': '#b3c3d6',
        'card1': '#17283e', 'card2': '#101d30', 'border': '#2a405b',
        'hero1': '#172a41', 'hero2': '#0d1d2f', 'accent': '#78dcb6', 'accent2': '#4aa8ff',
        'accent_soft': 'rgba(120,220,182,.28)', 'side': '#0c1727', 'side_border': '#263a52',
        'shadow': 'rgba(0,0,0,.35)', 'shine': 'rgba(255,255,255,.07)', 'track': 'rgba(130,160,190,.18)',
        'live_t': '#70e2b6', 'warn_t': '#ffd28a', 'off_t': '#ff9aaa', 'foot': '#f6c978',
        'plotly': 'plotly_dark', 'plot_bg': 'rgba(12,23,39,.45)', 'grid': 'rgba(130,160,190,.12)',
        'floor': '#6b5e3c', 'wall': '#dce6f2', 'partition': '#cbd5e1', 'bag': '#d4a94c', 'edge': '#e7f1fb',
        'map_label': '#aebfd2', 'scene_axis': '#8ba8c5',
    },
    'light': {
        'bg1': '#f3f7fc', 'bg2': '#e4edf7', 'glow1': 'rgba(74,168,255,.22)', 'glow2': 'rgba(53,212,154,.18)',
        'text': '#13263b', 'muted': '#50647b', 'soft': '#475b72',
        'card1': '#ffffff', 'card2': '#f5f9fd', 'border': '#cfdceb',
        'hero1': '#ffffff', 'hero2': '#e9f3fb', 'accent': '#0c9a6b', 'accent2': '#2878d6',
        'accent_soft': 'rgba(12,154,107,.28)', 'side': '#ffffff', 'side_border': '#d5e1ee',
        'shadow': 'rgba(40,70,110,.16)', 'shine': 'rgba(255,255,255,.75)', 'track': 'rgba(60,90,130,.14)',
        'live_t': '#0b7a55', 'warn_t': '#996000', 'off_t': '#c0243c', 'foot': '#9a6700',
        'plotly': 'plotly_white', 'plot_bg': 'rgba(255,255,255,.65)', 'grid': 'rgba(60,90,130,.12)',
        'floor': '#b89f6a', 'wall': '#8fa9c4', 'partition': '#7f95ad', 'bag': '#c98e1c', 'edge': '#27425f',
        'map_label': '#50647b', 'scene_axis': '#50647b',
    },
}

if 'theme' not in st.session_state:
    qp_theme = st.query_params.get('theme', 'dark')
    st.session_state.theme = qp_theme if qp_theme in THEMES else 'dark'


def toggle_theme():
    new_theme = 'light' if st.session_state.theme == 'dark' else 'dark'
    st.session_state.theme = new_theme
    st.query_params['theme'] = new_theme  # keeps the choice after a browser refresh


T = THEMES[st.session_state.theme]
IS_DARK = st.session_state.theme == 'dark'

# Streamlit draws some widgets (tables, JSON, alerts) in ITS OWN base theme (light/dark from the
# browser or config.toml). Detect it so we can recolour those widgets to match the chosen theme.
try:
    STREAMLIT_BASE = st.context.theme.type
except Exception:
    STREAMLIT_BASE = None
if STREAMLIT_BASE not in ('light', 'dark'):
    STREAMLIT_BASE = st.get_option('theme.base') if st.get_option('theme.base') in ('light', 'dark') else 'light'
NEEDS_INVERT = STREAMLIT_BASE != st.session_state.theme


def plotly_show(fig, **kwargs):
    """theme=None stops Streamlit from overriding our Plotly colours (legend/axis text, colorway)."""
    kwargs.setdefault('use_container_width', True)
    st.plotly_chart(fig, theme=None, **kwargs)


def json_block(obj):
    """Theme-aware JSON viewer (st.json is always drawn on a white card)."""
    text = html.escape(json.dumps(obj, indent=2, default=str))
    st.markdown(f'<pre class="json-block">{text}</pre>', unsafe_allow_html=True)


ROOT_VARS = ':root{' + ''.join(f'--{k.replace("_", "-")}:{v};' for k, v in T.items()) + '}'

STATIC_CSS = '''
.stApp{
  background:
    radial-gradient(circle at 85% 0%,var(--glow1),transparent 32%),
    radial-gradient(circle at 6% 100%,var(--glow2),transparent 32%),
    linear-gradient(135deg,var(--bg1),var(--bg2),var(--bg1));
  background-size:auto,auto,300% 300%;
  animation:bgshift 40s ease-in-out infinite;
  color:var(--text);
}
@keyframes bgshift{0%{background-position:0 0,0 0,0% 50%}50%{background-position:0 0,0 0,100% 50%}100%{background-position:0 0,0 0,0% 50%}}
.stApp,.stApp p,.stApp span,.stApp label,.stApp li,.stApp h1,.stApp h2,.stApp h3,.stApp h4{color:var(--text)}
[data-testid="stHeader"]{background:transparent;backdrop-filter:blur(8px)}
[data-testid="stSidebar"]{background:var(--side);border-right:1px solid var(--side-border)}
[data-testid="stSidebar"] *{color:var(--text)}
.stCaption,small,[data-testid="stCaptionContainer"]{color:var(--muted)!important}
hr{border-color:var(--side-border)!important}

/* scrollbars */
::-webkit-scrollbar{width:9px;height:9px}
::-webkit-scrollbar-thumb{background:var(--border);border-radius:9px}
::-webkit-scrollbar-thumb:hover{background:var(--accent)}

/* hero: one orchestrated light sweep */
.hero{position:relative;overflow:hidden;padding:24px 28px;border:1px solid var(--border);border-radius:20px;
  background:linear-gradient(115deg,var(--hero1),var(--hero2));margin-bottom:18px;box-shadow:0 14px 40px var(--shadow)}
.hero::before{content:'';position:absolute;left:0;top:0;bottom:0;width:4px;background:linear-gradient(var(--accent),var(--accent2))}
.hero::after{content:'';position:absolute;top:0;left:-45%;width:35%;height:100%;
  background:linear-gradient(100deg,transparent,var(--shine),transparent);animation:sweep 7s ease-in-out infinite}
@keyframes sweep{0%{left:-45%}55%,100%{left:125%}}
.eyebrow{color:var(--accent);font-size:11px;font-weight:800;letter-spacing:1.6px}
.hero-title{font-size:32px;font-weight:850;letter-spacing:-.7px;
  background:linear-gradient(90deg,var(--text) 0%,var(--accent) 50%,var(--text) 100%);background-size:220% 100%;
  -webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent;animation:titleflow 9s linear infinite}
@keyframes titleflow{from{background-position:0% 0}to{background-position:220% 0}}
.hero-sub,.muted{color:var(--muted);font-size:14px}
.section-kicker{display:flex;align-items:center;gap:9px;color:var(--muted);font-size:11px;font-weight:800;letter-spacing:1.4px;text-transform:uppercase;margin:4px 0 10px}
.section-kicker::before{content:'';width:18px;height:3px;border-radius:3px;background:linear-gradient(90deg,var(--accent),var(--accent2))}

/* cards */
.node-card,.model-box,div[data-testid="stMetric"]{
  position:relative;overflow:hidden;background:linear-gradient(145deg,var(--card1),var(--card2));
  border:1px solid var(--border);border-radius:17px;padding:17px 18px;box-shadow:0 9px 24px var(--shadow);
  transition:transform .25s ease,box-shadow .25s ease,border-color .25s ease}
.node-card:hover,.model-box:hover,div[data-testid="stMetric"]:hover{
  transform:translateY(-4px);border-color:var(--accent);box-shadow:0 16px 36px var(--shadow),0 0 0 1px var(--accent-soft)}
.node-card{min-height:240px}
.node-card::before{content:'';position:absolute;left:0;right:0;top:0;height:3px;background:var(--bar,var(--accent))}
.node-top{display:flex;align-items:center;justify-content:space-between;gap:8px}
.node-title,.model-title{font-size:15px;font-weight:800;color:var(--text)}
.node-reading{font-size:30px;font-weight:850;color:var(--text);margin-top:14px}
.node-detail,.model-copy{color:var(--soft);font-size:13px;margin-top:5px;line-height:1.55}
.bar{height:5px;border-radius:99px;background:var(--track);margin:3px 0 7px;overflow:hidden}
.bar>i{display:block;height:100%;border-radius:99px;background:linear-gradient(90deg,var(--accent),var(--accent2));transition:width .9s ease}
.model-box{min-height:190px}.model-title{font-size:16px;margin-bottom:9px}
.model-foot{color:var(--foot);font-size:12px;margin-top:12px}
[data-testid="stMetricLabel"]{color:var(--muted)!important}
[data-testid="stMetricValue"]{color:var(--text)!important}

/* status pills */
.status-pill{display:inline-flex;align-items:center;gap:7px;border-radius:999px;padding:5px 10px;font-size:11px;font-weight:800;border:1px solid transparent}
.pill-live{color:var(--live-t);background:rgba(53,212,154,.12);border-color:rgba(53,212,154,.40)}
.pill-warn{color:var(--warn-t);background:rgba(246,189,96,.14);border-color:rgba(246,189,96,.45)}
.pill-off{color:var(--off-t);background:rgba(255,101,122,.12);border-color:rgba(255,101,122,.42)}
.pulse{width:8px;height:8px;border-radius:50%;display:inline-block;background:#35d49a;animation:pulse 1.8s infinite}
.pulse-warn{background:#f6bd60;animation:pulsewarn 1.8s infinite}
.pulse-off{background:#ff657a;animation:none}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(53,212,154,.55)}70%{box-shadow:0 0 0 8px rgba(53,212,154,0)}100%{box-shadow:0 0 0 0 rgba(53,212,154,0)}}
@keyframes pulsewarn{0%{box-shadow:0 0 0 0 rgba(246,189,96,.55)}70%{box-shadow:0 0 0 8px rgba(246,189,96,0)}100%{box-shadow:0 0 0 0 rgba(246,189,96,0)}}

/* alerts */
.alert-card{border:1px solid rgba(255,101,122,.55);background:linear-gradient(100deg,rgba(255,101,122,.16),rgba(255,101,122,.04));
  border-radius:13px;padding:13px 16px;margin:8px 0;animation:alertglow 2.6s ease-in-out infinite}
@keyframes alertglow{0%,100%{box-shadow:0 0 0 0 rgba(255,101,122,0)}50%{box-shadow:0 0 18px 1px rgba(255,101,122,.30)}}
.success-card{border:1px solid rgba(53,212,154,.40);background:rgba(53,212,154,.10);border-radius:13px;padding:13px 16px}

/* widgets */
[data-baseweb="select"]>div,[data-baseweb="input"]>div,[data-baseweb="base-input"],textarea{
  background:var(--card2)!important;color:var(--text)!important;border-color:var(--border)!important}
[data-baseweb="select"] *,[data-baseweb="input"] input,textarea{color:var(--text)!important}
[data-baseweb="popover"] ul,[data-baseweb="popover"] li,[data-baseweb="menu"]{background:var(--card1)!important;color:var(--text)!important}
[data-baseweb="tag"]{background:var(--accent-soft)!important}
[data-baseweb="tag"] *{color:var(--text)!important}
.stTabs [data-baseweb="tab"]{color:var(--muted);transition:color .2s}
.stTabs [data-baseweb="tab"]:hover,.stTabs [aria-selected="true"]{color:var(--text)}
.stTabs [data-baseweb="tab-highlight"]{background:linear-gradient(90deg,var(--accent),var(--accent2))}
[data-testid="stExpander"]{border:1px solid var(--border);border-radius:13px;background:var(--card2)}
.stButton button,.stDownloadButton button{border:1px solid var(--border);background:linear-gradient(145deg,var(--card1),var(--card2));
  color:var(--text);border-radius:11px;font-weight:700;transition:transform .2s ease,box-shadow .2s ease,border-color .2s ease}
.stButton button:hover,.stDownloadButton button:hover{transform:translateY(-2px);border-color:var(--accent);
  box-shadow:0 8px 20px var(--shadow);color:var(--text)}
.stButton button:active{transform:translateY(0)}
[data-testid="stSidebar"] [role="radiogroup"] label{padding:6px 10px;border-radius:10px;transition:background .2s}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:var(--accent-soft)}


/* header toolbar (Deploy / menu) */
[data-testid="stHeader"] *,[data-testid="stToolbar"] *{color:var(--text)!important}
/* expanders: header + body */
[data-testid="stExpander"] details,[data-testid="stExpander"] summary{background:var(--card2)!important;color:var(--text)!important}
[data-testid="stExpander"] summary:hover{background:var(--accent-soft)!important}
[data-testid="stExpander"] summary *,[data-testid="stExpander"] summary svg{color:var(--text)!important;fill:var(--text)!important}
/* alerts (st.info / success / warning) */
[data-testid="stAlert"]{background:var(--card2)!important;border:1px solid var(--border);border-radius:13px}
[data-testid="stAlert"] *{color:var(--text)!important}
/* JSON viewer */
.json-block{background:var(--card2);color:var(--text);border:1px solid var(--border);border-radius:12px;padding:14px 16px;
  font-size:12.5px;line-height:1.55;overflow:auto;max-height:420px;white-space:pre;font-family:ui-monospace,Menlo,Consolas,monospace}
/* multiselect chips */
.stMultiSelect span[data-baseweb="tag"],span[data-baseweb="tag"],[data-baseweb="tag"]{background:var(--accent-soft)!important;background-color:var(--accent-soft)!important;border:1px solid var(--accent)}
.stMultiSelect span[data-baseweb="tag"] *,[data-baseweb="tag"] *{color:var(--text)!important;background:transparent!important}
/* checkbox / radio labels, text area and code */
[data-testid="stCheckbox"] label *,[data-testid="stRadio"] label *{color:var(--text)!important}
[data-testid="stCode"],pre{background:var(--card2)!important;color:var(--text)!important}
[data-testid="stDownloadButton"] button *,.stButton button *{color:var(--text)!important}

@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
'''
INVERT_CSS = '[data-testid="stDataFrame"]{filter:invert(.92) hue-rotate(180deg);border-radius:12px}' if NEEDS_INVERT else ''
st.markdown(f'<style>{ROOT_VARS}{STATIC_CSS}{INVERT_CSS}</style>', unsafe_allow_html=True)


# =====================================================================
# DATA HELPERS
# =====================================================================
def load_csv(path):
    try:
        return pd.read_csv(path) if path.exists() and path.stat().st_size else pd.DataFrame()
    except Exception as exc:
        st.warning(f'Could not read {path.name}: {exc}')
        return pd.DataFrame()


def load_json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    except Exception:
        return {}


def prepare(df):
    df = df.copy()
    if df.empty:
        return df
    if 'timestamp' in df:
        df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True, errors='coerce').dt.tz_convert(TZ)
    for c in ['temperature', 'humidity', 'mq135_raw', 'mq135_voltage', 'anomaly_score']:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    if 'node_id' in df:
        df['node_id'] = df['node_id'].astype(str)
    return df


def latest_by_node(df):
    if df.empty or 'node_id' not in df:
        return pd.DataFrame()
    if 'timestamp' in df:
        df = df.sort_values('timestamp')
    return df.groupby('node_id', as_index=False).tail(1)


@st.cache_data(ttl=10, show_spinner=False)
def query_blynk_device_status(node: str, token: str, base_url: str):
    """Return Blynk Cloud's actual hardware connection state.

    Blynk endpoint returns plain-text true/false. Redirects are followed
    because Blynk may redirect requests to the device's regional server.
    """
    if not token:
        return 'NOT CONFIGURED', 'Add device token to .env', None

    endpoint = f'{base_url}/external/api/isHardwareConnected'
    try:
        response = requests.get(endpoint, params={'token': token}, timeout=5, allow_redirects=True)
        response.raise_for_status()
        body = response.text.strip().lower()
        if body == 'true':
            return 'ONLINE', 'Blynk confirms hardware connected', True
        if body == 'false':
            return 'OFFLINE', 'Blynk confirms hardware disconnected', False
        # Do not expose response bodies; they may contain sensitive provider details.
        return 'UNKNOWN', f'Unexpected Blynk response (HTTP {response.status_code})', None
    except requests.RequestException as exc:
        return 'UNKNOWN', f'Blynk API unavailable: {type(exc).__name__}', None


def get_blynk_statuses():
    """Query each configured device and keep CSV freshness separate."""
    return {
        node: query_blynk_device_status(node, BLYNK_TOKENS.get(node, ''), BLYNK_BASE_URL)
        for node in NODES
    }


def csv_freshness_label(timestamp, now):
    """Describe when CSV last changed; this is not hardware connectivity."""
    if pd.isna(timestamp):
        return 'No CSV reading'
    age = max(0, (now - timestamp).total_seconds())
    if age <= ACTIVE_SECONDS:
        return f'CSV updated {int(age)}s ago'
    if age <= DELAYED_SECONDS:
        return f'CSV delayed · {int(age // 60)}m ago'
    return f'Last CSV reading · {int(age // 60)}m ago'


def blynk_style(status):
    if status == 'ONLINE':
        return 'pill-live', 'pulse'
    if status == 'OFFLINE':
        return 'pill-off', 'pulse-off'
    return 'pill-warn', 'pulse-warn'


CONNECTION_COLOURS = {'ONLINE': '#35d49a', 'OFFLINE': '#ff657a', 'UNKNOWN': '#f6bd60', 'NOT CONFIGURED': '#94a3b8'}


def csv_bytes(df):
    out = df.copy()
    if 'timestamp' in out:
        out['timestamp'] = out['timestamp'].astype(str)
    return out.to_csv(index=False).encode('utf-8-sig')


def plot_style(fig, height=360):
    fig.update_layout(
        template=T['plotly'], paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor=T['plot_bg'], height=height,
        margin=dict(l=12, r=12, t=55, b=12), font=dict(color=T['text']), hovermode='x unified',
        transition=dict(duration=400, easing='cubic-in-out'),
    )
    fig.update_xaxes(showgrid=True, gridcolor=T['grid'])
    fig.update_yaxes(showgrid=True, gridcolor=T['grid'])
    return fig


def section(name, desc=None):
    st.markdown(f'<div class="section-kicker">{name}</div>', unsafe_allow_html=True)
    if desc:
        st.caption(desc)


# =====================================================================
# LOAD DATA
# =====================================================================
raw = prepare(load_csv(RAW_FILE))
predictions = prepare(load_csv(PRED_FILE))
events = prepare(load_csv(EVENT_FILE))
grain_meta = load_json(GRAIN_META)
beef_meta = load_json(BEEF_META)
now = pd.Timestamp.now(tz=TZ)
latest_raw = latest_by_node(raw)
latest_pred = latest_by_node(predictions)
blynk_statuses = get_blynk_statuses()
if not events.empty and 'classification' in events:
    events = events[events['classification'].astype(str).str.upper().eq('ANOMALY')].copy()


def node_snapshot(node):
    """Everything the cards and maps need to know about one node."""
    r = latest_raw[latest_raw.node_id == node] if not latest_raw.empty else pd.DataFrame()
    p = latest_pred[latest_pred.node_id == node] if not latest_pred.empty else pd.DataFrame()
    state, detail, _ = blynk_statuses[node]
    snap = {
        'node': node, 'state': state, 'detail': detail,
        'temp': None, 'hum': None, 'mq': None,
        'seen': 'No CSV readings received', 'freshness': 'No CSV reading',
        'cls': 'BASELINE / NO PREDICTION',
    }
    if not r.empty:
        row = r.iloc[0]
        snap['temp'], snap['hum'], snap['mq'] = row.get('temperature'), row.get('humidity'), row.get('mq135_raw')
        ts = row.get('timestamp', pd.NaT)
        snap['seen'] = ts.strftime('%I:%M:%S %p IST') if pd.notna(ts) else 'Unknown'
        snap['freshness'] = csv_freshness_label(ts, now)
    if not p.empty:
        snap['cls'] = str(p.iloc[0].get('classification', 'BASELINE / NO PREDICTION')).upper()
    return snap


def fmt(value, pattern, empty='—'):
    return pattern.format(value) if value is not None and pd.notna(value) else empty


# Alert toast is emitted once per new node/timestamp key per browser session.
if 'seen_alerts' not in st.session_state:
    st.session_state.seen_alerts = set()
if not events.empty and {'timestamp', 'node_id'}.issubset(events.columns):
    for _, a in events.sort_values('timestamp', ascending=False).head(50).iterrows():
        key = f"{a['node_id']}|{a['timestamp']}"
        if key not in st.session_state.seen_alerts:
            st.toast(f"Anomaly detected at {a['node_id']}", icon='🚨')
            st.session_state.seen_alerts.add(key)


# =====================================================================
# WAREHOUSE MAPS (3D prototype + top-down plan)
# =====================================================================
def box_mesh(x0, y0, z0, x1, y1, z1, color, opacity, name):
    """A solid cuboid as a Plotly Mesh3d (8 vertices, 12 triangles)."""
    return go.Mesh3d(
        x=[x0, x1, x1, x0, x0, x1, x1, x0],
        y=[y0, y0, y1, y1, y0, y0, y1, y1],
        z=[z0, z0, z0, z0, z1, z1, z1, z1],
        i=[0, 0, 4, 4, 0, 0, 2, 2, 0, 0, 1, 1],
        j=[1, 2, 5, 6, 1, 5, 3, 7, 3, 7, 2, 6],
        k=[2, 3, 6, 7, 5, 4, 7, 6, 7, 4, 6, 5],
        color=color, opacity=opacity, flatshading=True, name=name,
        hoverinfo='name', showlegend=False,
        lighting=dict(ambient=0.72, diffuse=0.85, specular=0.25, roughness=0.6),
    )


def node_hover(snap, pos):
    return (f"<b>{snap['node']}</b><br>Location: {pos['zone']}<br>Connection: {snap['state']}"
            f"<br>Classification: {snap['cls']}"
            f"<br>Temperature: {fmt(snap['temp'], '{:.1f} °C')}"
            f"<br>Humidity: {fmt(snap['hum'], '{:.1f}%')}"
            f"<br>MQ135 raw: {fmt(snap['mq'], '{:.0f}')}"
            f"<br>Position: ({pos['x']}, {pos['y']}, {pos['z']}) cm")


def build_3d_map(show_bags=True, show_beams=True):
    fig = go.Figure()
    L, W = WAREHOUSE_LENGTH_CM, WAREHOUSE_WIDTH_CM
    fig.add_trace(box_mesh(0, 0, 0, L, W, BASE_THICKNESS_CM, T['floor'], 0.95, 'Warehouse floor'))
    for x0, y0, z0, x1, y1, z1, op, name in WALLS:
        fig.add_trace(box_mesh(x0, y0, z0, x1, y1, z1, T['wall'], op, name))
    for x0, y0, z0, x1, y1, z1, name in PARTITIONS:
        fig.add_trace(box_mesh(x0, y0, z0, x1, y1, z1, T['partition'], 0.85, name))
    if show_bags:
        for node, bags in SIM_BAGS.items():
            for n, (bx, by, dx, dy) in enumerate(bags, start=1):
                fig.add_trace(box_mesh(bx, by, BASE_THICKNESS_CM, bx + dx, by + dy,
                                       BASE_THICKNESS_CM + BAG_HEIGHT_CM, T['bag'], 0.9,
                                       f'Simulated grain bag · {node} · #{n}'))

    for node in NODES:
        pos = WAREHOUSE_LAYOUT[node]
        snap = node_snapshot(node)
        colour = CONNECTION_COLOURS.get(snap['state'], '#94a3b8')
        hover = node_hover(snap, pos)
        if show_beams:  # vertical "signal beam" so each node is easy to spot inside the box
            fig.add_trace(go.Scatter3d(
                x=[pos['x'], pos['x']], y=[pos['y'], pos['y']], z=[pos['z'], 9.5], mode='lines',
                line=dict(color=colour, width=4, dash='dot'), hoverinfo='skip', showlegend=False))
        fig.add_trace(go.Scatter3d(  # soft halo
            x=[pos['x']], y=[pos['y']], z=[pos['z']], mode='markers',
            marker=dict(size=22, color=colour, opacity=0.25), hoverinfo='skip', showlegend=False))
        fig.add_trace(go.Scatter3d(
            x=[pos['x']], y=[pos['y']], z=[pos['z']], mode='markers+text', text=[node],
            textposition='top center', textfont=dict(size=13, color=T['text']),
            marker=dict(size=11, color=colour, line=dict(color=T['edge'], width=2)),
            name=f"{node} · {snap['state']}", hovertext=[hover], hoverinfo='text'))

    fig.add_trace(go.Scatter3d(
        x=[CABLE_EXIT['x']], y=[CABLE_EXIT['y']], z=[CABLE_EXIT['z']], mode='markers+text',
        text=['USB power exit'], textposition='bottom center', textfont=dict(size=10, color=T['map_label']),
        marker=dict(size=7, color='#f6bd60', symbol='diamond', line=dict(color=T['edge'], width=1)),
        name='Cable exit (front-right)', hovertext=['USB power cables exit here. ESP32 nodes connect straight to Wi-Fi.'],
        hoverinfo='text'))

    axis = dict(showbackground=False, gridcolor=T['grid'], zeroline=False,
                color=T['scene_axis'], tickfont=dict(size=10))
    fig.update_layout(
        template=T['plotly'], paper_bgcolor='rgba(0,0,0,0)', height=560,
        margin=dict(l=0, r=0, t=10, b=0), font=dict(color=T['text']),
        legend=dict(orientation='h', y=-0.02, bgcolor='rgba(0,0,0,0)'),
        scene=dict(
            xaxis=dict(title='Length (cm)', range=[-1, L + 1], **axis),
            yaxis=dict(title='Width (cm)', range=[-1, W + 1], **axis),
            zaxis=dict(title='Height (cm)', range=[0, WAREHOUSE_HEIGHT_CM + 1], **axis),
            aspectmode='manual', aspectratio=dict(x=1.6, y=1.0, z=0.45),
            camera=dict(eye=dict(x=0.9, y=-1.75, z=1.05)),
            bgcolor='rgba(0,0,0,0)',
        ),
    )
    return fig


def build_2d_map():
    fig = go.Figure()
    L, W, t = WAREHOUSE_LENGTH_CM, WAREHOUSE_WIDTH_CM, WALL_THICKNESS_CM
    # Outer foam shell, then the inner cavity
    fig.add_shape(type='rect', x0=0, y0=0, x1=L, y1=W, line=dict(color=T['scene_axis'], width=2),
                  fillcolor=T['wall'], opacity=0.55, layer='below')
    fig.add_shape(type='rect', x0=t, y0=t, x1=L - t, y1=W - t, line=dict(color=T['scene_axis'], width=1),
                  fillcolor=T['plot_bg'], layer='below')
    for x in range(5, int(L), 5):
        fig.add_shape(type='line', x0=x, y0=t, x1=x, y1=W - t,
                      line=dict(color=T['grid'], width=1, dash='dot'), layer='below')
    for y in range(5, int(W), 5):
        fig.add_shape(type='line', x0=t, y0=y, x1=L - t, y1=y,
                      line=dict(color=T['grid'], width=1, dash='dot'), layer='below')
    for x0, y0, _, x1, y1, _, name in PARTITIONS:
        fig.add_shape(type='rect', x0=x0, y0=y0, x1=x1, y1=y1, line=dict(color=T['scene_axis'], width=1),
                      fillcolor=T['partition'], opacity=0.9)
        fig.add_annotation(x=(x0 + x1) / 2, y=y1 + 1.4, text=name.split(' (')[0], showarrow=False,
                           font=dict(size=9, color=T['map_label']))
    for node, bags in SIM_BAGS.items():
        for bx, by, dx, dy in bags:
            fig.add_shape(type='rect', x0=bx, y0=by, x1=bx + dx, y1=by + dy,
                          line=dict(color=T['bag'], width=1), fillcolor=T['bag'], opacity=0.35)

    for node in NODES:
        pos = WAREHOUSE_LAYOUT[node]
        snap = node_snapshot(node)
        colour = CONNECTION_COLOURS.get(snap['state'], '#94a3b8')
        fig.add_trace(go.Scatter(
            x=[pos['x']], y=[pos['y']], mode='markers+text', text=[node], textposition='top center',
            textfont=dict(size=13, color=T['text']),
            marker=dict(size=25, color=colour, line=dict(color=T['edge'], width=2)),
            name=f"{node} · {snap['state']}", hovertext=[node_hover(snap, pos)], hoverinfo='text'))
        fig.add_annotation(x=pos['x'], y=pos['y'] - 2.6, text=pos['zone'], showarrow=False,
                           font=dict(size=10, color=T['map_label']))
    fig.add_trace(go.Scatter(
        x=[CABLE_EXIT['x']], y=[CABLE_EXIT['y']], mode='markers', name='Cable exit (front-right)',
        marker=dict(size=12, color='#f6bd60', symbol='diamond', line=dict(color=T['edge'], width=1)),
        hovertext=['USB power cables exit here'], hoverinfo='text'))
    fig.add_annotation(x=L / 2, y=W + 1.8, text='WAREHOUSE PROTOTYPE · TOP-DOWN PLAN (cm)',
                       showarrow=False, font=dict(size=12, color=T['map_label']))
    fig.update_layout(
        template=T['plotly'], paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=470,
        margin=dict(l=25, r=25, t=55, b=25), font=dict(color=T['text']),
        legend=dict(orientation='h', y=-0.13),
        xaxis=dict(title='Length (cm)', range=[-1, L + 1], showgrid=False, zeroline=False, constrain='domain'),
        yaxis=dict(title='Width (cm)', range=[-1, W + 4], showgrid=False, zeroline=False,
                   scaleanchor='x', scaleratio=1),
    )
    return fig


# =====================================================================
# SIDEBAR / HEADER
# =====================================================================
st.sidebar.markdown('## 🌾 GrainGuard')
st.sidebar.caption('WAREHOUSE INTELLIGENCE PLATFORM')
st.sidebar.button('☀️ Switch to light mode' if IS_DARK else '🌙 Switch to dark mode',
                  key='theme_btn_side', on_click=toggle_theme, use_container_width=True)
st.sidebar.divider()
page = st.sidebar.radio('WORKSPACE', ['Overview', 'Live Sensors', 'Anomaly Center', 'Model Performance', 'Data & Reports'])
st.sidebar.divider()
st.sidebar.markdown('**SYSTEM PIPELINE**')
st.sidebar.caption('ESP32 → Blynk → Python → CSV → Isolation Forest')
st.sidebar.success('Auto-refresh enabled · 5 seconds')
st.sidebar.caption(f"Dashboard time: {now.strftime('%d %b %Y · %I:%M:%S %p IST')}")
if st.sidebar.button('Refresh dashboard now', use_container_width=True):
    st.rerun()

_, theme_col = st.columns([6, 1])
theme_col.button('☀️ Light' if IS_DARK else '🌙 Dark', key='theme_btn_top', on_click=toggle_theme,
                 use_container_width=True, help='Switch between dark and light theme')

st.markdown('''<div class="hero"><div class="eyebrow">SMART STORAGE · EDGE IOT · ENVIRONMENTAL INTELLIGENCE</div>
<div class="hero-title">🌾 GrainGuard Intelligence</div>
<div class="hero-sub">Multi-node warehouse monitoring, live sensor telemetry and environmental anomaly surveillance.</div></div>''',
            unsafe_allow_html=True)

latest_time = raw['timestamp'].max() if not raw.empty and 'timestamp' in raw else pd.NaT
if pd.notna(latest_time):
    age = max(0, (now - latest_time).total_seconds())
    if age <= ACTIVE_SECONDS:
        st.caption(f"Latest CSV sensor record: {latest_time.strftime('%d %b %Y, %I:%M:%S %p IST')} · {int(age)} seconds ago. "
                   "Hardware status is queried separately from Blynk Cloud.")
    else:
        st.warning(f'Latest CSV sensor record was {int(age // 60)} minutes ago. '
                   'This indicates data-feed freshness, not the Blynk hardware state.')
else:
    st.warning('No sensor records found. Waiting for the ESP32 → Blynk → CSV pipeline.')

# =====================================================================
# OVERVIEW
# =====================================================================
if page == 'Overview':
    section('WAREHOUSE OVERVIEW', 'Live operational snapshot from the three deployed sensor nodes.')
    labels = (predictions['classification'].astype(str).str.upper()
              if not predictions.empty and 'classification' in predictions else pd.Series(dtype=str))
    anomalies = int(labels.eq('ANOMALY').sum())
    normals = int(labels.eq('NORMAL').sum())
    states = {node: blynk_statuses[node][0] for node in NODES}
    online = sum(v == 'ONLINE' for v in states.values())
    offline = sum(v == 'OFFLINE' for v in states.values())
    unknown = sum(v in ('UNKNOWN', 'NOT CONFIGURED') for v in states.values())
    configured = sum(bool(BLYNK_TOKENS.get(node)) for node in NODES)

    k = st.columns(4)
    k[0].metric('Sensor records', f'{len(raw):,}')
    k[1].metric('Blynk devices online', f'{online}/3', f'{offline} offline · {unknown} unknown')
    k[2].metric('Unique predictions', f'{len(predictions):,}', f'{normals} normal')
    k[3].metric('Anomaly alerts', anomalies, 'Requires review' if anomalies else 'No anomaly events')
    st.caption(f'Blynk API status configured for {configured}/3 devices. CSV timestamps are shown separately '
               'and are not used to override Blynk connection status.')

    st.divider()
    section('LIVE NODE STATUS', 'Hardware connectivity comes from Blynk Cloud. The last CSV reading is shown separately.')
    cols = st.columns(3)
    for i, node in enumerate(NODES):
        s = node_snapshot(node)
        health_pill, health_pulse = blynk_style(s['state'])
        cpill = 'pill-off' if s['cls'] == 'ANOMALY' else ('pill-live' if s['cls'] == 'NORMAL' else 'pill-warn')
        cpulse = 'pulse-off' if s['cls'] == 'ANOMALY' else ('pulse' if s['cls'] == 'NORMAL' else 'pulse-warn')
        bar_colour = CONNECTION_COLOURS.get(s['state'], '#94a3b8')
        temp_txt = fmt(s['temp'], '{:.1f} °C', '— °C')
        hum_txt = fmt(s['hum'], '{:.1f}%')
        mq_txt = fmt(s['mq'], '{:.0f}')
        temp_pct = 0 if s['temp'] is None or pd.isna(s['temp']) else max(0, min(100, float(s['temp']) / 50 * 100))
        hum_pct = 0 if s['hum'] is None or pd.isna(s['hum']) else max(0, min(100, float(s['hum'])))
        with cols[i]:
            st.markdown(
                f'''<div class="node-card" style="--bar:{bar_colour}">
<div class="node-top"><div class="node-title">{node}</div>
<span class="status-pill {health_pill}"><span class="pulse {health_pulse}"></span>BLYNK {s['state']}</span></div>
<div class="node-reading">{temp_txt}</div>
<div class="bar"><i style="width:{temp_pct:.0f}%"></i></div>
<div class="node-detail">Humidity&nbsp; <b>{hum_txt}</b></div>
<div class="bar"><i style="width:{hum_pct:.0f}%"></i></div>
<div class="node-detail">MQ135 raw&nbsp; <b>{mq_txt}</b></div>
<div style="margin-top:13px"><span class="status-pill {cpill}"><span class="pulse {cpulse}"></span>{s['cls']}</span></div>
<div class="node-detail" style="font-size:11px;margin-top:10px">Last CSV reading · {s['seen']}</div>
<div class="node-detail" style="font-size:11px">{s['freshness']} · {s['detail']}</div></div>''',
                unsafe_allow_html=True)

    st.divider()
    section('WAREHOUSE NODE LOCATION MAP',
            'Prototype warehouse (48 × 30 × 11 cm). Marker colour shows Blynk connectivity; hover a node for its latest classification and readings.')
    ctl1, ctl2, ctl3 = st.columns([2, 1, 1])
    with ctl1:
        map_view = st.radio('Map view', ['3D prototype', 'Top-down plan'], horizontal=True, key='map_view')
    with ctl2:
        show_bags = st.checkbox('Simulated grain bags', value=True, key='show_bags')
    with ctl3:
        show_beams = st.checkbox('Node signal beams', value=True, key='show_beams',
                                 disabled=(map_view != '3D prototype'))
    if map_view == '3D prototype':
        plotly_show(build_3d_map(show_bags, show_beams), use_container_width=True,
                        config={'displaylogo': False, 'modeBarButtonsToRemove': ['sendDataToCloud']})
        st.caption('Drag to rotate, scroll to zoom, double-click to reset the camera. '
                   'The front wall is the most transparent so the bays stay visible.')
    else:
        plotly_show(build_2d_map(), use_container_width=True, config={'displayModeBar': False})
        st.caption('Bags shown are virtual (the prototype is empty for now). Coordinates and zone labels are '
                   'set at the top of dashboard/app.py.')
    legend_cols = st.columns(4)
    legend_cols[0].markdown('🟢 **BLYNK ONLINE** · hardware connected')
    legend_cols[1].markdown('🔴 **BLYNK OFFLINE** · hardware disconnected')
    legend_cols[2].markdown('🟠 **UNKNOWN** · API unavailable')
    legend_cols[3].markdown('⚪ **NOT CONFIGURED** · token missing')

    st.divider()
    section('ENVIRONMENTAL TELEMETRY', 'Compare sensor trends across nodes over time.')
    if raw.empty or 'timestamp' not in raw:
        st.info('Sensor history will appear when readings arrive.')
    else:
        a, b = st.columns([1, 2])
        with a:
            metric_label = st.selectbox('Sensor channel', list(SENSORS))
            selected_nodes = st.multiselect('Nodes', NODES, default=NODES)
            hours = st.selectbox('Time window', [1, 3, 6, 12, 24, 72, 168], index=4,
                                 format_func=lambda x: f'Last {x} hours')
        metric, unit = SENSORS[metric_label]
        chart = raw[raw.node_id.isin(selected_nodes) & raw.timestamp.ge(now - pd.Timedelta(hours=hours))
                    ].dropna(subset=['timestamp', metric])
        with b:
            if chart.empty:
                st.info('No readings in the selected time window.')
            else:
                fig = px.line(chart.sort_values('timestamp'), x='timestamp', y=metric, color='node_id',
                              markers=True, title=f'{metric_label} · {unit}')
                fig.update_traces(line=dict(width=2.5), marker=dict(size=5))
                fig.update_yaxes(title=unit)
                plotly_show(plot_style(fig, 390), use_container_width=True)

    st.divider()
    section('ALERT SNAPSHOT')
    if events.empty:
        st.markdown('<div class="success-card">✓ No anomaly events recorded. This is not proof of fungal absence.</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="alert-card">🚨 <b>{len(events)} anomaly event(s)</b> recorded. Review the Anomaly Center.</div>',
                    unsafe_allow_html=True)
        st.dataframe(events.sort_values('timestamp', ascending=False).head(5), use_container_width=True, hide_index=True)

# =====================================================================
# LIVE SENSORS
# =====================================================================
elif page == 'Live Sensors':
    section('LIVE SENSOR EXPLORER', 'Inspect node-level readings and compare environmental changes.')
    if raw.empty:
        st.info('No sensor data is available.')
    else:
        a, b, c = st.columns(3)
        with a:
            nodes = st.multiselect('Select nodes', NODES, default=NODES)
        with b:
            metric_label = st.selectbox('Sensor channel', list(SENSORS))
        with c:
            hours = st.selectbox('History window', [1, 3, 6, 12, 24, 72, 168], index=4,
                                 format_func=lambda x: f'{x} hours')
        metric, unit = SENSORS[metric_label]
        view = raw[raw.node_id.isin(nodes) & raw.timestamp.ge(now - pd.Timedelta(hours=hours))
                   ].dropna(subset=['timestamp', metric]).sort_values('timestamp')
        if view.empty:
            st.info('No readings match the selected filters.')
        else:
            fig = px.line(view, x='timestamp', y=metric, color='node_id', markers=True, title=f'{metric_label} history')
            fig.update_traces(line=dict(width=2.5))
            fig.update_yaxes(title=unit)
            plotly_show(plot_style(fig, 430), use_container_width=True)
            latest = latest_by_node(view)
            bar = px.bar(latest, x='node_id', y=metric, color='node_id', text_auto='.2f',
                         title=f'Latest {metric_label} by node')
            plotly_show(plot_style(bar, 300), use_container_width=True)
        st.subheader('Latest sensor readings')
        st.dataframe(raw[raw.node_id.isin(nodes)].sort_values('timestamp', ascending=False).head(30),
                     use_container_width=True, hide_index=True)
        st.download_button('⬇ Export selected sensor history', csv_bytes(view), 'grainguard_sensor_history.csv', 'text/csv')

# =====================================================================
# ANOMALY CENTER
# =====================================================================
elif page == 'Anomaly Center':
    section('ANOMALY CENTER', 'Live classifications generated by the node-wise Isolation Forest models.')
    if predictions.empty:
        st.info('Waiting for predictions from inference/live_engine.py.')
    else:
        labels = (predictions.classification.astype(str).str.upper()
                  if 'classification' in predictions else pd.Series(dtype=str))
        normal = predictions[labels.eq('NORMAL')]
        anomaly = predictions[labels.eq('ANOMALY')]
        a, b, c = st.columns(3)
        a.metric('Total predictions', len(predictions))
        b.metric('Normal', len(normal))
        c.metric('Anomalies', len(anomaly))
        cmap = {'NORMAL': '#35d49a', 'ANOMALY': '#ff657a'}
        left, right = st.columns(2)
        with left:
            dist = (predictions.classification.astype(str).str.upper().value_counts()
                    .rename_axis('Classification').reset_index(name='Count'))
            if not dist.empty:
                fig = px.pie(dist, names='Classification', values='Count', hole=.62, title='Prediction distribution',
                             color='Classification', color_discrete_map=cmap)
                plotly_show(plot_style(fig, 320), use_container_width=True)
        with right:
            counts = (predictions.assign(classification=predictions.classification.astype(str).str.upper())
                      .groupby(['node_id', 'classification']).size().reset_index(name='Count'))
            fig = px.bar(counts, x='node_id', y='Count', color='classification', barmode='group',
                         title='Classifications by node', color_discrete_map=cmap)
            plotly_show(plot_style(fig, 320), use_container_width=True)

        st.subheader('🚨 Anomaly event feed')
        if anomaly.empty:
            st.markdown('<div class="success-card">✓ No anomalies detected in saved prediction history. '
                        'This is not proof of fungal absence.</div>', unsafe_allow_html=True)
        else:
            for _, r in anomaly.sort_values('timestamp', ascending=False).head(15).iterrows():
                t = (r.timestamp.strftime('%d %b %Y · %I:%M:%S %p IST') if pd.notna(r.timestamp) else 'Time unavailable')
                score = r.get('anomaly_score')
                scoretxt = f'{score:.5f}' if pd.notna(score) else 'Not available'
                st.markdown(
                    f'''<div class="alert-card">🚨 <b>{r.get('node_id', 'Unknown')} · ANOMALY</b>
<div class="model-copy">{t}</div>
<div class="model-copy">Temperature: {r.get('temperature')} °C · Humidity: {r.get('humidity')}% · MQ135: {r.get('mq135_raw')}</div>
<div class="model-copy">Isolation Forest decision score: {scoretxt}</div></div>''',
                    unsafe_allow_html=True)
        chosen = st.multiselect('Filter prediction nodes', NODES, default=NODES)
        filtered = predictions[predictions.node_id.isin(chosen)].sort_values('timestamp', ascending=False)
        st.dataframe(filtered, use_container_width=True, hide_index=True)
        st.download_button('⬇ Export prediction history', csv_bytes(filtered), 'grainguard_predictions.csv', 'text/csv')

# =====================================================================
# MODEL PERFORMANCE
# =====================================================================
elif page == 'Model Performance':
    section('MODEL PERFORMANCE & REGISTRY',
            'Model availability, training-domain information and observed live inference activity.')
    grain_ok = ((ROOT / 'models/environmental_risk_xgboost.pkl').exists()
                and (ROOT / 'models/risk_label_encoder.pkl').exists())
    beef_ok = (ROOT / 'models/beef_experiment/best_beef_freshness_model.pkl').exists()
    saved = {n: (ANOMALY_DIR / f'{n.lower()}_isolation_forest.pkl').exists() for n in NODES}
    a, b, c = st.columns(3)
    a.metric('Grain model files', 'Available' if grain_ok else 'Check files')
    b.metric('Beef model file', 'Available' if beef_ok else 'Not found')
    c.metric('Live node models', f'{sum(saved.values())}/3')

    cols = st.columns(3)
    with cols[0]:
        st.markdown(
            f'''<div class="model-box"><div class="model-title">🌾 Grain environmental risk</div>
<div class="model-copy"><b>Algorithm:</b> XGBoost<br><b>Training records:</b> {grain_meta.get('training_records', '—')}<br>
<b>Scenarios:</b> {grain_meta.get('scenario_count', '—')}<br><b>Classes:</b> {', '.join(grain_meta.get('classes', []))}<br>
<b>Features:</b> {len(grain_meta.get('features', []))}</div>
<div class="model-foot">Synthetic grain simulation · Not validated on live warehouse data</div></div>''',
            unsafe_allow_html=True)
    with cols[1]:
        score = beef_meta.get('best_macro_f1')
        scoretxt = f'{score:.4f}' if isinstance(score, (int, float)) else 'Not provided'
        st.markdown(
            f'''<div class="model-box"><div class="model-title">🥩 Beef e-nose freshness</div>
<div class="model-copy"><b>Algorithm:</b> {beef_meta.get('best_model', 'XGBoost')}<br>
<b>Training records:</b> {beef_meta.get('training_records', '—')}<br>
<b>Testing records:</b> {beef_meta.get('testing_records', '—')}<br>
<b>Classes:</b> {', '.join(map(str, beef_meta.get('classes', [])))}<br><b>Best macro F1:</b> {scoretxt}</div>
<div class="model-foot">Public beef dataset · Not a grain classifier</div></div>''',
            unsafe_allow_html=True)
    with cols[2]:
        nnormal = (int(predictions.classification.astype(str).str.upper().eq('NORMAL').sum())
                   if not predictions.empty and 'classification' in predictions else 0)
        st.markdown(
            f'''<div class="model-box"><div class="model-title">📡 Live anomaly detection</div>
<div class="model-copy"><b>Algorithm:</b> Isolation Forest<br><b>Node models saved:</b> {sum(saved.values())}/3<br>
<b>Predictions:</b> {len(predictions)}<br><b>Normal:</b> {nnormal}<br><b>Anomalies:</b> {len(events)}</div>
<div class="model-foot">Node-wise baseline models using real sensor readings</div></div>''',
            unsafe_allow_html=True)

    st.divider()
    st.subheader('Live node model registry')
    rows = []
    for node in NODES:
        meta = load_json(ANOMALY_DIR / f'{node.lower()}_metadata.json')
        rows.append({
            'Node': node,
            'Model file': 'Available' if saved[node] else 'Missing',
            'Baseline records': meta.get('baseline_count', '—'),
            'Features': ', '.join(meta.get('features', [])),
            'Varying features': ', '.join(meta.get('varying_features', [])),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    with st.expander('Grain model metadata'):
        json_block(grain_meta or {'status': 'Metadata unavailable'})
    with st.expander('Beef model metadata'):
        json_block(beef_meta or {'status': 'Metadata unavailable'})
    st.info('The beef macro-F1 belongs to its beef e-nose evaluation dataset, not fungal detection. '
            'The live Isolation Forest has no ground-truth labels here, so accuracy, precision and recall are not calculated.')

# =====================================================================
# DATA & REPORTS
# =====================================================================
elif page == 'Data & Reports':
    section('DATA EXPORT & MONITORING REPORTS',
            'Download raw readings, inference history, anomaly events and a point-in-time summary.')
    t1, t2, t3, t4 = st.tabs(['Sensor CSV', 'Prediction CSV', 'Anomaly CSV', 'Monitoring report'])
    with t1:
        st.metric('Raw sensor records', len(raw))
        st.dataframe(raw.sort_values('timestamp', ascending=False).head(100) if not raw.empty else raw,
                     use_container_width=True, hide_index=True)
        st.download_button('⬇ Download all sensor records', csv_bytes(raw), 'warehouse_sensor_data_export.csv', 'text/csv')
    with t2:
        st.metric('Prediction records', len(predictions))
        st.dataframe(predictions.sort_values('timestamp', ascending=False).head(100) if not predictions.empty else predictions,
                     use_container_width=True, hide_index=True)
        st.download_button('⬇ Download all predictions', csv_bytes(predictions), 'warehouse_live_predictions.csv', 'text/csv')
    with t3:
        st.metric('Anomaly events', len(events))
        st.dataframe(events.sort_values('timestamp', ascending=False) if not events.empty else events,
                     use_container_width=True, hide_index=True)
        st.download_button('⬇ Download anomaly events', csv_bytes(events), 'warehouse_anomaly_events.csv', 'text/csv')
    with t4:
        labels = (predictions.classification.astype(str).str.upper()
                  if not predictions.empty and 'classification' in predictions else pd.Series(dtype=str))
        lines = [
            'GRAINGUARD WAREHOUSE MONITORING REPORT', '=' * 48,
            f'Generated: {now.strftime("%d %B %Y, %I:%M:%S %p IST")}', '',
            f'Raw sensor records: {len(raw)}', f'Prediction records: {len(predictions)}',
            f'Anomaly events: {len(events)}', f'Normal predictions: {int(labels.eq("NORMAL").sum())}',
            f'Anomaly predictions: {int(labels.eq("ANOMALY").sum())}', '',
            'PROTOTYPE LAYOUT',
            f'Warehouse (outer): {WAREHOUSE_LENGTH_CM:g} x {WAREHOUSE_WIDTH_CM:g} x {WAREHOUSE_HEIGHT_CM:g} cm', '',
            'NODE SUMMARY',
        ]
        for node in NODES:
            nr = raw[raw.node_id == node] if not raw.empty and 'node_id' in raw else pd.DataFrame()
            npred = (predictions[predictions.node_id == node]
                     if not predictions.empty and 'node_id' in predictions else pd.DataFrame())
            lr = latest_raw[latest_raw.node_id == node] if not latest_raw.empty else pd.DataFrame()
            status, status_detail, _ = blynk_statuses[node]
            pos = WAREHOUSE_LAYOUT[node]
            if lr.empty:
                vals = 'No readings'
            else:
                r = lr.iloc[0]
                vals = f"Temperature={r.get('temperature')}, Humidity={r.get('humidity')}, MQ135={r.get('mq135_raw')}"
            lines += [
                f'{node}:', f"  Location: {pos['zone']} at ({pos['x']}, {pos['y']}, {pos['z']}) cm",
                f'  Blynk hardware status: {status} ({status_detail})',
                f'  Raw records: {len(nr)}', f'  Predictions: {len(npred)}', f'  Latest readings: {vals}',
            ]
        lines += [
            '', 'MODEL NOTES',
            'Grain XGBoost: synthetic environmental-risk model; real sensor calibration is not established.',
            'Beef XGBoost: public beef e-nose freshness model; not a grain classifier.',
            'Isolation Forest: node-wise environmental sensor anomaly detection.', '',
            'INTERPRETATION',
            'Anomaly classifications identify unusual sensor patterns, not confirmed fungal growth.',
            'No anomaly events does not prove fungal absence.',
        ]
        report = '\n'.join(lines)
        st.text_area('Report preview', report, height=380)
        st.download_button('⬇ Download monitoring report', report.encode('utf-8'),
                           'grainguard_monitoring_report.txt', 'text/plain')

st.divider()
st.caption('GrainGuard · ESP32 + DHT11 + MQ135 · Blynk CSV pipeline · Node-wise Isolation Forest · Auto-refresh every 5 seconds')