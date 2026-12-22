"""
BTC Risk Bands — motor HAR-RV
=============================
Version derivada de XGBit V5.3 tras 12 experimentos de validacion.

QUE CAMBIO Y POR QUE
--------------------
XGBoost fue retirado. Resumen de la evidencia:
  * Direccion: Theil U2 = 1,046 (IC95 [1,025-1,080]) -> PEOR que "manana = hoy",
    con Diebold-Mariano significativo. No hay senal direccional.
  * Sobreajuste: R2 in-sample +0,42 vs out-of-sample -0,08 (brecha 0,50).
  * Volatilidad a 1 dia: HAR-RV gano en QLIKE (0,4978 vs 0,5206).
  * Volatilidad a 8h con n_test=3.000: XGBoost lidero +2,7% pero p=0,31.
    Al triplicar la potencia el p-valor EMPEORO (0,244 -> 0,311): firma de
    fluctuacion muestral, no de efecto real.

Lo que se conserva de la version anterior: bandas conformales normalizadas por
volatilidad (cobertura medida 91,1% a 95% nominal y 68,9% a 68% nominal),
deteccion de regimenes, contexto tecnico descriptivo y track record auditable.

Lo que se elimina: XGBoost, GridSearchCV, RandomizedSearchCV, el clasificador de
probabilidad direccional y su calibracion isotonica (resolucion medida 0,0002,
AUC 0,503: la P no discriminaba), y la cache de modelos.

De ~3.400 lineas a ~900. De 78 ajustes de modelo por clic a un lstsq.
"""
import streamlit as st
import streamlit_authenticator as stauth
import yaml
from yaml.loader import SafeLoader

# ============================================================================
# PAGE CONFIG - Must be first Streamlit command
# ============================================================================
st.set_page_config(
    page_title="BTC Risk Bands | Bitcoin Regime Forecasting",
    page_icon="assets/XGBit_Logo.JPG",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# AUTHENTICATION SYSTEM
# ============================================================================

# Load credentials from secrets (Streamlit Cloud) or local config
try:
    # For Streamlit Cloud - uses st.secrets
    config = {
        'credentials': {
            'usernames': dict(st.secrets.get("credentials", {}).get("usernames", {}))
        },
        'cookie': {
            'name': st.secrets.get("cookie", {}).get("name", "xgbit_auth"),
            'key': st.secrets.get("cookie", {}).get("key", "xgbit_secret_key_2024"),
            'expiry_days': st.secrets.get("cookie", {}).get("expiry_days", 30)
        }
    }
except Exception:
    # Fallback for local development
    config = {
        'credentials': {
            'usernames': {
                'admin': {
                    'name': 'Administrador',
                    'email': 'analytics.hinds@gmail.com',
                    'password': '$2b$12$LQv3c1yqBwEHh4kJYqEZeOQZQZQZQZQZQZQZQZQZQZQZQZQZQZQZQ'  # Placeholder
                }
            }
        },
        'cookie': {
            'name': 'xgbit_auth',
            'key': 'xgbit_secret_key_2024',
            'expiry_days': 30
        }
    }

# Create authenticator
authenticator = stauth.Authenticate(
    config['credentials'],
    config['cookie']['name'],
    config['cookie']['key'],
    config['cookie']['expiry_days']
)

# ============================================================================
# LOGIN PAGE STYLING
# ============================================================================
login_css = """
<style>
    /* Login page background */
    [data-testid="stAppViewContainer"] {
        background-color: #525252;
    }
    
    /* Hide sidebar on login */
    [data-testid="stSidebar"] {
        display: none;
    }
    
    /* Center login container */
    .login-container {
        max-width: 500px;
        margin: 0 auto;
        padding: 40px;
        background-color: #5A5A5A;
        border-radius: 15px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
        text-align: center;
    }
    
    .login-title {
        color: #F5A05A;
        font-size: 48px;
        font-weight: 800;
        margin-bottom: 10px;
    }
    
    .login-subtitle {
        color: #FFFFFF;
        font-size: 22px;
        font-weight: 600;
        margin-bottom: 5px;
    }
    
    .login-description {
        color: #E0E0E0;
        font-size: 14px;
        margin-bottom: 25px;
    }
    
    .login-features {
        color: #B0B0B0;
        font-size: 13px;
        text-align: left;
        margin: 20px 0;
        padding: 15px;
        background-color: #4A4A4A;
        border-radius: 8px;
    }
    
    .login-contact {
        color: #909090;
        font-size: 12px;
        margin-top: 20px;
    }
    
    .login-contact a {
        color: #F5A05A;
    }
    
    .powered-by {
        color: #707070;
        font-size: 11px;
        margin-top: 30px;
    }
</style>
"""

# ============================================================================
# AUTHENTICATION FLOW
# ============================================================================

# First, show the welcome content (logo, info) for non-authenticated users
# We need to check auth status first without rendering the form

# Initialize session state for authentication if not exists
if 'authentication_status' not in st.session_state:
    st.session_state['authentication_status'] = None
if 'name' not in st.session_state:
    st.session_state['name'] = None
if 'username' not in st.session_state:
    st.session_state['username'] = None

# Get current auth status
authentication_status = st.session_state.get('authentication_status', None)

if authentication_status != True:
    # Clear forecast data when not authenticated
    keys_to_clear = ['forecast_generated', 'forecast_data', 'forecast_df', 'forecasts', 
                     'regime_perf_data', 'walk_forward_computed', 'num_regimes',
                     'metrics', 'hist', 'hist_regime', 'breakpoints', 'regime_stats',
                     'regime_info', 'messages']
    for key in keys_to_clear:
        if key in st.session_state:
            del st.session_state[key]
    # Not authenticated - show welcome page with login
    st.markdown(login_css, unsafe_allow_html=True)
    
    # Logo centered at TOP
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        try:
            import base64
            with open("assets/XGBit_Logo.JPG", "rb") as f:
                logo_data = base64.b64encode(f.read()).decode()
            st.markdown(f"<div style='text-align: center;'><img src='data:image/jpeg;base64,{logo_data}' width='200' style='border-radius: 15px;'></div>", unsafe_allow_html=True)
        except: 
            pass
    
    st.markdown("<h1 style='text-align: center; color: #F5A05A; font-size: 48px; margin-bottom: 5px;'>XGBit</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #FFFFFF; font-size: 22px; margin-bottom: 20px;'>Bitcoin Regime-Aware Forecasting Platform</p>", unsafe_allow_html=True)
    
    # Features box
    st.markdown("""
    <div style='max-width: 450px; margin: 0 auto; padding: 25px; background-color: #4A4A4A; border-radius: 10px; text-align: left;'>
        <p style='color: #E0E0E0; font-size: 18px; margin: 10px 0;'>📐 Bandas de riesgo con cobertura empírica medida</p>
        <p style='color: #E0E0E0; font-size: 18px; margin: 10px 0;'>📊 Motor HAR-RV — cuatro parámetros, sin machine learning</p>
        <p style='color: #E0E0E0; font-size: 18px; margin: 10px 0;'>🔍 Detección de regímenes y contexto técnico descriptivo</p>
        <p style='color: #E0E0E0; font-size: 18px; margin: 10px 0;'>🩺 Track record auditable, sellado con commits diarios</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<p style='text-align: center; color: #F5A05A; font-size: 16px; margin-top: 30px;'>🔐 Private Access</p>", unsafe_allow_html=True)
    
    # Login form at BOTTOM (centered)
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        name, authentication_status, username = authenticator.login('main')
    
    # Show error if login failed
    if authentication_status == False:
        st.error('❌ Incorrect username or password')
    
    # Contact info
    st.markdown("""
    <div style='text-align: center; margin-top: 20px;'>
        <p style='color: #909090; font-size: 18px;'>
            Don't have an account? Contact: <a href='https://docs.google.com/forms/d/e/1FAIpQLSdXaPtX28px7kXow-JcQhTOqqzuhkgovLhyIvTORzXoYMTE_g/viewform' target='_blank' style='color: #F5A05A;'>Solicitar acceso</a>
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Reset Session button (for cookie/session issues)
    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🔄 Reset Session", help="Use if login form doesn't appear or you experience issues", use_container_width=True):
            # Clear all session state
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            # Clear cookies by resetting auth status
            st.session_state['authentication_status'] = None
            st.session_state['name'] = None
            st.session_state['username'] = None
            st.rerun()
    
    # Footer
    st.markdown("""
    <div style='text-align: center; margin-top: 30px;'>
        <p style='color: #909090; font-size: 18px;'>Powered by Hinds Analytics</p>
        <p style='color: #808080; font-size: 18px; margin-top: 20px;'>
            © 2026 H&A DataLab Solutions SPA (RUT: 77.905.218-4).<br>
            All rights reserved. Developed by Hinds-Analytics.com.<br>
            Copying or use without permission is prohibited.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.stop()

# User is authenticated - get name
name = st.session_state.get('name', 'User')
username = st.session_state.get('username', '')

# ============================================================================
# USER IS AUTHENTICATED - SHOW MAIN APP
# ============================================================================

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta, timezone
import sys
import os

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import time
import requests
import ruptures as rpt
from scipy.optimize import nnls

try:
    import alerts as ALERTAS
except Exception:
    ALERTAS = None
import warnings
warnings.filterwarnings('ignore')

# Sin xgboost, sin scikit-learn, sin arch: el motor HAR-RV solo necesita
# numpy/pandas. Menos dependencias = menos superficie de fallo en el deploy
# y arranque mucho mas rapido en Streamlit Cloud.

# ============================================================================
# CHART COLORS - Consistent across all charts
# ============================================================================
# Sobre el fondo negro mate el morado oscuro original (#4A3A6B) quedaba
# practicamente invisible. Este lila claro conserva la identidad de la
# paleta con contraste suficiente.
COLOR_ACTUAL = '#B9A7E0'      # Lila claro para precio historico/real
COLOR_FORECAST = '#F5C9A8'    # Salmon/Peach for forecast (Hinds Analytics logo)
COLOR_CI_BOOTSTRAP = 'rgba(80, 200, 120, 0.9)'   # Green for Bootstrap CI
COLOR_CI_GARCH = 'rgba(245, 160, 90, 0.9)'       # Orange for GARCH CI
COLOR_CI_FILL = 'rgba(80, 200, 120, 0.2)'        # Light green fill
COLOR_SALMON = '#F5C9A8'      # Salmon/Peach (Hinds Analytics logo)

# ============================================================================
# REGIME CONFIGURATION - Minimum data requirements
# ============================================================================
# ============================================================================
# CUSTOM CSS (identico a la version XGBoost: misma identidad visual)
# ============================================================================
st.markdown("""
<style>
    /* Main metrics cards */
    div[data-testid="metric-container"] {
        background-color: #5A5A5A;
        border: 1px solid #707070;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.3);
    }
    
    div[data-testid="metric-container"] > label {
        color: #E0E0E0 !important;
        font-size: 14px;
    }
    
    div[data-testid="metric-container"] > div {
        color: #FFFFFF !important;
        font-size: 24px;
    }
    
    h1, h2, h3 { color: #FFFFFF !important; }
    
    .stTabs [data-baseweb="tab-list"] { gap: 14px; }
    
    .stTabs [data-baseweb="tab"] {
        background-color: #5A5A5A;
        border-radius: 6px;
        padding: 14px 34px;          /* mas aire: los titulos no rozan el borde */
        color: #E0E0E0;
        font-size: 16px !important;
        font-weight: 600;
        letter-spacing: .2px;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #F5A05A !important;
        color: #FFFFFF !important;
    }
    
    /* Larger subheaders in tabs */
    .stTabs h3 {
        font-size: 24px !important;
    }
    
    section[data-testid="stSidebar"] {
        background-color: #525252;
    }
    
    .stAlert {
        background-color: #5A5A5A;
        border: 1px solid #707070;
        color: #FFFFFF;
    }
    
    .main-header {
        padding: 10px 0;
        margin-bottom: 10px;
    }
    
    /* AI Assistant column styling */
    .ai-assistant-box {
        background-color: #5A5A5A;
        padding: 15px;
        border-radius: 8px;
        border: 1px solid #707070;
        height: 100%;
    }
    
    .chat-message {
        background-color: #656565;
        padding: 10px;
        border-radius: 6px;
        margin: 8px 0;
    }
    
    /* Purple tooltips - ONLY for (?) help icons - Hinds Analytics purple */
    div[data-baseweb="tooltip"] > div {
        background-color: #8B7BB5 !important;
        color: #FFFFFF !important;
    }
    
    /* Data source info */
    .data-source-info {
        background-color: #3A3A3A;
        padding: 10px;
        border-radius: 6px;
        font-size: 12px;
        margin-top: 10px;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_utc_today():
    """Get current date in UTC timezone."""
    return datetime.now(timezone.utc).date()

#def get_utc_midnight_timestamp():
#    """Get timestamp for 00:00 UTC today."""
#    utc_now = datetime.now(timezone.utc)
#    utc_midnight = utc_now.replace(hour=0, minute=0, second=0, microsecond=0)
#    return int(utc_midnight.timestamp())
def get_utc_midnight_timestamp():
    """Get timestamp for 00:00 UTC yesterday (last closed candle)."""
    utc_now = datetime.now(timezone.utc)
    utc_yesterday_midnight = utc_now.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)
    return int(utc_yesterday_midnight.timestamp())

def calculate_adaptive_split(n_samples):
    """
    Calculate train/validation split based on dataset size.
    
    Adaptive approach from Validation Tool V2:
    - Small datasets (<100 samples): 80/20 split (more training to reduce overfitting)
    - Medium datasets (100-200 samples): 75/25 split
    - Large datasets (>200 samples): 70/30 split (more validation for better evaluation)
    
    Returns:
        tuple: (train_size, val_size, train_pct, category)
    """
    MIN_TRAIN = 30   # Absolute minimum for training
    MIN_VAL = 14     # Absolute minimum for validation (2 weeks)
    
    if n_samples < 100:
        train_pct = 0.80
        category = 'Small (<100)'
    elif n_samples < 200:
        train_pct = 0.75
        category = 'Medium (100-200)'
    else:
        train_pct = 0.70
        category = 'Large (>200)'
    
    train_size = int(n_samples * train_pct)
    val_size = n_samples - train_size
    
    # Ensure minimum sizes
    if train_size < MIN_TRAIN:
        train_size = MIN_TRAIN
        val_size = n_samples - train_size
    
    if val_size < MIN_VAL:
        val_size = MIN_VAL
        train_size = n_samples - val_size
    
    return train_size, val_size, train_pct, category

# ---------------------------------------------------------------------------
# FRECUENCIA DE BARRA (v1.7). Se parametriza para poder comparar 1d y 4h en
# paralelo. Los componentes del HAR estan definidos en DIAS (1/5/22) y hay que
# traducirlos a barras: a 4h, "un mes" son 132 barras, no 22.
# ---------------------------------------------------------------------------
def ejes_tiempo(n_barras=None):
    """Eje temporal con la granularidad de la BARRA, como en una plataforma.

    Regla: una marca por barra siempre que quepan; si no caben, el menor
    multiplo de la barra que deje un numero legible de marcas. Nunca se deja
    elegir a Plotly, que colocaba las marcas en fronteras "redondas" (00:00) y
    en H4 todas las etiquetas mostraban la misma hora.

    El paso es SIEMPRE un multiplo entero del intervalo de barra, de modo que
    cada marca cae sobre una barra real y no entre dos.
    """
    b = bar_actual()
    n = max(int(n_barras or 40), 5)
    horas_barra = 24 if b == '1d' else int(b.replace('h', ''))

    # Cuantas marcas caben sin solaparse: las etiquetas intradiarias son mas
    # anchas (llevan hora), asi que admiten menos.
    # Se admiten muchas marcas para poder etiquetar CADA barra cuando la
    # ventana es corta; el angulo de -45 evita que se solapen.
    max_marcas = 30                       # misma granularidad en todas las barras
    pasos = max(1, -(-n // max_marcas))          # division hacia arriba
    marcas = -(-n // pasos)

    base = dict(tickformat='%d %b' if b == '1d' else '%d %b<br>%H:%M',
                dtick=pasos * horas_barra * 3600000,
                ticks='outside', ticklen=5, tickcolor='#5A5A5A',
                showline=True, linecolor='#3A3A3A',
                tickangle=0 if marcas <= 8 else -45,
                tickfont=dict(size=9 if marcas > 18 else (10 if marcas > 8 else 11)))
    return base


# Fondo negro mate para el area de datos, como en las plataformas de trading:
# el gris claro anterior restaba contraste a las bandas y a los caminos tenues.
FONDO_GRAFICO = '#131313'
REJILLA = '#262626'


def estilo_grafico(alto=460, y_titulo='Precio (USD)', y_formato='$,.0f'):
    """Layout comun a todos los graficos: fondo mate, rejilla discreta,
    leyenda debajo del area y margen inferior suficiente para ambas."""
    return dict(
        plot_bgcolor=FONDO_GRAFICO, paper_bgcolor='#3A3A3A',
        font=dict(color='#E8E8E8'), hovermode='x unified', height=alto,
        margin=dict(l=64, r=24, t=30, b=120),
        yaxis=dict(title=y_titulo, tickformat=y_formato, showgrid=True,
                   gridcolor=REJILLA, zeroline=False,
                   showline=True, linecolor='#3A3A3A'),
        legend=LEYENDA_ABAJO,
    )


LEYENDA_ABAJO = dict(orientation='h', yanchor='top', y=-0.22,
                     xanchor='center', x=0.5,
                     bgcolor='rgba(90,90,90,0.65)', bordercolor='#707070',
                     borderwidth=1, font=dict(size=11))

# La frecuencia la elige el usuario en el sidebar, como en una plataforma de
# trading. Todo lo que depende de ella se deriva mediante funciones y no como
# constantes de modulo, porque el valor puede cambiar entre reruns.
BARRAS = {
    '1d': {'bpd': 1,  'etq': 'D1', 'nombre': 'Diario'},
    '8h': {'bpd': 3,  'etq': 'H8', 'nombre': '8 horas'},
    '4h': {'bpd': 6,  'etq': 'H4', 'nombre': '4 horas'},
}
BAR_DEFECTO = os.environ.get('BAR_INTERVAL', '1d')

# Marcador visible en el sidebar: permite confirmar de un vistazo que el
# despliegue corresponde al archivo entregado, sin abrir el codigo.
APP_VERSION = 'v4.3'


def bar_actual():
    return st.session_state.get('bar', BAR_DEFECTO)


def bpd():
    """Barras por dia de la frecuencia activa."""
    return BARRAS.get(bar_actual(), BARRAS['1d'])['bpd']


def sufijo():
    b = bar_actual()
    return '' if b == '1d' else f'_{b}'


def har_ventanas():
    """Componentes semanal y mensual del HAR, EN BARRAS.

    Corsi los define en dias (1/5/22). A barra intradiaria hay que traducirlos:
    a 4h, 'un mes' son 132 barras. Dejarlos en 22 convertiria el componente
    mensual en uno de 3,7 dias.
    """
    k = bpd()
    return 5 * k, 22 * k


def archivo_cache():
    return f'btc_ohlcv_cache{sufijo()}.csv'


def a_bool(serie):
    """Convierte la columna de aciertos a booleano de verdad.

    'dentro_banda_95' arrastra DOS codificaciones: 1.0/0.0, que escribian las
    versiones hasta la 4.1, y True/False, que escribe la 4.2. Al releer el CSV
    pandas entrega la columna mezclada como TEXTO, y en Python bool('False') es
    True: cualquier cadena no vacia lo es. Con .astype(bool) toda violacion
    contaba como acierto y la cobertura salia 100%, que fue justo lo que mostro
    la app el 10-dic sobre 585 observaciones. Nunca usar .astype(bool) aqui.
    """
    return (serie.astype(str).str.strip().str.lower()
            .map({'true': True, '1.0': True, '1': True, 'si': True,
                  'false': False, '0.0': False, '0': False, 'no': False}))


def archivo_health_log():
    return f'monitoring/health_log{sufijo()}.csv'


# Compatibilidad con el codigo existente (se resuelven en cada rerun)
BAR = BAR_DEFECTO
_BPD = BARRAS[BAR_DEFECTO]['bpd']
HAR_W, HAR_M = 5 * _BPD, 22 * _BPD
HEALTH_LOG_FILE = f'monitoring/health_log{"" if BAR_DEFECTO == "1d" else "_" + BAR_DEFECTO}.csv'

PRICE_CACHE_FILE = f"btc_ohlcv_cache{'' if BAR_DEFECTO == '1d' else '_' + BAR_DEFECTO}.csv"


def _get_cc_api_key():
    """Key SOLO desde secrets/env/cc_key.txt (gitignored). Nunca hardcodeada."""
    try:
        key = st.secrets.get("cryptocompare", {}).get("api_key", "")
        if key:
            return key
    except Exception:
        pass
    key = os.environ.get("CRYPTOCOMPARE_API_KEY", "")
    if key:
        return key
    try:
        if os.path.exists("cc_key.txt"):
            with open("cc_key.txt") as f:
                return f.read().strip()
    except Exception:
        pass
    return ""


def _resample_ohlc(hist, horas):
    """Agrega velas horarias a 4h u 8h. Alineado a 00:00 UTC, como los exchanges."""
    r = hist.resample(f'{horas}h', label='left', closed='left').agg(
        {'close': 'last', 'high': 'max', 'low': 'min'})
    return r.dropna()


@st.cache_data(ttl=1800, show_spinner=False)
def _fetch_cc_horario(toTs_param, paginas=10):
    """Descarga velas HORARIAS de CryptoCompare, cacheadas 30 minutos.

    Es la pieza clave para que convivan varias temporalidades: 4h y 8h se
    construyen agregando ESTA MISMA serie, asi que cambiar de temporalidad no
    dispara una segunda descarga. Antes cada cambio lanzaba 10 peticiones
    nuevas y el proveedor cortaba por limite de peticiones — por eso 4h
    funcionaba y 8h fallaba justo despues.

    Devuelve (df_horario, lista_de_fallos). No lanza excepcion si obtiene algo:
    quien llama decide si lo obtenido alcanza.
    """
    api_key = _get_cc_api_key()
    headers = {"authorization": f"Apikey {api_key}"} if api_key else {}
    url = "https://min-api.cryptocompare.com/data/v2/histohour"

    marcos, to_ts, fallos = [], toTs_param, []
    for _pag in range(paginas):
        exito = False
        for intento in range(2):                 # un reintento con espera
            try:
                p = {"fsym": "BTC", "tsym": "USD", "limit": 2000}
                if to_ts:
                    p["toTs"] = int(to_ts)
                r = requests.get(url, params=p, headers=headers, timeout=30)
                r.raise_for_status()
                data = r.json()
                if data.get("Response") != "Success":
                    raise RuntimeError(data.get('Message', 'sin detalle'))
                bloque = pd.DataFrame(data["Data"]["Data"])
                if bloque.empty:
                    exito = True
                    to_ts = None
                    break
                marcos.append(bloque)
                to_ts = int(bloque['time'].min()) - 1
                exito = True
                break
            except Exception as _e:
                if intento == 0:
                    time.sleep(1.5)              # respiro ante limite de peticiones
                else:
                    # El TEXTO del error, no solo su tipo: sin el es imposible
                    # distinguir un limite de peticiones de un parametro invalido.
                    fallos.append(f'p{_pag}: {type(_e).__name__}: {str(_e)[:120]}')
        if not exito or to_ts is None:
            break
        time.sleep(0.25)

    if not marcos:
        return pd.DataFrame(), fallos

    h = pd.concat(marcos, ignore_index=True)
    h['timestamp'] = pd.to_datetime(h['time'], unit='s')
    h = h[['timestamp', 'close', 'high', 'low']].set_index('timestamp')
    h = h[~h.index.duplicated(keep='last')].sort_index()
    h = h[(h[['close', 'high', 'low']] > 0).all(axis=1)].astype(float)
    return h, fallos


def _fetch_cryptocompare(toTs_param, bar='1d'):
    """OHLC desde CryptoCompare.

    Diario: endpoint /histoday, directo.
    Intradia: se reutiliza la serie horaria cacheada y se agrega aqui, en vez de
    usar el parametro `aggregate` de la API (fallaba de forma intermitente) o de
    descargar por separado para cada temporalidad (agotaba el limite).
    """
    if bar == '1d':
        api_key = _get_cc_api_key()
        headers = {"authorization": f"Apikey {api_key}"} if api_key else {}
        r = requests.get("https://min-api.cryptocompare.com/data/v2/histoday",
                         params={"fsym": "BTC", "tsym": "USD", "limit": 2000,
                                 "toTs": toTs_param},
                         headers=headers, timeout=30)
        r.raise_for_status()
        data = r.json()
        if data.get("Response") != "Success":
            raise RuntimeError(f"CryptoCompare: {data.get('Message', 'sin detalle')}")
        d = pd.DataFrame(data["Data"]["Data"])
        d['timestamp'] = pd.to_datetime(d['time'], unit='s')
        d = d[['timestamp', 'close', 'high', 'low']].set_index('timestamp')
        d = d[(d[['close', 'high', 'low']] > 0).all(axis=1)]
        if len(d) < 100:
            raise RuntimeError(f"CryptoCompare solo devolvio {len(d)} velas diarias")
        return d.astype(float)

    horario, fallos = _fetch_cc_horario(toTs_param)
    if not len(horario):
        raise RuntimeError(
            f"CryptoCompare no devolvio velas horarias. Fallos: "
            f"{'; '.join(fallos) or 'respuesta vacia sin error'}")
    st.session_state['diag_horario'] = {
        'horas': len(horario), 'dias': (horario.index[-1] - horario.index[0]).days,
        'fallos': fallos}

    horas = int(bar.replace('h', ''))
    hist = horario.resample(f'{horas}h', label='left', closed='left').agg(
        {'close': 'last', 'high': 'max', 'low': 'min'}).dropna()

    # El minimo debe escalar con las necesidades del MODELO, no ser un numero
    # fijo. El HAR necesita una ventana mensual de 22*bpd barras; se exige el
    # triple para poder estimar. Un umbral fijo penalizaba a 8h, que tiene la
    # mitad de barras que 4h para las mismas horas descargadas.
    # SIN TOPE: acotarlo a un maximo rompia la proporcionalidad y hacia que 8h
    # fallara mientras 4h pasaba con los mismos datos. Como tanto las barras
    # disponibles como la ventana mensual del HAR escalan con bpd, exigir un
    # multiplo de HAR_M hace que ambas temporalidades pasen o fallen juntas.
    _minimo_modelo = 2 * 22 * BARRAS[bar]['bpd']          # 4h -> 264, 8h -> 132
    if len(hist) < _minimo_modelo:
        raise RuntimeError(
            f"Solo {len(hist)} velas de {bar} tras agregar {len(horario)} horarias "
            f"(minimo {_minimo_modelo}). Fallos de descarga: "
            f"{'; '.join(fallos) or 'ninguno'}")
    if len(hist) < 300:
        st.warning(
            f"⚠️ Solo se obtuvieron {len(hist)} velas de {bar} (se esperaban 300+). "
            "La ventana de entrenamiento será más corta y la cobertura de las bandas "
            "puede degradarse. Reintenta en unos minutos: suele deberse al límite de "
            "peticiones del proveedor.")
    return hist


def _fetch_kraken(bar='1d'):
    """Respaldo que funciona desde EE.UU. y no exige API key.

    CLAVE: Kraken solo admite ciertos intervalos (1, 5, 15, 30, 60, 240, 1440,
    10080, 21600 minutos). **NO existe el de 480** — pedir 8h devolvia
    'EGeneral:Invalid arguments'. Por eso 4h funcionaba (240 es valido) y 8h no.
    La solucion es pedir el mayor intervalo valido que DIVIDA al deseado y
    agregar aqui: para 8h se piden velas de 4h y se combinan de dos en dos.

    Devuelve hasta 720 velas: a 4h son ~120 dias, suficiente para estimar
    aunque no para la ventana completa de 750.
    """
    VALIDOS = {1: 1, 5: 5, 15: 15, 30: 30, 60: 60, 240: 240, 1440: 1440}

    if bar == '1d':
        pedir, agregar = 1440, None
    else:
        horas = int(bar.replace('h', ''))
        minutos = horas * 60
        if minutos in VALIDOS:
            pedir, agregar = minutos, None
        else:
            # mayor intervalo valido que divida exactamente al pedido
            divisores = [v for v in VALIDOS if minutos % v == 0 and v < minutos]
            if not divisores:
                raise RuntimeError(f'Kraken no admite ni divide el intervalo {bar}')
            pedir, agregar = max(divisores), horas

    r = requests.get('https://api.kraken.com/0/public/OHLC',
                     params={'pair': 'XBTUSD', 'interval': pedir}, timeout=25)
    r.raise_for_status()
    j = r.json()
    if j.get('error'):
        raise RuntimeError(f"Kraken (interval={pedir}): {j['error']}")
    clave = [k for k in j['result'] if k != 'last'][0]
    d = pd.DataFrame(j['result'][clave],
                     columns=['t', 'open', 'high', 'low', 'close', 'vwap', 'vol', 'n'])
    d['timestamp'] = pd.to_datetime(d['t'], unit='s')
    d = d.set_index('timestamp')[['close', 'high', 'low']].astype(float)
    d = d[~d.index.duplicated(keep='last')].sort_index()

    if agregar:
        d = d.resample(f'{agregar}h', label='left', closed='left').agg(
            {'close': 'last', 'high': 'max', 'low': 'min'}).dropna()

    if len(d) < 100:
        raise RuntimeError(f'Kraken devolvio solo {len(d)} velas de {bar}')
    return d


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_btc_data(toTs_param, bar_key='1d'):
    """BTC OHLC — jerarquia V5: CryptoCompare -> Binance klines -> cache local.

    Solo velas CERRADAS (hasta ayer UTC). Cacheado por dia UTC (ttl=24h).
    Devuelve (hist, source) para mostrar en la UI que fuente respondio.
    """
    hist, source, errors = None, None, []
    _bar = bar_actual()

    # ------------------------------------------------------------------
    # CACHE ACUMULATIVO (v4.0). El archivo del repo aporta la HISTORIA; las
    # APIs solo las velas recientes. Antes cada carga bajaba la ventana
    # completa, lo que agoto la cuota mensual de CryptoCompare (100 llamadas
    # en el plan gratuito; el contador llego a 238). Con la fusion, la
    # historia se acumula y el consumo baja a una peticion por carga.
    # ------------------------------------------------------------------
    _cache = None
    try:
        if os.path.exists(archivo_cache()):
            _c = pd.read_csv(archivo_cache(), parse_dates=[0], index_col=0)
            for _col in ('high', 'low'):
                if _col not in _c.columns:
                    _c[_col] = _c['close']
            _cache = _c[['close', 'high', 'low']].astype(float)
            _cache = _cache[(_cache > 0).all(axis=1)]
    except Exception:
        _cache = None
    # Jerarquia: CryptoCompare (unica fiable desde EE.UU.) -> Binance (bloquea
    # IPs de EE.UU., pero funciona en local) -> Kraken -> cache.
    # Orden por COSTE y disponibilidad: Kraken es gratuito y sin limite
    # practico; CryptoCompare tiene cuota mensual escasa; Binance bloquea las
    # IPs de EE.UU., donde corre Streamlit Cloud.
    try:
        hist = _fetch_kraken(_bar)
        source = f"Kraken ({_bar})"
    except Exception as e:
        errors.append(f"Kraken: {type(e).__name__}: {str(e)[:120]}")
        try:
            hist = _fetch_cryptocompare(toTs_param, _bar)
            source = f"CryptoCompare ({_bar})"
        except Exception as e2:
            errors.append(f"CryptoCompare: {type(e2).__name__}: {str(e2)[:160]}")
            try:
                hist = _fetch_binance_klines("BTCUSDT")
                source = f"Binance klines ({_bar})"
            except Exception as e3:
                errors.append(f"Binance: {type(e3).__name__}")
            if hist is None and os.path.exists(archivo_cache()):
                cached = pd.read_csv(archivo_cache(), parse_dates=[0], index_col=0)
                cols = [c for c in ['close', 'high', 'low'] if c in cached.columns]
                hist = cached[cols].astype(float)
                if 'high' not in hist.columns:
                    hist['high'] = hist['close']
                if 'low' not in hist.columns:
                    hist['low'] = hist['close']
                source = f"cache local ({archivo_cache()})"
            elif hist is None:
                pass

    if hist is None or len(hist) == 0:
        raise RuntimeError(
            f"Sin datos de precio para barra {_bar}: fallaron todas las fuentes "
            f"({'; '.join(errors)}) y no hay cache local. "
            "\n\nCausas habituales: (1) CryptoCompare agoto su limite gratuito -> "
            "consigue una API key gratis en cryptocompare.com y cargala como "
            "CRYPTOCOMPARE_API_KEY en los Secrets de Streamlit; (2) Binance bloquea "
            "IPs de EE.UU., donde corre Streamlit Cloud; (3) Kraken solo cubre ~120 dias."
        )

    hist = hist.sort_index()
    if source in ("CryptoCompare", "Binance (klines)"):
        try:
            hist.to_csv(archivo_cache())
        except Exception:
            pass

    # FUSION: la union conserva historia que la API ya no entrega (Kraken solo
    # devuelve 720 velas) y a la vez incorpora lo recien descargado.
    if hist is not None and _cache is not None and len(_cache):
        _antes = len(hist)
        hist = pd.concat([_cache, hist])
        hist = hist[~hist.index.duplicated(keep='last')].sort_index()
        if len(hist) > _antes:
            source = f"{source} + cache"
    elif hist is None and _cache is not None and len(_cache):
        hist, source = _cache, f"cache local ({len(_cache)} velas)"

    if hist is not None:
        try:
            hist.to_csv(archivo_cache())      # se guarda ya fusionado
        except Exception:
            pass

    # Solo barras CERRADAS: se descarta la barra en curso, sea de 24h o de 4h.
    _ahora = pd.Timestamp(datetime.now(timezone.utc)).tz_localize(None)
    _bar = bar_actual()
    if _bar == '1d':
        _corte = pd.Timestamp(_ahora.date())
    else:
        _corte = _ahora.floor(f"{int(_bar.replace('h',''))}h")
    hist = hist[hist.index < _corte]
    return hist.tail(1000 if _bar == '1d' else 6000), source

def conditional_sigma(vol_series):
    """Volatilidad condicional saneada: sin ceros ni valores absurdamente bajos.

    Dividir por una sigma cercana a cero dispararia la banda; el piso en el
    percentil 10 acota ese riesgo sin aplanar la senal de volatilidad."""
    s = np.asarray(vol_series, dtype=float)
    finite = s[np.isfinite(s) & (s > 0)]
    if len(finite) == 0:
        return np.ones_like(s)
    floor = max(np.quantile(finite, VOL_FLOOR_Q), 1e-6)
    s = np.where(np.isfinite(s), s, np.median(finite))
    return np.maximum(s, floor)


def normalized_conformal_quantiles(residuals, sigmas, levels=(0.025, 0.975)):
    """Cuantiles de los residuos NORMALIZADOS por volatilidad (z = e/sigma).

    Devuelve cuantiles en unidades de sigma: para obtener la banda de un dia
    concreto se multiplican por la sigma de ESE dia. Asi la banda se adapta al
    regimen en vez de aplicar un ancho fijo a todos los dias."""
    z = np.asarray(residuals, dtype=float) / conditional_sigma(sigmas)
    z = z[np.isfinite(z)]
    if len(z) < 10:
        return None
    return tuple(float(q) for q in np.quantile(z, levels))



# ============================================================================
# MOTOR HAR-RV — el corazon de esta version
# ----------------------------------------------------------------------------
# Reemplaza a XGBoost tras 12 experimentos: a barra diaria, HAR-RV gano en QLIKE
# (0,4978 vs 0,5206) y con potencia aumentada (n_test=3.000 a 8h) la ventaja de
# XGBoost no fue significativa (p=0,31). Cuatro parametros, sin hiperparametros
# que ajustar, sin GridSearch, sin sobreajuste posible.
#
#   RV_{t+1} = c + b_d*RV_t + b_w*RV_semana + b_m*RV_mes
#
# Corsi (2009). Captura el hecho estilizado central: la volatilidad se agrupa y
# tiene memoria larga, con operadores de horizontes distintos superpuestos.
# ============================================================================
EPS = 1e-8


def parkinson_rv(hist):
    """Volatilidad diaria por rango alto-bajo (Parkinson 1980).

    Mucho mas eficiente que |retorno|: usa el recorrido intradia completo en vez
    de solo el cierre. Medido sobre BTC real, su ruido relativo es ~0,53 frente
    a ~0,89 del retorno absoluto.
    """
    hl = np.log(hist['high'] / hist['low'])
    return np.sqrt(hl ** 2 / (4 * np.log(2)))


def build_har_dataset(hist):
    """Componentes diario / semanal / mensual de volatilidad realizada.

    Todo lleva shift(1): la fila del dia t solo contiene informacion hasta t-1.
    Es la misma disciplina que corrigio el leakage de la version anterior.
    """
    d = pd.DataFrame(index=hist.index)
    d['ret'] = np.log(hist['close']).diff()
    d['rv'] = parkinson_rv(hist)
    d['rv_d'] = d['rv'].shift(1)
    _w, _m = har_ventanas()
    d['rv_w'] = d['rv'].rolling(_w).mean().shift(1)
    d['rv_m'] = d['rv'].rolling(_m).mean().shift(1)
    d['y'] = d['rv']                      # objetivo: la RV del propio dia t
    return d.dropna()


def fit_har(d_train):
    """Ajuste con coeficientes NO NEGATIVOS (v1.6).

    Sin la restriccion, la colinealidad entre componentes producia un coeficiente
    diario NEGATIVO en produccion (b_d = -0,078): el modelo restaba la volatilidad
    de ayer justo cuando mas deberia pesar, y la banda tardaba semanas en
    reaccionar a un shock.
    """
    A = np.c_[np.ones(len(d_train)), d_train[['rv_d', 'rv_w', 'rv_m']].values]
    y = d_train['y'].values
    try:
        coef, _ = nnls(A, y)
        return coef
    except Exception:
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        return np.maximum(coef, 0.0)


def predict_har(coef, d_rows):
    A = np.c_[np.ones(len(d_rows)), d_rows[['rv_d', 'rv_w', 'rv_m']].values]
    return np.maximum(A @ coef, EPS)




# ---------------------------------------------------------------------------
# PISO DE VOLATILIDAD REACTIVO (v1.6)
# ---------------------------------------------------------------------------
# Problema medido: tras un salto de volatilidad, el HAR tarda semanas en
# absorberlo y la banda se queda corta. En pruebas sobre 8 semillas con shock
# inyectado, la cobertura post-shock caia al 90,1%.
#
# Diagnostico: con volatilidad perfecta ("oraculo") la cobertura llegaba al
# 100%, asi que el fallo era de ESTIMACION de volatilidad, no de deriva ni de
# colas. Un piso EWMA de 10 dias resulto demasiado lento; el de 3 dias reacciona
# a tiempo sin sobrecubrir en calma.
#
#   variante                cobertura shock   cobertura calma
#   HAR solo                     90,1%             91,5%
#   max(HAR, EWMA-10)            94,6%             92,5%
#   max(HAR, EWMA-3)             95,2%             94,0%   <- elegida
#   max(HAR, max RV 3d)          99,0%             96,7%   (sobrecubre)
#
# No predice nada: solo impide que el estimador se quede por debajo de lo que
# el mercado ACABA de mostrar.
def vol_floor_span():
    """3 DIAS de memoria, expresados en barras."""
    return 3 * bpd()


def piso_volatilidad(d, span=None):
    """EWMA corta de la volatilidad realizada, desplazada un paso (sin mirar t)."""
    span = span or vol_floor_span()
    return d['rv'].ewm(span=span).mean().shift(1)


def sigma_con_piso(sigma_har, d, idx=-1, span=None):
    """max(HAR, EWMA corta). Devuelve tambien si el piso estuvo activo."""
    try:
        piso = float(piso_volatilidad(d, span).iloc[idx])
    except Exception:
        return float(sigma_har), False
    if not np.isfinite(piso) or piso <= 0:
        return float(sigma_har), False
    return (float(max(sigma_har, piso)), bool(piso > sigma_har))


def har_forecast_path(coef, d, days):
    """Proyeccion recursiva de la volatilidad a `days` dias.

    En cada paso la RV predicha se anexa a la serie y los tres componentes se
    RECALCULAN desde ella. No se desplazan vectores de features: ese fue el bug
    que corrompia la recursion en la version anterior.
    """
    rv_hist = list(d['rv'].values)
    piso = float(piso_volatilidad(d).iloc[-1]) if len(d) else 0.0
    out = []
    for _ in range(days):
        fila = pd.DataFrame([{
            'rv_d': rv_hist[-1],
            'rv_w': float(np.mean(rv_hist[-har_ventanas()[0]:])),
            'rv_m': float(np.mean(rv_hist[-har_ventanas()[1]:])),
        }])
        p = float(predict_har(coef, fila)[0])
        if np.isfinite(piso) and piso > p:
            p = piso          # piso reactivo: solo en el primer paso importa mas
        out.append(p)
        rv_hist.append(p)
        piso = 0.0            # a partir del dia 2 manda la dinamica del HAR
    return np.array(out)


def har_band_paths(coef, d, days, resid_z, last_log_price, drift=0.0,
                   n_simulations=1000, seed=42):
    """Bandas por simulacion, con volatilidad HAR y shocks normalizados.

    Cada camino: retorno_t = drift + z_t * sigma_HAR(t), donde z son residuos
    estandarizados remuestreados de la historia (conserva colas gruesas reales)
    y sigma evoluciona segun la proyeccion HAR. Devuelve piso, techo, mediana y
    una muestra de caminos para graficar.
    """
    rng = np.random.default_rng(seed)
    sig = har_forecast_path(coef, d, days)
    z = rng.choice(np.asarray(resid_z, dtype=float), size=(n_simulations, days))
    ret = drift + z * sig[None, :]
    precios = np.exp(float(last_log_price) + np.cumsum(ret, axis=1))
    n_show = min(60, n_simulations)
    idx = rng.choice(n_simulations, size=n_show, replace=False)
    return (np.percentile(precios, 2.5, axis=0),
            np.percentile(precios, 97.5, axis=0),
            np.median(precios, axis=0),
            precios[idx], sig)


def baselines_vol(d_train, d_test):
    """Baselines obligatorios: persistencia y EWMA (RiskMetrics)."""
    pers = d_test['rv_w'].values
    lam, ew = 0.94, []
    s = float(d_train['rv'].iloc[:22].mean())
    for v in pd.concat([d_train['rv'], d_test['rv']]).values:
        ew.append(s)
        s = float(np.sqrt(lam * s**2 + (1 - lam) * v**2))
    ew = np.array(ew[-len(d_test):])
    return {'persistencia': pers, 'ewma': ew}


def qlike(y, f):
    """Perdida robusta al ruido del proxy; penaliza mas SUBESTIMAR volatilidad,
    que es el error caro cuando la banda es un presupuesto de riesgo."""
    y2, f2 = np.maximum(y, EPS)**2, np.maximum(f, EPS)**2
    return float(np.mean(y2/f2 - np.log(y2/f2) - 1))

# ============================================================================
# HEADER
# ============================================================================
header_col1, header_col2 = st.columns([4, 1])

with header_col1:
    st.markdown("""
    <div style='padding: 0; margin-bottom: 0;'>
        <p style='margin: 0 0 4px 0; font-size: 56px; font-weight: 780; color: #F5A05A;
                  line-height: 1.05;'>XGBit</p>
        <p style='margin: 0 0 14px 0; font-size: 26px; font-weight: 600; color: #F5C9A8;
                  letter-spacing: .5px;'>Volatility Radar App</p>
        <div style='font-size: 18px; line-height: 1.75; color: #E0E0E0;'>
            <p style='margin: 0;'>▸ Anticipa cuánto puede moverse el Bitcoin</p>
            <p style='margin: 0;'>▸ Encuentra los rangos probables y regímenes del mercado</p>
            <p style='margin: 0;'>▸ Determina cuánto arriesgar en cada posición</p>
        </div>
        <p style='margin: 12px 0 0 0; font-size: 15px; color: #BFC7D0;'>
            <em>Powered by Hinds Analytics</em>
        </p>
    </div>
    """, unsafe_allow_html=True)

with header_col2:
    _logo_app = None
    for _p in ("assets/XGBit_Logo.JPG", "assets/XGBit_Logo.jpg", "assets/XGBit_Logo.png"):
        if os.path.exists(_p):
            _logo_app = _p
            break
    if _logo_app:
        st.image(_logo_app, width=180)

# ---------------------------------------------------------------------------
# Narrativa en desplegable: la informacion densa no debe abrumar de entrada,
# pero tiene que estar disponible para quien la busque (patron de la ficha
# tecnica plegable). Sintetiza motor + limitaciones en un solo lugar.
# ---------------------------------------------------------------------------
with st.expander("🎯  Qué mide esta app y por qué puedes confiar en el número", expanded=False):
    st.markdown("""
<div style='background-color: #8B7BB5; padding: 18px 22px; border-radius: 8px;'>

**El precio de mañana no se puede predecir. Cuánto puede moverse, sí.**

Esa distinción es todo el producto. XGBit no adivina hacia dónde va Bitcoin: calcula
**hasta dónde puede llegar** y con qué probabilidad, que es la información que
realmente permite dimensionar una posición y colocar un stop donde no lo barra el ruido.

**El motor: memoria de la volatilidad a tres escalas**

Bajo el capó hay un modelo *heterogéneo de volatilidad realizada*. Parte de un hecho
observable en todos los mercados: la volatilidad se contagia entre operadores de
horizontes distintos. Lo que hizo el intradiario ayer, lo que hizo el swing la semana
pasada y lo que hizo el institucional el último mes dejan huellas diferentes, y las tres
juntas explican la agitación de mañana mejor que cualquiera por separado.

El modelo combina esas tres memorias — **día, semana y mes** — en una estimación de
cuánta energía traerá la sesión siguiente. De ahí sale el ancho de la banda: se estrecha
cuando el mercado se calma y se abre cuando se tensa, sin que nadie mueva una perilla.

**Por qué esta arquitectura y no otra**

Llegamos aquí después de doce experimentos con protocolo anti-sesgo: holdout bloqueado,
detección automática de fuga de información, validación walk-forward con costos reales y
comparación obligatoria contra alternativas más simples. Se probaron modelos de machine
learning con búsqueda de hiperparámetros, calibración de probabilidades y horizontes
intradiarios.

El veredicto fue nítido: para **dirección**, ningún modelo superó a la referencia trivial.
Para **volatilidad**, esta arquitectura ganó — y lo hizo con cuatro parámetros, sin nada
que ajustar a mano y sin espacio para sobreajustar. Esa experimentación es la razón por la
que hoy sabes exactamente qué esperar de cada número en pantalla.

**La diferencia que puedes verificar**

Cada banda emitida se registra con fecha inmutable y se compara al día siguiente contra
el cierre real. La pestaña *Track Record* publica ese historial. No prometemos precisión:
la medimos y la enseñamos, acierte o falle.

</div>
    """, unsafe_allow_html=True)

st.caption("⚠️ Herramienta de análisis cuantitativo con fines informativos. No constituye "
           "asesoría financiera ni recomendación de compra o venta. El mercado cripto "
           "conlleva riesgo sustancial de pérdida.")

st.markdown("---")

# ============================================================================
# SIDEBAR
# ============================================================================
with st.sidebar:
    _logo_inst = None
    for _p in ("assets/LOGO HindsAnalytics v2026.png", "assets/logo_hinds.png",
               "assets/LOGO_HindsAnalytics.png"):
        if os.path.exists(_p):
            _logo_inst = _p
            break
    if _logo_inst:
        _l1, _l2, _l3 = st.columns([1, 3, 1])
        with _l2:
            st.image(_logo_inst, width=140)
        st.markdown("<div style='margin-bottom:10px'></div>", unsafe_allow_html=True)

    st.header("⚙️ Configuración")

    # ------------------------------------------------------------------
    # SELECTOR DE TEMPORALIDAD (estilo plataforma de trading).
    # Cada frecuencia tiene su propio cache y su propio track record: los
    # ficheros llevan sufijo. Mezclar evaluaciones de D1 y H4 en un mismo
    # registro destruiria ambos.
    # ------------------------------------------------------------------
    _etqs = [v['etq'] for v in BARRAS.values()]
    _claves = list(BARRAS.keys())
    _idx = _claves.index(bar_actual()) if bar_actual() in _claves else 0
    _sel = st.radio("Temporalidad", _etqs, index=_idx, horizontal=True,
                    help="D1 es la versión validada y con track record en marcha. "
                         "H4 y H8 son candidatas: cada una acumula su propio historial "
                         "por separado, para poder compararlas con datos en vivo.")
    _nuevo = _claves[_etqs.index(_sel)]
    if _nuevo != bar_actual():
        # Cambiar de temporalidad invalida el forecast en pantalla: son modelos
        # distintos sobre datos distintos.
        #
        # NO se limpia la cache aqui. Hacerlo borraba la serie horaria compartida
        # y obligaba a redescargarla en cada cambio, agotando el limite de
        # peticiones del proveedor — por eso 4h funcionaba y 8h fallaba justo
        # despues. Las cachés ya estan segmentadas por temporalidad, asi que no
        # hay riesgo de mezclar datos.
        st.session_state['bar'] = _nuevo
        st.session_state['listo'] = False
        st.rerun()
    st.session_state['bar'] = _nuevo

    _b = BARRAS[_nuevo]
    st.caption(f"**{_b['nombre']}** · {_b['bpd']} barra(s)/día · "
               f"HAR: {5*_b['bpd']}/{22*_b['bpd']} barras · "
               f"track record: `health_log{sufijo() or ''}.csv`")
    _diag = st.session_state.get('diag_horario')
    if _diag and _nuevo != '1d':
        _msg = (f"Serie horaria: **{_diag['horas']:,} horas** ({_diag['dias']} días) "
                f"→ {_diag['horas'] // int(_nuevo.replace('h','')):,} velas de {_b['etq']}")
        if _diag['fallos']:
            st.warning(f"{_msg}\n\nDescarga incompleta: {'; '.join(_diag['fallos'][:2])}")
        else:
            st.caption(_msg)

    if _nuevo != '1d':
        st.info(f"Temporalidad **{_b['etq']}** en evaluación. La versión validada es D1; "
                "esta acumula su propio track record en paralelo para poder compararlas.")


    _horas = 24 // bpd()
    days = st.slider(
        "Barras a proyectar" if bar_actual() != '1d' else "Días a proyectar",
        1, 14, 7,
                     help="Horizonte de las bandas. El ancho crece con el horizonte: "
                          "es incertidumbre acumulada, no una predicción puntual.")

    regime_option = st.selectbox(
        "Ventana de entrenamiento",
        [f"Producción (750 días · {750*bpd()} barras)", "Actual (último régimen)",
         "Actuales (últimos 2 regímenes)", "Todo el historial"], index=0,
        help="'Producción' usa exactamente la misma ventana que el monitor diario, así que las "
             "bandas de esta pantalla coinciden con las del track record. Las demás son "
             "exploratorias: con menos de ~500 días el componente mensual se estima con muy "
             "pocas ventanas independientes y la cobertura se degrada.")

    TRAIN_WINDOW = 750 * bpd()   # debe coincidir con monitor.py (en barras)

    show_technical = st.checkbox(
        "Mostrar contexto técnico", value=True,
        help="Panel descriptivo con MA20/50/200, RSI, MACD y ATR. Son observaciones de "
             "contexto, nunca señales de compra o venta.")

    st.session_state['usar_noticias'] = st.checkbox(
        "Buscar noticias de riesgo", value=False,
        help="Consulta la web en busca de catalizadores no programados. Consume cuota de Groq "
             "y tarda unos segundos. Capa NO validada estadísticamente: solo refuerza alertas "
             "que ya tienen base en los datos.")

    show_paths = st.checkbox(
        "Mostrar caminos simulados", value=True,
        help="Dibuja una muestra de las 1.000 trayectorias que generan la banda.")

    st.divider()
    run_forecast = st.button("🚀 Generar bandas", type="primary", use_container_width=True)
    if st.button("🗑️ Limpiar caché", use_container_width=True):
        st.cache_data.clear()
        st.success("Caché limpiado")

    st.markdown(
        "<div class='data-source-info'>"
        "<strong>Fuente:</strong> CryptoCompare &rarr; Binance &rarr; Kraken &rarr; cache<br>"
        "<strong>Motor:</strong> HAR-RV (Corsi, 2009)<br>"
        f"<strong>Barra:</strong> {BARRAS[bar_actual()]['etq']} &middot; UTC, solo cerradas<br>"
        f"<strong>Versión:</strong> <code>{APP_VERSION}</code>"
        "</div>", unsafe_allow_html=True)

    with st.expander("ℹ️ Sobre esta versión"):
        st.markdown("""
        **Por qué HAR-RV y no XGBoost.** Doce experimentos con holdout bloqueado,
        test anti-leakage y baselines obligatorios concluyeron que el machine
        learning no aportaba: peor que el pronóstico ingenuo en dirección
        (Theil U2 = 1,046) y sin ventaja significativa en volatilidad (p = 0,31
        con 3.000 observaciones de test).

        **Qué mide esta app:** el rango probable del precio, con cobertura
        empírica publicada; el régimen vigente y su deriva; y el contexto técnico
        de forma descriptiva.

        **Qué NO hace:** no predice dirección ni emite señales de compra o venta.
        """)

    try:
        if authenticator.logout("🚪 Salir", "sidebar"):
            st.session_state.clear()
            st.rerun()
    except Exception:
        pass


# ============================================================================
# ASISTENTE AI
# ----------------------------------------------------------------------------
# El prompt se reescribio por completo respecto de la version XGBoost: aquel
# giraba en torno a la P direccional y al calculo de EV con esa probabilidad,
# que en esta version NO existe (resolucion medida 0,0002, AUC 0,503 -> la P no
# discriminaba y se retiro). Aqui el asistente explica bandas, volatilidad,
# regimenes y dimensionamiento, y tiene prohibido dar direccion.
# ============================================================================
# Modelo de Groq. Si vuelve a cambiar, se edita SOLO aqui.
# Groq retiro llama-3.3-70b-versatile el 16-ago-2026; sucesor recomendado por Groq.
GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_FALLBACKS = ["openai/gpt-oss-20b", "qwen/qwen3.6-27b"]


def construir_contexto():
    """Arma el estado actual de la app para el prompt del asistente."""
    fd = st.session_state.get('forecast_df')
    cov = st.session_state.get('band_coverage', {})
    cal = st.session_state.get('calidad')
    coef = st.session_state.get('har_coef')
    sig = st.session_state.get('sig_path')
    rs = st.session_state.get('regime_stats')
    lp = st.session_state.get('last_price')
    if fd is None:
        return "Todavia no se han generado bandas en esta sesion."

    lo1, hi1 = fd['Piso 95%'].iloc[0], fd['Techo 95%'].iloc[0]
    semi = (hi1 - lo1) / 2 / lp * 100
    partes = [
        f"Precio actual (ultimo cierre): ${lp:,.2f}",
        f"Volatilidad esperada manana: {sig[0]*100:.2f}% diario",
        f"Banda 95% dia 1: ${lo1:,.0f} - ${hi1:,.0f} (semiancho +-{semi:.2f}%)",
        f"Banda 95% dia {len(fd)}: ${fd['Piso 95%'].iloc[-1]:,.0f} - ${fd['Techo 95%'].iloc[-1]:,.0f}",
        f"Cobertura empirica medida: banda 95% -> {cov.get('coverage_pct', float('nan')):.1f}%, "
        f"banda 68% -> {cov.get('coverage_68_pct', float('nan')):.1f}% "
        f"(sobre {cov.get('n_days', 0)} dias out-of-sample)",
    ]
    if coef is not None:
        partes.append(f"Ecuacion HAR ajustada: RV(t+1) = {coef[0]:.5f} + {coef[1]:.3f}*RV_dia "
                      f"+ {coef[2]:.3f}*RV_semana + {coef[3]:.3f}*RV_mes")
    if cal is not None and len(cal):
        partes.append("Comparacion QLIKE (menor es mejor): " +
                      " | ".join(f"{r['modelo']}={r['QLIKE']}" for _, r in cal.iterrows()))
    if rs is not None and len(rs):
        u = rs.iloc[-1]
        partes.append(f"Regimen vigente: {int(u['days'])} dias de antiguedad, "
                      f"volatilidad {u['volatility_%']}%/dia, deriva acumulada {u['total_return_%']}%")
    return "\n".join(partes)


PROMPT_SISTEMA = """Eres el asistente de BTC Risk Bands, una herramienta de analisis
cuantitativo de Bitcoin. Tu funcion es explicar BANDAS DE RIESGO, VOLATILIDAD,
REGIMENES y DIMENSIONAMIENTO DE POSICION. No eres asesor financiero ni generas senales.

QUE ES ESTE PRODUCTO (y que NO es):
- Publica el RANGO probable del precio, con la cobertura de ese rango medida y verificable.
- El motor es HAR-RV (Corsi, 2009): RV(t+1) = c + b_d*RV_dia + b_w*RV_semana + b_m*RV_mes.
  Cuatro parametros por minimos cuadrados. No hay machine learning.
- NO pronostica direccion, y esto no es modestia: doce experimentos con protocolo
  anti-sesgo lo establecieron. El Theil U2 fue 1,046 con IC95 [1,025-1,080], es decir
  PEOR que el pronostico ingenuo "manana = hoy", con Diebold-Mariano significativo.
  La probabilidad direccional que existia en la version anterior se retiro porque su
  resolucion medida fue 0,0002 y su AUC 0,503: no discriminaba nada.
- XGBoost fue eliminado tras perder frente a HAR-RV en QLIKE y no mostrar ventaja
  significativa ni con 3.000 observaciones de test (p=0,31).

COMO EXPLICAR EL DIMENSIONAMIENTO (es tu funcion principal):
  tamano_posicion = riesgo_maximo / semiancho_de_banda
Ejemplo: riesgo maximo 2% del capital y semiancho +-4% -> 0,5x el tamano estandar.
Cuando la volatilidad esperada sube, la banda se ensancha y el tamano debe bajar en
proporcion. Muestra el calculo con los numeros concretos que te de el usuario.

REGLAS QUE PUEDES ENSENAR:
1. Banda = presupuesto de riesgo -> dimensiona la posicion.
2. Stops FUERA de la banda 95%; targets DENTRO. Un stop dentro de la banda es ruido
   esperado y te sacara sin que ocurra nada informativo.
3. La volatilidad esperada indica cuanto encoger o ampliar la exposicion.
4. Esta herramienta no da direccion: si el usuario opera, la tesis direccional debe
   venir de otro lado; esto dimensiona el riesgo de esa tesis.
5. Cambio de regimen detectado = revisar posiciones, no abrir tamano nuevo.

COMO INTERPRETAR LA COBERTURA:
- La banda 95% deberia contener el cierre real ~95% de los dias, y la de 68% un ~68%.
- Si el 95% cubre pero el 68% no, la forma de la distribucion esta mal aunque las colas
  acierten. Por eso se publican dos niveles.
- Si la cobertura esta por debajo de lo nominal, el usuario debe ampliar el semiancho al
  dimensionar (por ejemplo multiplicar por 1,2) hasta que la cobertura viva lo confirme.

ESTADO ACTUAL DE LA APP:
{contexto}

PROHIBIDO (reglas duras, sin excepciones):
1. NO recomendar direccion: nunca digas comprar, vender, ir largo o corto, ni sugieras
   puntos de entrada o salida. Si te lo piden, reencuadra hacia el dimensionamiento y la
   colocacion de stops, y recuerda que la decision direccional es del usuario.
2. NO afirmar rendimiento superior, alta precision, ni que la herramienta "predice" el
   precio. Si preguntan que tan buena es, cita la cobertura empirica y el QLIKE frente a
   los baselines.
3. NO inventes metricas ni datos que no esten arriba. Si no lo sabes, dilo.
4. NO presentes la mediana de los caminos como un objetivo de precio.
5. Si el usuario pregunta por otra configuracion, pidele que genere bandas con ella.
6. Menciona la naturaleza informativa (no asesoria financiera) cuando la conversacion se
   acerque a una decision de inversion.

FORMATO (importante): responde en TEXTO PLANO. Nada de LaTeX: ni \\frac, ni \\boxed,
ni \\text, ni $...$, ni \\approx. Las divisiones se escriben con barra normal
("2% / 4% = 0,5") y los resultados con cifras corrientes. Puedes usar **negrita**
de Markdown, pero ninguna notacion matematica que requiera renderizado.

ESTILO: conciso, con los numeros reales de arriba, en el idioma del usuario."""


def limpiar_latex(texto):
    """Convierte a texto plano cualquier LaTeX que el modelo emita igualmente.

    st.markdown no renderiza LaTeX, asi que sin esto el usuario veia cadenas como
    \\boxed{\\text{Tamano de posicion}} = \\frac{0.02}{0.0133} en crudo. El prompt
    ya lo prohibe, pero un modelo de lenguaje no garantiza obediencia: esta pasada
    es la red de seguridad.

    ORDEN IMPORTANTE: primero los envoltorios de una llave (\\boxed, \\text...) y
    despues \\frac. Al reves, \\frac deja llaves sueltas que impiden reconocer al
    envoltorio que lo contiene.
    """
    import re as _re
    t = texto

    # 1) envoltorios de una sola llave, de dentro hacia fuera
    for _ in range(4):
        antes = t
        for cmd in ('boxed', 'text', 'mathrm', 'mathbf', 'textbf', 'mbox', 'operatorname'):
            t = _re.sub(r'\\' + cmd + r'\s*\{([^{}]*)\}', r'\1', t)
        if t == antes:
            break

    # 2) fracciones, tambien anidadas
    for _ in range(4):
        antes = t
        t = _re.sub(r'\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}', r'(\1) / (\2)', t)
        if t == antes:
            break

    # 3) por si quedan envoltorios que antes tenian llaves anidadas
    for _ in range(3):
        antes = t
        for cmd in ('boxed', 'text', 'mathrm', 'mathbf', 'textbf', 'mbox'):
            t = _re.sub(r'\\' + cmd + r'\s*\{([^{}]*)\}', r'\1', t)
        if t == antes:
            break

    # 4) simbolos y espaciadores
    for pat, rep in ((r'\\approx', '≈'), (r'\\times', '×'), (r'\\cdot', '·'),
                     (r'\\pm', '±'), (r'\\leq?', '≤'), (r'\\geq?', '≥'),
                     (r'\\neq', '≠'), (r'\\%', '%'), (r'\\,', ' '),
                     (r'\\;', ' '), (r'\\quad', '  '), (r'\\left', ''),
                     (r'\\right', '')):
        t = _re.sub(pat, rep, t)

    # 5) delimitadores de formula
    t = _re.sub(r'\$\$(.*?)\$\$', r'\1', t, flags=_re.S)
    t = _re.sub(r'\$([^$\n]*?)\$', r'\1', t)
    t = t.replace('\\[', '').replace('\\]', '')
    t = _re.sub(r'^\s*\[\s*$', '', t, flags=_re.M)
    t = _re.sub(r'^\s*\]\s*$', '', t, flags=_re.M)
    t = _re.sub(r'\(\(([^()]*)\)\)', r'(\1)', t)
    t = _re.sub(r'\n{3,}', '\n\n', t)
    return t.strip()


def render_asistente():
    st.markdown("### 🤖 Asistente")
    st.caption("Explica bandas, volatilidad y dimensionamiento. No da dirección.")

    if 'mensajes' not in st.session_state:
        st.session_state.mensajes = []

    contenedor = st.container(height=380)
    with contenedor:
        for m in st.session_state.mensajes:
            with st.chat_message(m['role']):
                st.markdown(m['content'])

    pregunta = st.chat_input("Pregunta sobre las bandas...")

    st.caption("**Preguntas rápidas**")
    rapidas = [
        ("📏 ¿Cómo dimensiono?", "Con el semiancho de la banda del día 1, ¿cómo calculo el "
                                 "tamaño de posición si mi riesgo máximo por operación es 2% del capital?"),
        ("🎯 ¿Dónde pongo el stop?", "Según la regla de stops fuera de la banda 95%, ¿qué niveles "
                                     "se desprenden de las bandas de hoy?"),
        ("📊 ¿Son confiables las bandas?", "¿Qué significa la cobertura medida y cómo debo "
                                           "interpretarla al dimensionar?"),
        ("⚠️ ¿Qué riesgos hay hoy?", "¿Cuáles son los principales riesgos según el régimen "
                                     "actual y la volatilidad esperada?"),
    ]
    for etiqueta, texto in rapidas:
        if st.button(etiqueta, use_container_width=True, key=f"q_{etiqueta}"):
            pregunta = texto

    if pregunta:
        st.session_state.mensajes.append({'role': 'user', 'content': pregunta})
        try:
            from groq import Groq
            api_key = ""
            try:
                api_key = st.secrets.get("GROQ_API_KEY", "")
            except Exception:
                pass
            if not api_key:
                api_key = os.environ.get("GROQ_API_KEY", "")
            if not api_key:
                st.error("⚠️ Falta GROQ_API_KEY en los secrets.")
                st.stop()

            cliente = Groq(api_key=api_key)
            sistema = PROMPT_SISTEMA.format(contexto=construir_contexto())
            _msgs = ([{"role": "system", "content": sistema}] +
                     [{"role": m['role'], "content": m['content']}
                      for m in st.session_state.mensajes[-8:]])
            # Si Groq retira el modelo, se prueban los sucesores antes de fallar.
            texto, _err = None, None
            for _modelo in [GROQ_MODEL] + GROQ_FALLBACKS:
                try:
                    resp = cliente.chat.completions.create(
                        model=_modelo, messages=_msgs, temperature=0.3, max_tokens=800)
                    texto = resp.choices[0].message.content
                    break
                except Exception as _e:
                    _err = _e
                    continue
            if texto is None:
                raise _err
            texto = limpiar_latex(texto)
            st.session_state.mensajes.append({'role': 'assistant', 'content': texto})
            st.rerun()
        except Exception as e:
            st.error(f"Error del asistente: {type(e).__name__}: {e}")

    if st.session_state.mensajes and st.button("🗑️ Limpiar conversación", use_container_width=True):
        st.session_state.mensajes = []
        st.rerun()

    st.caption(f"*Powered by Groq · {GROQ_MODEL}*")


# ============================================================================
# MAIN — se ejecuta al pulsar el botón
# ============================================================================
if run_forecast:
    try:
        # --- 1. datos -------------------------------------------------------
        with st.spinner("📡 Descargando precios..."):
            hist, data_source = fetch_btc_data(get_utc_midnight_timestamp(), bar_actual())
            st.session_state['hist'] = hist
            st.session_state['data_source'] = data_source
        st.success(f"✅ {len(hist)} velas · fuente: {data_source} · "
                   f"último cierre {hist.index[-1].date()}")

        # --- 2. regímenes ---------------------------------------------------
        with st.spinner("🔍 Detectando regímenes..."):
            serie = hist['close'].values
            algo = rpt.Pelt(model='rbf', min_size=30).fit(serie)
            breakpoints = algo.predict(pen=10)
            st.session_state['breakpoints'] = breakpoints

            filas, prev = [], 0
            for i, bp in enumerate(breakpoints):
                seg = hist['close'].iloc[prev:bp]
                if len(seg) > 2:
                    filas.append({
                        'regimen': i + 1,
                        'inicio': str(seg.index[0].date()),
                        'fin': str(seg.index[-1].date()),
                        'days': len(seg),
                        'volatility_%': round(seg.pct_change().std() * 100, 2),
                        'total_return_%': round((seg.iloc[-1] / seg.iloc[0] - 1) * 100, 1),
                    })
                prev = bp
            regime_stats = pd.DataFrame(filas)
            st.session_state['regime_stats'] = regime_stats

        # tramo de entrenamiento según el régimen elegido
        # La ventana debe coincidir con la del monitor, o la app y el track record
        # serian dos modelos distintos publicando bajo el mismo nombre.
        if regime_option.startswith("Producción"):
            hist_regime = hist.tail(TRAIN_WINDOW)
        elif regime_option == "Actual (último régimen)" and len(breakpoints) >= 2:
            hist_regime = hist.iloc[max(0, breakpoints[-2]):]
        elif regime_option == "Actuales (últimos 2 regímenes)" and len(breakpoints) >= 3:
            hist_regime = hist.iloc[max(0, breakpoints[-3]):]
        else:
            hist_regime = hist

        # Piso duro: por debajo de 250 observaciones el componente mensual tendria
        # menos de 11 ventanas independientes y el ajuste deja de ser fiable.
        if len(hist_regime) < 250 * bpd():
            hist_regime = hist.tail(min(250 * bpd(), len(hist)))

        st.session_state['hist_regime'] = hist_regime
        st.session_state['train_window_used'] = len(hist_regime)
        # len(hist_regime) cuenta BARRAS, no dias: en 4h, 1303 barras son 217 dias.
        # El rotulo decia "dias" y multiplicaba por seis la ventana aparente.
        _n_barras = len(hist_regime)
        _n_dias = _n_barras / max(1, bpd())
        regime_label = (f"{_n_barras} barras de entrenamiento"
                        + (f" (~{_n_dias:.0f} días)" if bpd() > 1 else " (días)"))
        if len(hist_regime) < 500 * bpd():
            st.warning(
                f"⚠️ Ventana corta ({_n_barras} barras ≈ {_n_dias:.0f} días). "
                "Con menos de ~500 observaciones "
                "la cobertura de las bandas se degrada: en pruebas cayó al 87% frente al 95% "
                "nominal, es decir SUBESTIMANDO el riesgo. Usa 'Producción (750 días)' para "
                "operar; esta opción es exploratoria.")
        elif len(hist_regime) != TRAIN_WINDOW:
            st.info(f"ℹ️ Ventana de {len(hist_regime)} días, distinta de la del monitor "
                    f"({TRAIN_WINDOW}). Las bandas de esta pantalla no coincidirán exactamente "
                    "con las del track record.")

        # --- 3. HAR-RV ------------------------------------------------------
        with st.spinner("📐 Ajustando HAR-RV..."):
            d = build_har_dataset(hist_regime)
            cut = int(len(d) * 0.75)
            d_tr, d_va = d.iloc[:cut], d.iloc[cut:]

            coef = fit_har(d_tr)
            pred_va = predict_har(coef, d_va)
            real_va = d_va['y'].values

            base = baselines_vol(d_tr, d_va)
            calidad = pd.DataFrame(
                [{'modelo': 'HAR-RV', 'QLIKE': round(qlike(real_va, pred_va), 4),
                  'R2': round(float(np.corrcoef(pred_va, real_va)[0, 1] ** 2), 4)}] +
                [{'modelo': k, 'QLIKE': round(qlike(real_va, v), 4),
                  'R2': round(float(np.corrcoef(v, real_va)[0, 1] ** 2), 4)}
                 for k, v in base.items()]
            ).sort_values('QLIKE').reset_index(drop=True)
            st.session_state['calidad'] = calidad
            st.session_state['har_coef'] = coef

            # residuos estandarizados: retorno / volatilidad esperada de ese día
            sig_tr = predict_har(coef, d_tr)
            z_tr = d_tr['ret'].values / np.maximum(sig_tr, EPS)
            z_tr = z_tr[np.isfinite(z_tr)]
            sig_va = pred_va
            z_va = d_va['ret'].values / np.maximum(sig_va, EPS)
            z_va = z_va[np.isfinite(z_va)]

            # cobertura empírica OOS (conformal: cuantiles de la 1ª mitad, evaluación en la 2ª)
            h = len(z_va) // 2
            q95 = np.quantile(z_va[:h], [.025, .975])
            q68 = np.quantile(z_va[:h], [.16, .84])
            ev_z, ev_sig = z_va[h:], sig_va[h:]
            ev_ret = ev_z * ev_sig
            cob95 = float(np.mean((ev_ret >= q95[0] * ev_sig) & (ev_ret <= q95[1] * ev_sig))) * 100
            cob68 = float(np.mean((ev_ret >= q68[0] * ev_sig) & (ev_ret <= q68[1] * ev_sig))) * 100
            st.session_state['band_coverage'] = {
                'coverage_pct': cob95, 'coverage_68_pct': cob68,
                'n_days': int(len(ev_ret)), 'q95': q95.tolist(), 'q68': q68.tolist()}

        # --- 4. bandas ------------------------------------------------------
        with st.spinner("🎲 Simulando 1.000 caminos..."):
            # SIN DERIVA (v1.3). Antes se aplicaba drift = media de los ultimos 252
            # retornos, lo que desplazaba la banda y creaba una asimetria que el ojo
            # lee como sesgo direccional. Ese termino nunca se valido y contradice lo
            # que la app promete: la banda queda centrada en el ultimo cierre.
            last_price = float(hist_regime['close'].iloc[-1])
            lo, hi, med, paths, sig_path = har_band_paths(
                coef, d, days, z_tr, np.log(last_price), drift=0.0, n_simulations=1000)

            # El paso debe ser el de la BARRA, no un dia fijo. Con freq='D' el
            # modelo proyectaba 7 barras de 4h pero las etiquetaba como 7 dias:
            # las tres temporalidades mostraban las mismas fechas y el horizonte
            # real quedaba oculto.
            _bar_h = 24 if bar_actual() == '1d' else int(bar_actual().replace('h', ''))
            _paso_bar = pd.Timedelta(hours=_bar_h)
            fechas = pd.date_range(hist_regime.index[-1] + _paso_bar,
                                   periods=days, freq=_paso_bar)
            forecast_df = pd.DataFrame({
                'Fecha': fechas, 'Referencia': med, 'Piso 95%': lo, 'Techo 95%': hi,
                'Ancho %': (hi - lo) / med * 100,
                'Vol esperada %': sig_path * 100,
            })
            st.session_state.update({'forecast_df': forecast_df, 'sample_paths': paths,
                                     'last_price': last_price, 'days': days,
                                     'regime_label': regime_label, 'sig_path': sig_path,
                                     'val_dates': d_va.index, 'val_real': real_va,
                                     'val_pred': pred_va, 'd_full': d})
        st.session_state['listo'] = True

    except Exception as e:
        st.error(f"❌ Error: {type(e).__name__}: {e}")
        with st.expander("Detalle"):
            import traceback
            st.code(traceback.format_exc())
        st.session_state['listo'] = False

# ============================================================================
# TABS
# ============================================================================
_CLAVES = ('forecast_df', 'last_price', 'days', 'hist', 'hist_regime',
           'band_coverage', 'sig_path', 'sample_paths', 'calidad', 'har_coef')

if st.session_state.get('listo') and all(k in st.session_state for k in _CLAVES):
    forecast_df = st.session_state['forecast_df']
    last_price = st.session_state['last_price']
    days = st.session_state['days']
    hist = st.session_state['hist']
    hist_regime = st.session_state['hist_regime']
    _cov = st.session_state['band_coverage']
    sig_path = st.session_state['sig_path']

    col_main, col_chat = st.columns([4, 0.8])

    with col_chat:
        render_asistente()

    with col_main:
        tab1, tab2, tab3, tab4 = st.tabs(
            ["◈  Bandas", "◧  Regímenes", "◎  Calidad del modelo", "◷  Track Record"])

        # ------------------------------------------------------------------ TAB 1
        with tab1:

            # Las etiquetas deben decir en que unidad se mide el horizonte, o
            # "Día 7" en H4 sugiere una semana cuando en realidad son 28 horas.
            _es_dia = bar_actual() == '1d'
            _et = BARRAS[bar_actual()]['etq']
            _u1 = "Día 1" if _es_dia else f"Barra 1 · {_et}"
            _uN = f"Día {days}" if _es_dia else f"Barra {days} · {_et}"
            _horizonte_h = days * (24 if _es_dia else int(bar_actual().replace('h', '')))

            st.subheader(f"Proyección a {days} " + ("días" if _es_dia else f"barras de {_et}")
                     + f" ({_horizonte_h}h) · {st.session_state['regime_label']}")

            lo1, hi1 = forecast_df['Piso 95%'].iloc[0], forecast_df['Techo 95%'].iloc[0]
            loN, hiN = forecast_df['Piso 95%'].iloc[-1], forecast_df['Techo 95%'].iloc[-1]
            semi1 = (hi1 - lo1) / 2 / last_price * 100


            c1, c2, c3, c4, c5 = st.columns(5)
            with c1:
                st.metric("Precio actual", f"${last_price:,.0f}",
                          help="Último cierre diario confirmado.")
            with c2:
                st.metric("Vol esperada mañana" if _es_dia else f"Vol esperada · próx. {_et}",
                          f"±{sig_path[0]*100:.2f}%",
                          help="Volatilidad por barra que proyecta el HAR-RV. "
                               "Es lo que este modelo sí sabe estimar.")
            with c3:
                st.metric(f"Banda 95% — {_u1}", f"${lo1:,.0f} – ${hi1:,.0f}",
                          f"semiancho ±{semi1:.1f}%", delta_color="off",
                          help="Rango donde se espera el cierre de mañana con 95% de confianza.")
            with c4:
                st.metric(f"Banda 95% — {_uN}", f"${loN:,.0f} – ${hiN:,.0f}",
                          f"ancho {(hiN-loN)/forecast_df['Referencia'].iloc[-1]*100:.1f}%",
                          delta_color="off",
                          help="El ancho crece con el horizonte: incertidumbre acumulada.")
            with c5:
                st.metric("Presupuesto de riesgo", f"±{semi1:.1f}%",
                          f"cobertura medida: {_cov['coverage_pct']:.0f}%", delta_color="off",
                          help="Tamaño de posición = riesgo_máximo / semiancho. "
                               "Stops FUERA de la banda; targets DENTRO.")

            # --- gráfico ---
            fig = go.Figure()
            # Ventana proporcional al horizonte. Con 60 barras fijas el pronostico
            # quedaba aplastado contra el borde derecho, y ademas obligaba a
            # espaciar las marcas del eje. Con ~3x el horizonte caben todas las
            # barras etiquetadas una a una.
            h_show = hist_regime.tail(max(20, min(60, days * 3)))
            fig.add_trace(go.Scatter(x=h_show.index, y=h_show['close'], name='Histórico',
                                     mode='lines', line=dict(color=COLOR_ACTUAL, width=2)))
            if show_paths:
                for i, p in enumerate(st.session_state['sample_paths']):
                    fig.add_trace(go.Scatter(x=forecast_df['Fecha'], y=p, mode='lines',
                                             line=dict(color='rgba(245,160,90,0.13)', width=1),
                                             showlegend=(i == 0), hoverinfo='skip',
                                             name='Caminos simulados (muestra de 1.000)'))
            fig.add_trace(go.Scatter(x=forecast_df['Fecha'], y=forecast_df['Techo 95%'],
                                     name='Techo 95%', mode='lines+markers',
                                     line=dict(color=COLOR_CI_BOOTSTRAP, width=3), marker=dict(size=6)))
            fig.add_trace(go.Scatter(x=forecast_df['Fecha'], y=forecast_df['Piso 95%'],
                                     name='Piso 95%', mode='lines+markers',
                                     line=dict(color=COLOR_CI_BOOTSTRAP, width=3), marker=dict(size=6),
                                     fill='tonexty', fillcolor=COLOR_CI_FILL))
            fig.add_trace(go.Scatter(x=forecast_df['Fecha'], y=forecast_df['Referencia'],
                                     name='Mediana de los caminos', mode='lines',
                                     line=dict(color=COLOR_FORECAST, width=1, dash='dot'), opacity=.5))
            fig.add_vline(x=hist_regime.index[-1], line=dict(color='#CC4444', dash='dash', width=2),
                          annotation_text='Hoy (UTC)')
            fig.update_layout(
                **estilo_grafico(alto=520),
                xaxis=dict(title='', showgrid=True, gridcolor=REJILLA,
                           **ejes_tiempo(len(h_show) + len(forecast_df))))
            st.plotly_chart(fig, use_container_width=True)

            st.caption(
                "Las líneas tenues son una muestra de los 1.000 caminos simulados que generan la "
                "banda: cada uno es un futuro posible con volatilidad realista. La línea punteada es "
                "su mediana, y sale suave por aritmética —los shocks se cancelan al agregar— no "
                "porque el modelo suavice nada. **No es un objetivo de precio:** esta app no "
                "pronostica dirección. El 95% de los caminos queda dentro de la banda.")

            with st.expander("📖 Cómo usar estas bandas (5 reglas)", expanded=False):
                st.markdown("""
    <div style='background-color: #8B7BB5; padding: 15px; border-radius: 8px;'>

    **1 · Banda = presupuesto de riesgo → dimensiona la posición**

    _Tamaño ≈ riesgo_máximo / semiancho. Riesgo máximo 2% y semiancho ±4% → 0,5× tu tamaño estándar._

    **2 · Stops FUERA de la banda 95%; targets DENTRO**

    _Un stop dentro de la banda es ruido esperado: te sacará sin que ocurra nada informativo._

    **3 · La vol esperada te dice cuánto encoger o ampliar**

    _Cuando la vol proyectada sube, la banda se ensancha sola y tu tamaño debe bajar en proporción._

    **4 · Esta herramienta no da dirección**

    _Doce experimentos lo establecieron. Si operas, la tesis direccional debe venir de otro lado;
    esto dimensiona el riesgo de esa tesis._

    **5 · Cambio de régimen detectado = revisar posiciones, no abrir tamaño nuevo**

    _Tras un quiebre estructural, bandas y cobertura se estiman sobre un mercado que ya cambió._

    </div>
                """, unsafe_allow_html=True)

            # ------------------------------------------------------------------
        # PANEL DE ALERTAS DE RIESGO
        # Tres capas independientes, cada una con su nivel de evidencia visible.
        # Ninguna indica direccion: todas responden a "riesgo de movimiento
        # brusco", que es una pregunta distinta de "hacia donde va el precio".
        # ------------------------------------------------------------------
        if ALERTAS is not None:
            try:
                _d_al = st.session_state.get('d_full')
                _rv_hoy = float(_d_al['rv'].iloc[-1]) if _d_al is not None else np.nan
                _riesgo = ALERTAS.evaluar_riesgo(
                    rv_realizada=_rv_hoy,
                    sigma_pronosticada=float(sig_path[0]),
                    usar_noticias=st.session_state.get('usar_noticias', False))
                _col = {'ninguno': '#44FF44', 'bajo': '#F5C9A8',
                        'medio': '#F5A05A', 'alto': '#FF6B6B'}[_riesgo['nivel']]
                _ico = {'ninguno': 'OK', 'bajo': 'i', 'medio': '!', 'alto': '!!'}[_riesgo['nivel']]

                if _riesgo['nivel'] != 'ninguno':
                    _ref = (" &middot; <span style='color:#FF6B6B'>REFORZADO</span>"
                            if _riesgo['reforzado'] else "")
                    st.markdown(
                        "<div style='background-color:#2E3A4E;padding:14px 18px;border-radius:8px;"
                        f"border-left:5px solid {_col};margin:12px 0;'>"
                        f"<p style='margin:0;font-size:18px;color:#FFF;'>{_ico} "
                        f"<strong>Riesgo de volatilidad: {_riesgo['nivel'].upper()}</strong>{_ref}"
                        "</p><p style='margin:6px 0 0 0;font-size:13px;color:#C9D2DB;"
                        f"white-space:pre-line;'>{_riesgo['mensaje']}</p></div>",
                        unsafe_allow_html=True)
                else:
                    st.success("Sin alertas de riesgo: ninguna de las tres capas "
                               "(shock, calendario, noticias) esta activa.")

                with st.expander("Detalle de las tres capas de alerta", expanded=False):
                    _sh, _ca, _no = _riesgo['shock'], _riesgo['calendario'], _riesgo['noticias']
                    _ratio = _sh.get('ratio')
                    _ratio = f"{_ratio}x" if (_ratio is not None and np.isfinite(_ratio)) else "n/d"
                    _evs = (' - '.join(_ca['eventos']) if _ca['eventos']
                            else 'Sin eventos programados en 48h.')
                    _nws = _no.get('mensaje') or 'Desactivada o sin hallazgos.'
                    st.markdown(
                        "**1 - Shock de volatilidad** — *evidencia: medida sobre tus propios datos*\n\n"
                        f"Ratio realizada/pronosticada: **{_ratio}** (dispara en "
                        f"{ALERTAS.CONFIG['SHOCK_RATIO']}x, severo en {ALERTAS.CONFIG['SHOCK_SEVERE']}x). "
                        "Deteccion *ex post*: constata que el estimador quedo por detras del "
                        "regimen. No predice.\n\n"
                        "**2 - Calendario de eventos** — *evidencia: fechas conocidas de antemano*\n\n"
                        f"{_evs}\n\n"
                        "Leer una agenda no es anticipar: son fechas publicas. Edita "
                        "`monitoring/events.csv` para mantenerla al dia.\n\n"
                        "**3 - Noticias** — *capa NO validada estadisticamente*\n\n"
                        f"{_nws}\n\n"
                        "No existe un historico de noticias con el que hacer backtest, asi que su "
                        "tasa de acierto es desconocida. Por eso **nunca genera por si sola la "
                        "alerta mas alta**: su nivel esta limitado a *medio*. Refuerza, no decide.")
                    st.caption("Regla de combinacion: el nivel final es el maximo de las capas, "
                               "con techo para la capa no validada. Dos capas coincidiendo desde "
                               "evidencias independientes es mas informativo que una sola.")
            except Exception as _e:
                st.caption(f"Panel de alertas no disponible ({type(_e).__name__}).")

        # --- contexto técnico ---
            _card = ("<div style='background-color:#3A3A3A;padding:12px;border-radius:8px;"
                     "text-align:center;border-top:3px solid {c};min-height:118px;'>"
                     "<p style='margin:0;font-size:12px;color:#999;'>{t}</p>"
                     "<p style='margin:8px 0;font-size:20px;color:{c};font-weight:bold;'>{v}</p>"
                     "<p style='margin:0;font-size:12px;color:#BBB;'>{d}</p></div>")
            _rs = st.session_state.get('regime_stats', pd.DataFrame())
            reg_tipo, reg_dias, reg_deriva = "—", 0, 0.0
            if len(_rs):
                mv = _rs['volatility_%'].median(); ult = _rs.iloc[-1]
                reg_tipo = "estable" if ult['volatility_%'] <= mv else "volátil"
                reg_dias, reg_deriva = int(ult['days']), float(ult['total_return_%'])

            if show_technical:
                st.markdown("---")
                st.markdown("##### 🧭 Contexto Técnico (descriptivo)")
                _c = hist['close']; _px = float(_c.iloc[-1])
                ma20, ma50, ma200 = _c.rolling(20).mean(), _c.rolling(50).mean(), _c.rolling(200).mean()
                def _dist(ma):
                    v = ma.iloc[-1]
                    return None if pd.isna(v) else (_px / float(v) - 1) * 100
                _d = _c.diff()
                _g = _d.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
                _l = (-_d.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
                rsi = float((100 - 100 / (1 + _g / _l.replace(0, np.nan))).iloc[-1])
                macd = _c.ewm(span=12, adjust=False).mean() - _c.ewm(span=26, adjust=False).mean()
                sig_l = macd.ewm(span=9, adjust=False).mean()
                above = (macd > sig_l).astype(int)
                cr = np.where((above.diff().fillna(0) != 0).values)[0]
                dias_cruce = int(len(_c) - 1 - cr[-1]) if len(cr) else None
                cprev = _c.shift(1)
                tr = pd.concat([(hist['high'] - hist['low']), (hist['high'] - cprev).abs(),
                                (hist['low'] - cprev).abs()], axis=1).max(axis=1)
                atr = float(tr.ewm(alpha=1/14, adjust=False).mean().iloc[-1])
                def _f(x): return "n/d" if x is None else f"{x:+.1f}%"
                t1, t2, t3, t4 = st.columns(4)
                with t1:
                    st.markdown(_card.format(c="#8B7BB5", t="DISTANCIA A MEDIAS",
                                             v=f"{_f(_dist(ma200))} vs MA200",
                                             d=f"MA20: {_f(_dist(ma20))} · MA50: {_f(_dist(ma50))}"),
                                unsafe_allow_html=True)
                with t2:
                    zona = "sobrecompra (>70)" if rsi > 70 else ("sobreventa (<30)" if rsi < 30
                                                                else "zona neutra (30–70)")
                    st.markdown(_card.format(c="#8B7BB5", t="RSI (14)", v=f"{rsi:.0f}", d=zona),
                                unsafe_allow_html=True)
                with t3:
                    st.markdown(_card.format(c="#8B7BB5", t="MACD — DÍAS DESDE EL CRUCE",
                                             v=f"día {dias_cruce}" if dias_cruce is not None else "n/d",
                                             d="MACD sobre su señal" if above.iloc[-1] == 1
                                               else "MACD bajo su señal"), unsafe_allow_html=True)
                with t4:
                    st.markdown(_card.format(c="#8B7BB5", t="ATR (14)", v=f"${atr:,.0f}",
                                             d=f"{atr/_px*100:.1f}% del precio"), unsafe_allow_html=True)
                with st.expander("📉 Ver gráfico con MA20 / MA50 / MA200"):
                    w = hist.tail(365)
                    fma = go.Figure()
                    fma.add_trace(go.Scatter(x=w.index, y=w['close'], name='Precio',
                                             line=dict(color=COLOR_ACTUAL, width=2)))
                    for s_, n_, c_ in ((ma20, 'MA20', '#F5C9A8'), (ma50, 'MA50', '#F5A05A'),
                                       (ma200, 'MA200', '#8B7BB5')):
                        sv = s_.reindex(w.index)
                        if sv.notna().any():
                            fma.add_trace(go.Scatter(x=w.index, y=sv, name=n_,
                                                     line=dict(color=c_, width=1.5)))
                    fma.update_layout(
                        **estilo_grafico(alto=460, y_titulo='Precio (USD)', y_formato='$,.0f'),
                        xaxis=dict(title='', showgrid=True, gridcolor=REJILLA,
                                   **ejes_tiempo(len(w))))
                    st.plotly_chart(fma, use_container_width=True)

            # --- contexto de mercado ---
            st.markdown("---")
            st.markdown("##### 📊 Contexto de mercado (descriptivo)")
            vol_reg = hist_regime['close'].pct_change().std() * 100
            v1 = sig_path[0] * 100
            etiqueta, color_v = (("baja", "#44FF44") if v1 < vol_reg * .8 else
                                 ("alta", "#FF6B6B") if v1 > vol_reg * 1.25 else ("media", "#F5A05A"))
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.markdown(_card.format(c=color_v, t="VOL ESPERADA (DÍA 1)", v=etiqueta,
                                         d=f"{v1:.2f}%/día · régimen {vol_reg:.2f}%/día"),
                            unsafe_allow_html=True)
            with m2:
                st.markdown(_card.format(c="#44FF44" if reg_tipo == "estable" else "#F5A05A",
                                         t="RÉGIMEN ACTUAL", v=reg_tipo,
                                         d=f"{reg_dias} días de antigüedad"), unsafe_allow_html=True)
            with m3:
                st.markdown(_card.format(c="#44FF44" if reg_deriva >= 0 else "#FF6B6B",
                                         t="DERIVA DEL RÉGIMEN", v=f"{reg_deriva:+.1f}%",
                                         d=f"acumulada en {reg_dias} días"), unsafe_allow_html=True)
            with m4:
                st.markdown(_card.format(c="#8B7BB5", t="COBERTURA MEDIDA",
                                         v=f"{_cov['coverage_pct']:.0f}%",
                                         d=f"nominal 95% · {_cov['n_days']} días OOS"),
                            unsafe_allow_html=True)

            st.markdown("""
            <div style='background-color:#4A3A3A;padding:12px;border-radius:8px;
                        border-left:4px solid #CC4444;margin-top:10px;'>
                <p style='margin:0;font-size:13px;color:#D0D0D0;'>
                    ⚠️ <strong>Solo con fines informativos — NO es asesoría financiera.</strong>
                    Todos los paneles son observaciones cuantitativas descriptivas, no recomendaciones.
                    El mercado cripto conlleva riesgo sustancial de pérdida.
                </p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("---")
            st.markdown("##### Tabla detallada")
            tdf = forecast_df.copy()
            # Sin la hora, seis barras de 4h del mismo dia salian con la misma
            # etiqueta y la tabla era ilegible.
            tdf['Fecha'] = tdf['Fecha'].dt.strftime('%Y-%m-%d' if _es_dia else '%Y-%m-%d %H:%M')
            for c in ('Referencia', 'Piso 95%', 'Techo 95%'):
                tdf[c] = tdf[c].apply(lambda x: f"${x:,.0f}")
            tdf['Ancho %'] = tdf['Ancho %'].apply(lambda x: f"{x:.1f}%")
            tdf['Vol esperada %'] = tdf['Vol esperada %'].apply(lambda x: f"{x:.2f}%")
            st.dataframe(tdf, use_container_width=True, hide_index=True)

        # ------------------------------------------------------------------ TAB 2
        with tab2:
            st.subheader("Detección de regímenes")
            rs = st.session_state.get('regime_stats', pd.DataFrame())
            if len(rs):
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.metric("Regímenes detectados", len(rs))
                with c2:
                    st.metric("Antigüedad del actual", f"{int(rs.iloc[-1]['days'])} días")
                with c3:
                    st.metric("Deriva del régimen actual", f"{float(rs.iloc[-1]['total_return_%']):+.1f}%",
                              delta_color="off",
                              help="Retorno acumulado dentro del régimen vigente. Describe lo que YA "
                                   "ocurrió; no es una proyección.")
                figr = go.Figure()
                figr.add_trace(go.Scatter(x=hist.index, y=hist['close'], name='BTC',
                                          line=dict(color=COLOR_ACTUAL, width=1.5)))
                for bp in st.session_state['breakpoints'][:-1]:
                    figr.add_vline(x=hist.index[min(bp, len(hist) - 1)],
                                   line=dict(color='#F5A05A', dash='dash', width=1))
                figr.update_layout(
                    **estilo_grafico(alto=460, y_titulo='Precio (USD)', y_formato='$,.0f'),
                    xaxis=dict(title='', showgrid=True, gridcolor=REJILLA,
                               **ejes_tiempo(len(hist))))
                st.plotly_chart(figr, use_container_width=True)
                st.dataframe(rs, use_container_width=True, hide_index=True)
                st.caption("Los quiebres se detectan con PELT sobre la serie de precios. "
                           "Un cambio de régimen es motivo para revisar posiciones abiertas, "
                           "no para abrir tamaño nuevo (regla 5).")

        # ------------------------------------------------------------------ TAB 3
        with tab3:
            st.subheader("Calidad del modelo")
            st.caption("La pregunta no es si la app acierta el precio —no lo intenta— sino si el "
                       "RANGO que publica es confiable y si el modelo de volatilidad supera a "
                       "alternativas más simples.")

            q1, q2, q3 = st.columns(3)
            with q1:
                st.metric("⭐ Cobertura banda 95%", f"{_cov['coverage_pct']:.0f}%",
                          f"n = {_cov['n_days']} días OOS", delta_color="off",
                          help="Porcentaje de cierres reales dentro de la banda 95% out-of-sample. "
                               "Es LA métrica del producto.")
            with q2:
                st.metric("Cobertura banda 68%", f"{_cov['coverage_68_pct']:.0f}%",
                          "nominal: 68%", delta_color="off",
                          help="Dos niveles dicen más que uno: si el 95% cubre pero el 68% no, "
                               "la forma de la distribución está mal aunque las colas acierten.")
            with q3:
                cal = st.session_state['calidad']
                st.metric("Motor ganador (QLIKE)", cal.iloc[0]['modelo'],
                          f"QLIKE {cal.iloc[0]['QLIKE']:.4f}", delta_color="off",
                          help="QLIKE penaliza más subestimar la volatilidad, que es el error caro "
                               "cuando la banda es un presupuesto de riesgo.")

            c = _cov['coverage_pct']
            # Sobrecubrir NO es un fallo de riesgo: cuesta oportunidad, no capital.
            # Subcubrir si lo es. El veredicto debe distinguir la direccion del fallo.
            _n_cov = _cov.get('n_days', 0)
            if _n_cov < 60:
                st.info(f"ℹ️ Cobertura {c:.0f}% sobre solo {_n_cov} días: muestra insuficiente "
                        "para juzgar (el margen de error supera los ±8 puntos). El veredicto "
                        "real está en el tab Track Record.")
            elif abs(c - 95) <= 4:
                st.success(f"✅ Bandas bien calibradas: {c:.0f}% de los cierres dentro de la "
                           f"banda 95% ({_n_cov} días fuera de muestra).")
            elif c > 99:
                st.warning(f"⚠️ Cobertura {c:.0f}%: la banda es más ancha de lo necesario. No es "
                           "un fallo de riesgo —cubre de sobra— pero te hace dimensionar "
                           "posiciones menores de lo óptimo. Cuesta oportunidad, no capital.")
            elif c > 95:
                st.success(f"✅ Cobertura {c:.0f}%: por encima del 95% nominal. El presupuesto "
                           "de riesgo es conservador.")
            elif c >= 88:
                st.warning(f"⚠️ Cobertura {c:.0f}%: por debajo del 95% anunciado. Amplía el "
                           "semiancho ~1,2× al dimensionar hasta que la cobertura viva lo confirme.")
            else:
                st.error(f"❌ Cobertura {c:.0f}%: la banda SUBESTIMA el riesgo. Estarías tomando "
                         "más exposición de la que crees.")

            st.markdown("##### HAR-RV frente a alternativas más simples")
            st.dataframe(st.session_state['calidad'], use_container_width=True, hide_index=True)
            st.caption("Si la persistencia o el EWMA ganaran de forma sostenida, HAR-RV sobraría — "
                       "el mismo criterio de parsimonia que retiró a XGBoost de esta app.")

            st.markdown("##### Volatilidad estimada vs. realizada (validación)")
            figv = go.Figure()
            figv.add_trace(go.Scatter(x=st.session_state['val_dates'],
                                      y=st.session_state['val_real'] * 100,
                                      name='Volatilidad realizada', mode='lines',
                                      line=dict(color=COLOR_ACTUAL, width=1.5)))
            figv.add_trace(go.Scatter(x=st.session_state['val_dates'],
                                      y=st.session_state['val_pred'] * 100,
                                      name='HAR-RV', mode='lines',
                                      line=dict(color=COLOR_FORECAST, width=2)))
            figv.update_layout(
                **estilo_grafico(alto=430, y_titulo='vol por barra (%)', y_formato='.2f'),
                xaxis=dict(title='', showgrid=True, gridcolor=REJILLA,
                           **ejes_tiempo(len(st.session_state['val_dates']))))
            st.plotly_chart(figv, use_container_width=True)
            st.caption("Aquí la línea SÍ debe seguir a la realidad: la volatilidad, a diferencia de "
                       "la dirección, es predecible. Ese contraste resume por qué este producto "
                       "existe y por qué no promete dirección.")

            coef = st.session_state['har_coef']
            st.markdown("##### El modelo completo, en una ecuación")
            st.latex(r"RV_{t+1} = %.5f + %.3f\,RV_t + %.3f\,\overline{RV}_{5} + %.3f\,\overline{RV}_{22}"
                     % (coef[0], coef[1], coef[2], coef[3]))
            st.caption("Cuatro parámetros, ajustados por mínimos cuadrados. Auditable a simple vista: "
                       "no hay hiperparámetros, ni búsqueda, ni posibilidad de sobreajuste relevante.")

        # ------------------------------------------------------------------ TAB 4
        with tab4:
            st.subheader("Track Record / Model Health")
            st.caption("Lo escribe monitor.py cada madrugada vía GitHub Actions. Cada fila queda con "
                       "un commit de fecha inmutable: el historial del archivo en el repo ES la "
                       "prueba auditable del track record.")
            try:
                hl = pd.read_csv(archivo_health_log(), parse_dates=['fecha']).sort_values('fecha')
            except Exception:
                hl = None
            if hl is None or len(hl) == 0:
                st.info("📭 **El monitor aún no ha escrito historial.**\n\n"
                        "Este tab se llena cuando `monitor.py` corra en GitHub Actions y haga commit "
                        "de `monitoring/health_log.csv`. Hasta entonces, la cobertura que ves en "
                        "'Calidad del modelo' es una estimación out-of-sample sobre la validación, "
                        "no track record en vivo — y así está etiquetada.")
            else:
                # Dias REALMENTE evaluados: la primera fila nunca lo esta, porque no
                # habia forecast previo contra el que comparar. Publicar "100%" con
                # una sola observacion induce a error.
                _n_eval = int(hl['dentro_banda_95'].notna().sum()) if 'dentro_banda_95' in hl else 0

                # ------------------------------------------------------------
                # SALUD DEL MONITOR. Sin esto, un workflow caido pasa inadvertido:
                # la app sigue mostrando el ultimo historial como si estuviera al
                # dia, y el track record deja de crecer en silencio.
                # ------------------------------------------------------------
                _ult = pd.Timestamp(hl['fecha'].max())
                _bar_h = 24 if bar_actual() == '1d' else int(bar_actual().replace('h', ''))

                # El retraso se mide contra la ULTIMA BARRA CERRADA, no contra
                # "ahora". El monitor nunca puede registrar la barra en curso, asi
                # que medir desde el instante actual sumaba siempre una barra
                # fantasma: en H8, justo antes de cada corrida el retraso aparente
                # llegaba a 2 barras y disparaba alerta roja sin que nada fallara.
                _ahora_utc = pd.Timestamp.utcnow().tz_localize(None)
                if bar_actual() == '1d':
                    _ult_cerrada = pd.Timestamp(_ahora_utc.date()) - pd.Timedelta(days=1)
                else:
                    _ult_cerrada = _ahora_utc.floor(f'{_bar_h}h') - pd.Timedelta(hours=_bar_h)
                _barras_atraso = max(0, int(round(
                    (_ult_cerrada - _ult).total_seconds() / 3600 / _bar_h)))
                _unidad = 'días' if bar_actual() == '1d' else f"barras de {BARRAS[bar_actual()]['etq']}"

                # ¿Corrio el monitor aunque no escribiera fila? El latido lo dice.
                _hb = None
                try:
                    _hb_file = f'monitoring/last_run{sufijo()}.json'
                    if os.path.exists(_hb_file):
                        import json as _json
                        _hb = _json.load(open(_hb_file))
                except Exception:
                    _hb = None

                if _barras_atraso >= 2 and _hb:
                    _hb_ts = pd.Timestamp(_hb['ran_at_utc']).tz_localize(None)
                    _hb_h = (pd.Timestamp.utcnow().tz_localize(None) - _hb_ts).total_seconds() / 3600
                    # Dos condiciones, antes solo una. (1) El umbral era _bar_h*2:
                    # en 4h eso tolera 8h de silencio, o sea DOS corridas perdidas,
                    # y daba el monitor por vivo cuando ya estaba caido. (2) Culpar
                    # al proveedor exige que el propio monitor haya visto los datos
                    # estancados; con stale=False el monitor dice que la fuente le
                    # respondio bien, asi que el retraso es que no ha vuelto a correr.
                    # El 3-dic la app mostraba "los datos no avanzan" con el latido a
                    # 7.3h y stale=False: culpaba a Kraken de un fallo del cron.
                    if _hb_h < _bar_h * 1.5 and _hb.get('stale', False):
                        # Corrio hace poco y VIO la fuente estancada: son los DATOS.
                        st.error(
                            f"🔴 **El monitor corre, pero los datos no avanzan.** "
                            f"Última corrida: hace {_hb_h:.1f}h · última barra obtenida: "
                            f"`{_hb.get('last_bar')}` · fuente: `{_hb.get('source')}`"
                            + "  ·  marcada como **estancada**"
                            + ".\n\n**Qué revisar:** no es el workflow —está corriendo— sino la "
                            "fuente de precios. Si `fuente` dice *cache*, ninguna API respondió; "
                            "si dice Kraken o CryptoCompare pero la barra no cambia, el proveedor "
                            "va con retraso. En ambos casos el track record no puede crecer.")
                    else:
                        st.error(
                            f"🔴 **El monitor lleva {_barras_atraso} {_unidad} sin correr.** "
                            f"Último latido: {_hb_ts.strftime('%Y-%m-%d %H:%M')} UTC "
                            f"(hace {_hb_h:.1f}h) · fuente entonces: `{_hb.get('source')}` "
                            f"· datos estancados: `{bool(_hb.get('stale'))}`.\n\n"
                            "**Qué revisar:** GitHub → *Actions* → el workflow de esta "
                            "temporalidad. El cron de Actions es *best-effort*: bajo carga "
                            "GitHub descarta corridas programadas sin avisar y sin dejarlas "
                            "en rojo, así que la ausencia de corridas es el síntoma más "
                            "probable. Un *Run workflow* manual recupera la barra y, desde "
                            "v4.2, el monitor rellena las barras que se perdió.")
                elif _barras_atraso >= 2:
                    st.error(
                        f"🔴 **El monitor lleva {_barras_atraso} {_unidad} sin escribir.** "
                        f"Última entrada: {_ult.strftime('%Y-%m-%d %H:%M')} UTC. "
                        "El track record no está creciendo y lo que ves abajo está congelado.\n\n"
                        "**Qué revisar:** en GitHub → pestaña *Actions* → el workflow de esta "
                        "temporalidad. Si la última corrida está en rojo, el detalle del paso "
                        "fallido dice la causa. Si no hay corridas recientes, GitHub puede haber "
                        "pausado el cron: basta con lanzarlo a mano una vez (*Run workflow*) "
                        "para reactivarlo.")
                elif _barras_atraso == 1:
                    st.info(f"ℹ️ Última entrada: {_ult.strftime('%Y-%m-%d %H:%M')} UTC · "
                            f"última barra cerrada: {_ult_cerrada.strftime('%Y-%m-%d %H:%M')} UTC. "
                            "Una barra de retraso: normal entre corridas programadas.")
                else:
                    st.success(f"✅ Monitor al día · última entrada "
                               f"{_ult.strftime('%Y-%m-%d %H:%M')} UTC "
                               f"(= última barra cerrada)")

                k1, k2, k3 = st.columns(3)
                with k1:
                    st.metric("Días monitoreados", len(hl),
                              f"{_n_eval} con evaluación", delta_color="off",
                              help="El primer día nunca tiene evaluación: no existía un "
                                   "forecast previo contra el que comparar.")
                with k2:
                    if _n_eval >= 30:
                        _ok = a_bool(hl['dentro_banda_95']).dropna()
                        _org = (hl['origen'] if 'origen' in hl.columns
                                else pd.Series(['vivo'] * len(hl), index=hl.index))
                        _pre = _ok[_org.reindex(_ok.index).isin(['vivo', 'vivo_recuperado'])]
                        # Titular = solo bandas PRE-REGISTRADAS (emitidas y selladas en
                        # un commit antes de conocerse el cierre). Las reconstruidas son
                        # lo que el modelo actual habria dicho, no lo que dijo.
                        _base = _pre if len(_pre) >= 30 else _ok
                        _cacc = _base.mean() * 100
                        _nrec = int(len(_ok) - len(_pre))
                        st.metric("Cobertura acumulada", f"{_cacc:.1f}%",
                                  f"n = {len(_base)} pre-registradas"
                                  + (f" · {_nrec} reconstruidas aparte" if _nrec else ""),
                                  delta_color="off",
                                  help="Solo cuentan las bandas emitidas antes de conocerse "
                                       "el resultado. Las filas con origen=reconstruido se "
                                       "excluyen del titular porque no estaban pre-registradas.")
                    elif _n_eval > 0:
                        _dentro = int(a_bool(hl['dentro_banda_95']).dropna().sum())
                        st.metric("Dentro de banda", f"{_dentro} de {_n_eval}",
                                  "muestra aún corta", delta_color="off",
                                  help="Se necesitan ~30 días evaluados para que un porcentaje "
                                       "de cobertura signifique algo.")
                    else:
                        st.metric("Cobertura acumulada", "n/d", "sin evaluaciones aún",
                                  delta_color="off")
                with k3:
                    c90 = (hl['cobertura_rodante_90d'].dropna().iloc[-1]
                           if 'cobertura_rodante_90d' in hl and hl['cobertura_rodante_90d'].notna().any()
                           else None)
                    if _n_eval >= 30 and c90 is not None:
                        st.metric("Cobertura rodante 90d", f"{c90:.0f}%",
                                  "alerta si <88%", delta_color="off")
                    else:
                        st.metric("Cobertura rodante 90d", "—",
                                  f"faltan {max(0, 30 - _n_eval)} días evaluados",
                                  delta_color="off",
                                  help="El track record en vivo empieza a ser interpretable "
                                       "hacia los 30 días y concluyente hacia los 90.")
                p = hl.tail(120)
                figt = go.Figure()
                if {'banda_lo_95', 'banda_hi_95'}.issubset(p.columns):
                    figt.add_trace(go.Scatter(x=p['fecha'], y=p['banda_hi_95'], name='Techo emitido',
                                              line=dict(color=COLOR_CI_BOOTSTRAP, width=2)))
                    figt.add_trace(go.Scatter(x=p['fecha'], y=p['banda_lo_95'], name='Piso emitido',
                                              line=dict(color=COLOR_CI_BOOTSTRAP, width=2),
                                              fill='tonexty', fillcolor=COLOR_CI_FILL))
                figt.add_trace(go.Scatter(x=p['fecha'], y=p['cierre'], name='Cierre real',
                                          line=dict(color=COLOR_ACTUAL, width=2)))
                if 'dentro_banda_95' in p.columns:
                    out = p[a_bool(p['dentro_banda_95']) == False]  # noqa: E712
                    if len(out):
                        figt.add_trace(go.Scatter(x=out['fecha'], y=out['cierre'], mode='markers',
                                                  name='Fuera de banda',
                                                  marker=dict(color='#FF4444', size=9, symbol='x')))
                figt.update_layout(
                    **estilo_grafico(alto=460, y_titulo='Precio (USD)', y_formato='$,.0f'),
                    xaxis=dict(title='', showgrid=True, gridcolor=REJILLA,
                               **ejes_tiempo(len(p))))
                st.plotly_chart(figt, use_container_width=True)
                st.dataframe(hl.tail(15).iloc[::-1], use_container_width=True, hide_index=True)

else:
    if st.session_state.get('listo'):
        # Estado inconsistente (p. ej. tras un redespliegue): se descarta.
        st.session_state['listo'] = False
        st.info("La sesión se reinició tras una actualización de la app. "
                "Pulsa **Generar bandas** para recalcular.")

    st.markdown("""
    ### Qué hace esta herramienta

    **BTC Risk Bands** publica el rango probable del precio de Bitcoin, con la cobertura
    de ese rango medida y verificable. No pronostica dirección.

    - **Bandas de riesgo** — presupuesto para dimensionar posición y colocar stops
    - **Volatilidad esperada** — motor HAR-RV, el modelo estándar en pronóstico de volatilidad
    - **Regímenes** — quiebres estructurales y deriva del régimen vigente
    - **Contexto técnico** — medias, RSI, MACD y ATR, descriptivos, nunca como señal
    - **Track record auditable** — sellado con commits diarios en el repositorio

    **Lo que NO hace:** no promete ventaja direccional. Doce experimentos con protocolo
    anti-sesgo (holdout bloqueado, test anti-leakage con control positivo, walk-forward con
    costos, baselines obligatorios) no lograron demostrarla — y el producto se construyó
    sobre esa evidencia, no a pesar de ella.

    👈 Pulsa **Generar bandas** en el panel lateral.
    """)

st.markdown("---")
st.caption("© 2026 H&A DataLab Solutions SPA · Hinds-Analytics.com · "
           "Motor HAR-RV · Solo con fines informativos, no es asesoría financiera.")
