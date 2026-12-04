import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.image as mpimg
import tensorflow as tf
from tensorflow import keras
from scipy.ndimage import gaussian_filter
import os
import platform
import re
import glob
import altair as alt
import datetime
import joblib
import networkx as nx
import math
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.patheffects as PathEffects

# --- [AI 및 ML 라이브러리 체크] ---
try:
    import google.generativeai as genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

try:
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

# --- [1. 기본 설정 및 다크모드 폰트] ---
st.set_page_config(page_title="Retail Spatial Analytics", layout="wide")

alt.theme.enable('dark')
plt.style.use('dark_background')

if platform.system() == 'Windows':
    plt.rc('font', family='Malgun Gothic')
elif platform.system() == 'Darwin':
    plt.rc('font', family='AppleGothic')
else:
    font_path = '/usr/share/fonts/truetype/nanum/NanumGothic.ttf'
    if os.path.exists(font_path):
        fm.fontManager.addfont(font_path)
        font_name = fm.FontProperties(fname=font_path).get_name()
        plt.rc('font', family=font_name)
    else:
        plt.rc('font', family='NanumGothic')
plt.rcParams['axes.unicode_minus'] = False

custom_css = """
<style>
    .stApp { background-color: #0F172A; color: #F8FAFC; }
    [data-testid="stSidebar"] { background-color: #020617 !important; border-right: 1px solid #1E293B; }
    [data-testid="stSidebar"] * { color: #F8FAFC !important; }
    h1, h2, h3, h4 { color: #F8FAFC !important; font-weight: 700 !important; letter-spacing: -0.5px; }
    p, span, div { color: #CBD5E1; }
    [data-testid="stMetric"], [data-testid="stVerticalBlockBorderWrapper"], div[data-testid="stContainer"] { 
        background-color: #1E293B !important; padding: 20px; border-radius: 8px; box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.4); border: 1px solid #334155 !important; text-align: center; 
    }
    [data-testid="stMetricLabel"] { font-size: 14px; color: #94A3B8 !important; font-weight: 500; }
    [data-testid="stMetricValue"] { font-size: 32px; color: #38BDF8 !important; font-weight: 700; }
    .stTabs [data-baseweb="tab-list"] { gap: 20px; }
    .stTabs [data-baseweb="tab"] { font-size: 16px; font-weight: 600; color: #64748B; padding: 10px 20px; }
    .stTabs [aria-selected="true"] { color: #38BDF8; border-bottom-color: #38BDF8; }
    div[data-baseweb="popover"] > div, ul[data-baseweb="menu"] { background-color: #1E293B !important; border: 1px solid #334155 !important; }
    li[role="option"] { background-color: #1E293B !important; color: #F8FAFC !important; }
    li[role="option"]:hover, li[aria-selected="true"] { background-color: #334155 !important; color: #38BDF8 !important; }
    div[data-baseweb="select"] > div { background-color: #0F172A !important; border-color: #334155 !important; color: #F8FAFC !important; }
    div[data-baseweb="select"] span { color: #F8FAFC !important; }
    [data-testid="stExpander"] { background-color: #1E293B; border: 1px solid #334155; border-radius: 8px; }
    [data-testid="stExpander"] summary p { font-weight: 600; color: #38BDF8; }
    /* ✨ 사이드바 그룹 네비게이션 */
    .nav-section { font-size: 11px; font-weight: 600; letter-spacing: 1.8px; color: #64748B !important; margin: 22px 0 8px 2px; padding-bottom: 6px; border-bottom: 1px solid #1E293B; text-transform: uppercase; }
    [data-testid="stSidebar"] button[kind="secondary"], [data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {
        background: transparent !important; border: 1px solid transparent !important; justify-content: flex-start !important;
        text-align: left !important; padding: 8px 12px !important; border-radius: 4px !important; font-weight: 400 !important;
    }
    [data-testid="stSidebar"] button[kind="secondary"]:hover, [data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {
        background: #1E293B !important; border-color: #334155 !important;
    }
    [data-testid="stSidebar"] button[kind="primary"], [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
        background: #1E293B !important; border: 1px solid transparent !important;
        border-left: 3px solid #38BDF8 !important; justify-content: flex-start !important; text-align: left !important;
        padding: 8px 12px !important; border-radius: 4px !important; font-weight: 600 !important;
    }
    [data-testid="stSidebar"] button p { text-align: left !important; width: 100%; }
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

ZONES = {
    '행사(1)': {'x_min': 489, 'x_max': 528, 'y_min': 301, 'y_max': 374}, '문구(1)': {'x_min': 528, 'x_max': 587, 'y_min': 303, 'y_max': 372},
    '장난감': {'x_min': 494, 'x_max': 560, 'y_min': 398, 'y_max': 485}, '침구': {'x_min': 420, 'x_max': 494, 'y_min': 396, 'y_max': 482},
    '보수용품': {'x_min': 239, 'x_max': 421, 'y_min': 397, 'y_max': 493}, '음료': {'x_min': 183, 'x_max': 239, 'y_min': 397, 'y_max': 452},
    '주류': {'x_min': 99,  'x_max': 183, 'y_min': 389, 'y_max': 452}, '식품코너': {'x_min': 42,  'x_max': 102, 'y_min': 313, 'y_max': 406},
    '과자': {'x_min': 127, 'x_max': 186, 'y_min': 301, 'y_max': 374}, '화장품': {'x_min': 487, 'x_max': 586, 'y_min': 163, 'y_max': 267},
    '반찬/소스': {'x_min': 302, 'x_max': 372, 'y_min': 161, 'y_max': 223}, '커피/차': {'x_min': 208, 'x_max': 285, 'y_min': 266, 'y_max': 300},
    '주방용품': {'x_min': 298, 'x_max': 393, 'y_min': 300, 'y_max': 373}, '자동차용품': {'x_min': 389, 'x_max': 415, 'y_min': 298, 'y_max': 376},
    '문구(2)': {'x_min': 420, 'x_max': 468, 'y_min': 298, 'y_max': 374}, '냉동식품': {'x_min': 128, 'x_max': 189, 'y_min': 163, 'y_max': 299},
    '퍼스널케어': {'x_min': 371, 'x_max': 469, 'y_min': 161, 'y_max': 230}, '축산': {'x_min': 59,  'x_max': 105, 'y_min': 169, 'y_max': 297},
    '수산': {'x_min': 61,  'x_max': 159, 'y_min': 73,  'y_max': 138}, '속옷': {'x_min': 463, 'x_max': 536, 'y_min': 56,  'y_max': 135},
    '스포츠': {'x_min': 603, 'x_max': 633, 'y_min': 57,  'y_max': 137}, '스포츠(2)': {'x_min': 537, 'x_max': 602, 'y_min': 57,  'y_max': 137},
    '제임스딘': {'x_min': 429, 'x_max': 451, 'y_min': 73,  'y_max': 137}, '곡물/건조식품': {'x_min': 293, 'x_max': 426, 'y_min': 71,  'y_max': 137},
    '채소/계란/과일': {'x_min': 158, 'x_max': 292, 'y_min': 81,  'y_max': 138}, '라면': {'x_min': 209, 'x_max': 305, 'y_min': 161, 'y_max': 227},
    '행사(2)': {'x_min': 207, 'x_max': 284, 'y_min': 223, 'y_max': 265}, '시리얼': {'x_min': 286, 'x_max': 307, 'y_min': 229, 'y_max': 295},
    '휴지': {'x_min': 207, 'x_max': 294, 'y_min': 302, 'y_max': 375}, '홈데코': {'x_min': 236, 'x_max': 322, 'y_min': 399, 'y_max': 493}
}

AI_ZONE_MAP = {
    # swards description / LSTM zone_col (영문) → sessions zone (한글). 복수 구역은 list.
    'Noodle': '라면',
    'Cosmetics': '화장품',
    'Stationery': '문구(1)',
    'Toy, Bed': ['장난감', '침구'],
    'Toy': '장난감',
    'Car products': '자동차용품',
    'Bath': '퍼스널케어',
    'Detergent': '주방용품',
    'Household items': '홈데코',
    'Wine, Liquor': '주류',
    'Liquor': '주류',
    'Meal kit': '식품코너',
    'Frozen food': '냉동식품',
    'Seafood': '수산',
    'Vegetable': '채소/계란/과일',
    'Fruits': '채소/계란/과일',
    'Kids snack': '과자',
    'Snack': '과자',
    'Side dishes & Sauce': '반찬/소스',
    'Grain': '곡물/건조식품',
    'Underwear': '속옷',
    'Sport': '스포츠',
    'milk products, Juice': '음료',
    'Beverage': '음료',
    # sessions에 대응 구역 없음 (비교 시 0명)
    'Checkout': None,
    'Self checkout': None,
    'Entrance': None,
    'Rest area': None,
    'Pet': None,
}

def session_zones_for_ai_zone(zone_key):
    """LSTM/XGBoost 영문 구역명 → sessions 한글 zone 이름(복수 가능)."""
    if zone_key in AI_ZONE_MAP:
        mapped = AI_ZONE_MAP[zone_key]
    else:
        mapped = zone_key
    if mapped is None:
        return []
    if isinstance(mapped, (list, tuple)):
        return list(mapped)
    return [mapped]

def ai_zone_display_name(zone_key):
    mapped = AI_ZONE_MAP.get(zone_key, zone_key)
    if mapped is None:
        return zone_key
    if isinstance(mapped, (list, tuple)):
        return '/'.join(mapped)
    return mapped

GEMINI_EXCLUDE_KEYWORDS = ('tts', 'audio', 'image', 'live', 'embedding', 'aqa', 'imagen', 'robotics', 'computer-use', 'dialog', 'learnlm')

def pick_gemini_text_model():
    """텍스트 생성이 가능한 Gemini 모델만 골라서 반환 (TTS/이미지/오디오/임베딩 모델은 제외).
    안정(stable) 버전을 우선하고, 목록 조회에 실패하면 기본값을 사용합니다."""
    default_model = 'gemini-2.5-flash'
    try:
        candidates = []
        for m in genai.list_models():
            if 'generateContent' not in m.supported_generation_methods:
                continue
            name = m.name.replace('models/', '')
            if any(k in name.lower() for k in GEMINI_EXCLUDE_KEYWORDS):
                continue
            candidates.append(name)
    except Exception:
        return default_model
    for preferred in ['gemini-2.5-flash', 'gemini-flash-latest', 'gemini-2.0-flash', 'gemini-1.5-flash']:
        if preferred in candidates:
            return preferred
    for kw in ('flash', 'pro'):
        stable = [c for c in candidates if kw in c.lower() and 'preview' not in c.lower() and 'exp' not in c.lower()]
        if stable:
            return stable[0]
        loose = [c for c in candidates if kw in c.lower()]
        if loose:
            return loose[0]
    return candidates[0] if candidates else default_model

@st.cache_data
def load_all_sessions():
    files = glob.glob("Zone_Visit_Sessions*.*") + glob.glob("sessions_compressed.*")
    files = [f for f in files if f.endswith('.parquet') or f.endswith('.csv')]
    if not files: return None
    dfs = []
    for f in files:
        try:
            df = pd.read_parquet(f) if f.endswith('.parquet') else pd.read_csv(f)
            match = re.search(r'(\d{4})[-_](\d{1,2})[-_](\d{1,2})', f)
            if match:
                y, m, d = match.groups()
                df['date'] = f"{y}-{int(m):02d}-{int(d):02d}"
            dfs.append(df)
        except: pass
    return pd.concat(dfs, ignore_index=True) if dfs else None

@st.cache_data
def load_weather():
    weather_dict = {}
    if os.path.exists("Day_Weather_Enhanced.csv"):
        try:
            df_w = pd.read_csv("Day_Weather_Enhanced.csv")
            for index, row in df_w.iterrows():
                date_str = str(row['Date']).strip()
                weather = str(row['Weather']).strip()
                # ⭐ [핵심 수정] '일(Day)' 숫자 대신 '2025-10-01' 전체를 고유 키값으로 사용합니다!
                weather_dict[date_str] = f"{date_str} [{weather}]"
        except: pass
    return weather_dict

@st.cache_data
def load_os_summary():
    if os.path.exists("os_summary.csv"):
        try:
            return pd.read_csv("os_summary.csv")
        except:
            return None
    return None

@st.cache_data
def load_weather_df():
    if os.path.exists("Day_Weather_Enhanced.csv"):
        try:
            df_w = pd.read_csv("Day_Weather_Enhanced.csv")
            df_w['Date'] = df_w['Date'].astype(str).str.strip()
            df_w['Weather'] = df_w['Weather'].astype(str).str.strip()
            return df_w
        except:
            return None
    return None

def normalize_date_str(d_str):
    d_str = str(d_str).strip()
    match = re.search(r'(\d{4})[-_./](\d{1,2})[-_./](\d{1,2})', d_str)
    if match:
        y, m, d = match.groups()
        return f"{y}-{int(m):02d}-{int(d):02d}"
    nums = re.findall(r'\d+', d_str)
    if nums:
        return f"2025-10-{int(nums[-1]):02d}"
    return d_str

def attach_weather_to_sessions(df_sessions, df_weather):
    if df_sessions is None or df_weather is None or df_sessions.empty:
        return None
    weather_map = {normalize_date_str(row['Date']): row['Weather'] for _, row in df_weather.iterrows()}
    df = df_sessions.copy()
    df['weather'] = df['date'].apply(lambda x: weather_map.get(normalize_date_str(x), 'Unknown'))
    return df

def weather_label_matches(raw_weather, target_weather):
    """'Snow' vs 'Snowy'처럼 원본 CSV 표기가 UI 옵션과 다를 수 있어
    대소문자 무시 + 어근(root) 포함 여부로 유연하게 비교합니다."""
    if raw_weather is None or target_weather is None:
        return False
    r = str(raw_weather).strip().lower()
    t = str(target_weather).strip().lower()
    if r == t:
        return True
    r_root = r[:-1] if r.endswith('y') else r
    t_root = t[:-1] if t.endswith('y') else t
    return r_root == t_root or t_root in r or r_root in t

def get_condition_matched_hourly_ratio(trend_df, df_weather, target_weather, is_weekend_target):
    """미래 예측 조건(요일유형 + 날씨)과 가장 유사한 과거 날짜들만 골라
    시간대별 방문객 비율(합=1) 곡선을 만듭니다. 매칭되는 과거 데이터가 없으면
    조건을 단계적으로 완화(날씨만 → 요일유형만 → 전체 평균)합니다."""
    df = trend_df.copy()
    if df_weather is not None and not df_weather.empty:
        weather_map = {normalize_date_str(row['Date']): row['Weather'] for _, row in df_weather.iterrows()}
        df['weather'] = df['date'].apply(lambda x: weather_map.get(normalize_date_str(x), 'Unknown'))
    else:
        df['weather'] = 'Unknown'

    def weekday_flag(date_str):
        try:
            return 1 if pd.to_datetime(normalize_date_str(date_str)).dayofweek >= 5 else 0
        except Exception:
            return None

    df['is_weekend'] = df['date'].apply(weekday_flag)
    df['weather_hit'] = df['weather'].apply(lambda w: weather_label_matches(w, target_weather))

    subset = df[df['weather_hit'] & (df['is_weekend'] == is_weekend_target)]
    match_level = "요일유형+날씨 일치"
    if subset.empty:
        subset = df[df['weather_hit']]
        match_level = "날씨만 일치"
    if subset.empty:
        subset = df[df['is_weekend'] == is_weekend_target]
        match_level = "요일유형만 일치"
    if subset.empty:
        subset = df
        match_level = "전체 평균 (유사 조건 데이터 없음)"

    matched_days = subset['date'].nunique()
    ratio = subset.groupby('time_str')['visitors'].sum()
    if ratio.sum() > 0:
        ratio = ratio / ratio.sum()
    return ratio, match_level, matched_days

def dedupe_consecutive_zones(zones):
    if not zones:
        return []
    result = [zones[0]]
    for z in zones[1:]:
        if z != result[-1]:
            result.append(z)
    return result

def build_journey_sequences(df, path_length=4):
    """고객·날짜별 방문 구역을 시간순 정렬 후 연속 중복 제거, path_length 길이로 자릅니다.
    같은 고객이라도 다른 날짜 방문은 각각 별도 동선으로 집계합니다."""
    if df is None or df.empty or 'zone' not in df.columns:
        return pd.DataFrame(columns=['real_user_id', 'path_tuple', 'path_str', 'count'])

    group_cols = ['real_user_id']
    if 'date' in df.columns:
        group_cols.append('date')

    sort_cols = list(group_cols)
    if 'enter_time' in df.columns:
        sort_cols.append('enter_time')

    rows = []
    for _, group in df.sort_values(sort_cols).groupby(group_cols, sort=False):
        zones = dedupe_consecutive_zones(group['zone'].tolist())
        if len(zones) < 2:
            continue
        clipped = tuple(zones[:path_length])
        rows.append({
            'real_user_id': group['real_user_id'].iloc[0],
            'path_tuple': clipped,
            'path_str': ' → '.join(clipped),
            'path_len': len(clipped),
        })

    if not rows:
        return pd.DataFrame(columns=['real_user_id', 'path_tuple', 'path_str', 'path_len', 'count'])

    journey_df = pd.DataFrame(rows)
    path_counts = (
        journey_df.groupby(['path_tuple', 'path_str', 'path_len'])
        .size()
        .reset_index(name='count')
        .sort_values('count', ascending=False)
    )
    return path_counts

def paths_to_step_links(path_stats):
    """Top 경로들을 Sankey/플로우용 source-target-value 링크로 변환."""
    links = []
    for _, row in path_stats.iterrows():
        path = row['path_tuple']
        count = row['count']
        for i in range(len(path) - 1):
            links.append({
                'step_from': i + 1,
                'step_to': i + 2,
                'source': path[i],
                'target': path[i + 1],
                'source_label': f"{path[i]} (Step {i + 1})",
                'target_label': f"{path[i + 1]} (Step {i + 2})",
                'value': count,
            })
    if not links:
        return pd.DataFrame(columns=['source_label', 'target_label', 'value', 'source', 'target', 'step_from', 'step_to'])
    link_df = pd.DataFrame(links).groupby(
        ['source_label', 'target_label', 'source', 'target', 'step_from', 'step_to'], as_index=False
    )['value'].sum()
    return link_df.sort_values('value', ascending=False)

df_all = load_all_sessions()
weather_info = load_weather()
df_weather = load_weather_df()
df_os = load_os_summary()

def safe_date_match(val, target):
    # 어떤 형태의 날짜든 완벽하게 'YYYY-MM-DD'로 변환해서 비교하는 궁극의 함수
    def normalize(d_str):
        d_str = str(d_str).strip()
        # 1. 2025-11-01, 2025/11/01, 2025.11.1 등 모든 형태 찾기
        match = re.search(r'(\d{4})[-_./](\d{1,2})[-_./](\d{1,2})', d_str)
        if match:
            y, m, d = match.groups()
            return f"{y}-{int(m):02d}-{int(d):02d}"
        # 2. 만약 '1', '2' 처럼 일(Day) 숫자만 적혀있다면 옛날 10월 데이터로 간주
        nums = re.findall(r'\d+', d_str)
        if nums:
            return f"2025-10-{int(nums[-1]):02d}"
        return d_str
        
    return normalize(val) == normalize(target)

def sort_date_smart(d):
    nums = re.findall(r'\d+', str(d))
    if not nums: return 99999999
    if len(nums) >= 3: return int(f"{nums[0]}{int(nums[1]):02d}{int(nums[2]):02d}")
    return int(nums[-1])

def format_date_option(d):
    if d == "All Dates (Cumulative)": return d
    # ⭐ [핵심 수정] 전체 날짜 문자열로 딕셔너리에서 바로 날씨를 찾아옵니다!
    return weather_info.get(str(d).strip(), str(d))

st.sidebar.title("Spatial Analytics")

# ✨ 카테고리별 그룹 네비게이션 (섹션 구분 + 아이콘)
NAV_GROUPS = [
    ("Analytics", [
        "Traffic Summary", "Customer Persona", "Weather Impact", "Journey Paths", "Heatmap Analysis",
    ]),
    ("AI Operations", [
        "Demand Forecast", "AI 맞춤 조건 시뮬레이터", "Layout Simulator", "LLM Assistant",
    ]),
    ("Sensors", [
        "Sensor Map",
    ]),
]

if 'nav_menu' not in st.session_state:
    st.session_state['nav_menu'] = "Traffic Summary"

def _set_nav(name):
    st.session_state['nav_menu'] = name

for group_title, items in NAV_GROUPS:
    st.sidebar.markdown(f"<div class='nav-section'>{group_title}</div>", unsafe_allow_html=True)
    for name in items:
        st.sidebar.button(
            name, key=f"nav_{name}", use_container_width=True,
            type="primary" if st.session_state['nav_menu'] == name else "secondary",
            on_click=_set_nav, args=(name,),
        )

menu = st.session_state['nav_menu']

if menu == "Traffic Summary":
    st.title("Traffic Summary")
    
    if df_all is not None and 'date' in df_all.columns:
        available_dates = sorted(df_all['date'].unique().tolist(), key=sort_date_smart)
        tab1, tab2 = st.tabs(["Single Date Analysis", "Multi-Date Comparison"])
        
        with tab1:
            selected_date = st.selectbox("Select Date:", ["All Dates (Cumulative)"] + available_dates, format_func=format_date_option)
            if selected_date == "All Dates (Cumulative)":
                filtered_df = df_all
            else:
                filtered_df = df_all[df_all['date'].apply(lambda x: safe_date_match(x, selected_date))]
                
            if not filtered_df.empty:
                total_users = df_all.groupby('date')['real_user_id'].nunique().sum() if selected_date == "All Dates (Cumulative)" else filtered_df['real_user_id'].nunique()
                col1, col2, col3 = st.columns(3)
                total_stays = filtered_df['stay_sec'].sum() / 3600
                top_zone = filtered_df['zone'].value_counts().index[0]
                col1.metric("Total Visitors", f"{total_users:,.0f}")
                col2.metric("Total Dwell Time (Hrs)", f"{total_stays:,.0f}")
                col3.metric("Top Zone", top_zone)
                
                if df_os is not None:
                    if selected_date == "All Dates (Cumulative)":
                        android_count = df_os[df_os['os'] == 'Android']['count'].sum()
                        iphone_count = df_os[df_os['os'] == 'iPhone']['count'].sum()
                    else:
                        os_filtered = df_os[df_os['date'].apply(lambda x: safe_date_match(x, selected_date))]
                        android_count = os_filtered[os_filtered['os'] == 'Android']['count'].sum()
                        iphone_count = os_filtered[os_filtered['os'] == 'iPhone']['count'].sum()
                        
                    total_os = android_count + iphone_count
                    if total_os > 0:
                        android_pct = (android_count / total_os) * 100
                        iphone_pct = (iphone_count / total_os) * 100
                        
                        st.markdown("<br>#### Device OS Distribution", unsafe_allow_html=True)
                        st.markdown(f"""
                        <div style="background-color: #1E293B; padding: 15px 25px; border-radius: 8px; border: 1px solid #334155; margin-bottom: 10px;">
                            <div style="display: flex; justify-content: space-between; margin-bottom: 8px;">
                                <span style="color: #38BDF8; font-weight: 700; font-size: 15px;">🤖 Android {android_pct:.1f}% <span style="color:#94A3B8; font-weight:500;">({int(android_count):,})</span></span>
                                <span style="color: #F8FAFC; font-weight: 700; font-size: 15px;">🍏 iPhone {iphone_pct:.1f}% <span style="color:#94A3B8; font-weight:500;">({int(iphone_count):,})</span></span>
                            </div>
                            <div style="width: 100%; background-color: #334155; border-radius: 10px; height: 14px; display: flex; overflow: hidden; box-shadow: inset 0 1px 3px rgba(0,0,0,0.2);">
                                <div style="width: {android_pct}%; background-color: #38BDF8; height: 100%; transition: width 0.5s ease-in-out;"></div>
                                <div style="width: {iphone_pct}%; background-color: #F8FAFC; height: 100%; transition: width 0.5s ease-in-out;"></div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                
                st.markdown("<br>#### Time-Series Traffic (Advanced Trend Analysis)", unsafe_allow_html=True)
                try:
                    trend_df = pd.read_csv("time_trend_light.csv")
                    if selected_date == "All Dates (Cumulative)":
                        plot_data = trend_df.groupby('time_str')['visitors'].sum().reset_index()
                        y_title = 'Total Visitors'
                    else:
                        plot_data = trend_df[trend_df['date'].apply(lambda x: safe_date_match(x, selected_date))]
                        y_title = 'Concurrent Visitors'
                    
                    if not plot_data.empty:
                        base_date = pd.to_datetime("2026-01-01")
                        plot_data['Time'] = pd.to_datetime(base_date.strftime('%Y-%m-%d') + ' ' + plot_data['time_str'])
                        plot_data['Trend'] = plot_data['visitors'].rolling(window=3, min_periods=1).mean()
                        
                        peak_row = plot_data.loc[plot_data['visitors'].idxmax()]
                        peak_time = peak_row['Time']
                        peak_val = peak_row['visitors']

                        area_chart = alt.Chart(plot_data).mark_area(
                            interpolate='monotone', color='#38BDF8', opacity=0.15
                        ).encode(
                            x=alt.X('Time:T', title='Time', axis=alt.Axis(format='%H:%M', grid=True, gridColor='#475569', gridDash=[4, 4], gridWidth=0.8, tickCount=15, domainColor='#334155')),
                            y=alt.Y('visitors:Q', title=y_title, axis=alt.Axis(gridColor='#334155', domainColor='#334155'))
                        )
                        
                        line_chart = alt.Chart(plot_data).mark_line(
                            interpolate='monotone', color='#38BDF8', strokeWidth=3.5
                        ).encode(
                            x='Time:T', y='Trend:Q',
                            tooltip=[alt.Tooltip('Time:T', format='%H:%M', title='Time'), alt.Tooltip('visitors:Q', title='Raw Visitors'), alt.Tooltip('Trend:Q', format='.1f', title='Trend (Avg)')]
                        )
                        
                        peak_point = alt.Chart(pd.DataFrame({'Time': [peak_time], 'visitors': [peak_val]})).mark_circle(
                            size=120, color='#F43F5E', opacity=1
                        ).encode(x='Time:T', y='visitors:Q')
                        
                        peak_text = alt.Chart(pd.DataFrame({'Time': [peak_time], 'visitors': [peak_val]})).mark_text(
                            align='left', baseline='middle', dx=12, dy=-12, color='#F43F5E', fontSize=14, fontWeight='bold', text=f'🔥 Peak: {peak_val:.0f}'
                        ).encode(x='Time:T', y='visitors:Q')
                        
                        final_combo_chart = (area_chart + line_chart + peak_point + peak_text).properties(height=350)
                        st.altair_chart(final_combo_chart, use_container_width=True)
                except Exception as e: 
                    st.error(f"Chart Render Error: {e}")
                
                # Zone Performance (Magic Quadrant)
                st.markdown("<br>#### Zone Performance (Magic Quadrant)", unsafe_allow_html=True)
                with st.spinner("Calculating True Dwell Times..."):
                    
                    MIN_STAY_SEC = 30 
                    
                    if 'stay_sec' in filtered_df.columns:
                        user_zone_duration = filtered_df.groupby(['zone', 'real_user_id'])['stay_sec'].sum().reset_index()
                        total_visitors = user_zone_duration.groupby('zone')['real_user_id'].nunique().reset_index(name='Visitors')
                        true_dwellers = user_zone_duration[user_zone_duration['stay_sec'] >= MIN_STAY_SEC]
                        true_dwell_time = true_dwellers.groupby('zone').agg(
                            Avg_Dwell_Time=('stay_sec', lambda x: x.quantile(0.9) / 60.0) 
                        ).reset_index()
                        
                        zone_stats = pd.merge(total_visitors, true_dwell_time, on='zone', how='left')
                        zone_stats['Avg_Dwell_Time'] = zone_stats['Avg_Dwell_Time'].fillna(0)
                        
                    else:
                        zone_user_stats = filtered_df.groupby(['zone', 'real_user_id']).size().reset_index(name='log_count')
                        zone_user_stats['dwell_time_min'] = (zone_user_stats['log_count'] * 10) / 60.0 
                        total_visitors = zone_user_stats.groupby('zone')['real_user_id'].nunique().reset_index(name='Visitors')
                        true_dwellers = zone_user_stats[zone_user_stats['dwell_time_min'] >= (MIN_STAY_SEC / 60.0)]
                        true_dwell_time = true_dwellers.groupby('zone').agg(
                            Avg_Dwell_Time=('dwell_time_min', lambda x: x.quantile(0.9))
                        ).reset_index()
                        
                        zone_stats = pd.merge(total_visitors, true_dwell_time, on='zone', how='left')
                        zone_stats['Avg_Dwell_Time'] = zone_stats['Avg_Dwell_Time'].fillna(0)

                    if not zone_stats.empty:
                        avg_vis = zone_stats['Visitors'].mean()
                        avg_dwell = zone_stats['Avg_Dwell_Time'].mean()
                        
                        scatter = alt.Chart(zone_stats).mark_circle(size=250, opacity=0.8, color='#8B5CF6').encode(
                            x=alt.X('Visitors:Q', title='Unique Visitors ', scale=alt.Scale(zero=False), axis=alt.Axis(gridColor='#334155', domainColor='#334155')),
                            y=alt.Y('Avg_Dwell_Time:Q', title='True Dwell Time [Min] ', scale=alt.Scale(zero=False), axis=alt.Axis(gridColor='#334155', domainColor='#334155')),
                            tooltip=['zone', 'Visitors', alt.Tooltip('Avg_Dwell_Time:Q', format='.1f', title='True Dwell Time (Min)')]
                        )
                        
                        text = scatter.mark_text(
                            align='left', baseline='middle', dx=12, color='#F8FAFC', fontSize=12, fontWeight=600
                        ).encode(text='zone')
                        
                        hline = alt.Chart(pd.DataFrame({'y': [avg_dwell]})).mark_rule(color='#F43F5E', strokeDash=[4,4], strokeWidth=1.5).encode(y='y:Q')
                        vline = alt.Chart(pd.DataFrame({'x': [avg_vis]})).mark_rule(color='#F43F5E', strokeDash=[4,4], strokeWidth=1.5).encode(x='x:Q')
                        
                        quadrant_chart = (scatter + text + hline + vline).properties(height=450)
                        st.altair_chart(quadrant_chart, use_container_width=True)

                st.markdown("<br>#### 🌊 Advanced Customer Flow Map", unsafe_allow_html=True)
                
                col_map_1, col_map_2, col_map_3 = st.columns([1, 1, 1.5])
                with col_map_1:
                    flow_limit = st.slider("보여줄 핵심 동선 개수 (Top N)", min_value=5, max_value=100, value=25, step=5)
                with col_map_2:
                    focus_zone = st.selectbox("🎯 집중 분석 구역 선택", ["전체 보기"] + list(ZONES.keys()))
                with col_map_3:
                    st.info("💡 구역을 선택하면 해당 구역의 동선만 타오르듯 강조되며, 배경 도면이 더욱 밝게 표시됩니다.")

                with st.spinner("Rendering interactive flow map..."):
                    flow_df = filtered_df.copy()
                    if 'next_zone' not in flow_df.columns and 'enter_time' in flow_df.columns:
                        flow_df = flow_df.sort_values(['real_user_id', 'enter_time'])
                        flow_df['next_zone'] = flow_df.groupby('real_user_id')['zone'].shift(-1)
                    
                    if 'next_zone' in flow_df.columns:
                        flow_df = flow_df.dropna(subset=['next_zone'])
                        flow_df = flow_df[flow_df['zone'] != flow_df['next_zone']]
                        flow_counts = flow_df.groupby(['zone', 'next_zone']).size().reset_index(name='weight')
                        
                        if not flow_counts.empty:
                            if focus_zone == "전체 보기":
                                top_flows = flow_counts.sort_values('weight', ascending=False).head(flow_limit)
                            else:
                                global_top = flow_counts.sort_values('weight', ascending=False).head(flow_limit)
                                focus_flows = flow_counts[(flow_counts['zone'] == focus_zone) | (flow_counts['next_zone'] == focus_zone)].sort_values('weight', ascending=False).head(flow_limit)
                                top_flows = pd.concat([global_top, focus_flows]).drop_duplicates(subset=['zone', 'next_zone'])
                            
                            zone_popularity = filtered_df['zone'].value_counts().to_dict()
                            
                            G = nx.DiGraph()
                            for zone_name in ZONES.keys(): G.add_node(zone_name)
                            for _, row in top_flows.iterrows(): G.add_edge(row['zone'], row['next_zone'], weight=row['weight'])
                            
                            pos = {node: ((ZONES[node]['x_min']+ZONES[node]['x_max'])/2, (ZONES[node]['y_min']+ZONES[node]['y_max'])/2) if node in ZONES else (331, 250) for node in G.nodes()}
                            
                            fig_flow, ax_flow = plt.subplots(figsize=(12, 9), dpi=150)
                            fig_flow.patch.set_facecolor('#0F172A')
                            ax_flow.set_facecolor('#0F172A')
                            
                            img_path = 'map_image.jpg'
                            try:
                                img = mpimg.imread(img_path)
                                ax_flow.imshow(img, extent=[0, 663, 500, 0], alpha=0.85)
                            except: 
                                ax_flow.set_xlim(0, 663); ax_flow.set_ylim(500, 0); ax_flow.invert_yaxis()
                            
                            max_pop = max(list(zone_popularity.values())) if zone_popularity.values() else 1
                            max_weight = max([G[u][v]['weight'] for u, v in G.edges()]) if G.edges() else 1
                            
                            custom_colors = ["#1E293B", "#38BDF8", "#F59E0B", "#F43F5E"]
                            cmap_custom = mcolors.LinearSegmentedColormap.from_list("custom_flow", custom_colors)
                            norm = mcolors.Normalize(vmin=0, vmax=max_weight)
                            
                            node_sizes = [(zone_popularity.get(node, 0) / max_pop) * 2000 + 200 for node in G.nodes()]
                            
                            rgba_colors = []
                            for u, v in G.edges():
                                weight = G[u][v]['weight']
                                rgba = list(cmap_custom(norm(weight))) 
                                
                                if focus_zone != "전체 보기":
                                    if u == focus_zone or v == focus_zone:
                                        rgba[3] = 0.95 # ✨ [개선] 진하게 수정
                                    else:
                                        rgba = [0.4, 0.4, 0.4, 0.15] 
                                else:
                                    rgba[3] = 0.95 # ✨ [개선] 화살표 색을 진하게 고정
                                rgba_colors.append(rgba)
                            
                            node_colors = []
                            for node in G.nodes():
                                if focus_zone != "전체 보기":
                                    if node == focus_zone:
                                        node_colors.append('#FBBF24') 
                                    elif G.has_edge(focus_zone, node) or G.has_edge(node, focus_zone):
                                        node_colors.append('#0EA5E9') 
                                    else:
                                        node_colors.append('#1E293B') 
                                else:
                                    node_colors.append('#0EA5E9' if zone_popularity.get(node, 0) > (max_pop * 0.3) else '#334155')

                            # ✨ [개선] 선의 두께(width)를 조금 더 굵게 상향 조정
                            edge_widths = [(G[u][v]['weight'] / max_weight) * 7 + 1.5 for u, v in G.edges()]
                            
                            nx.draw_networkx_nodes(G, pos, ax=ax_flow, node_size=node_sizes, node_color=node_colors, edgecolors='#F8FAFC', linewidths=1.2, alpha=0.95)
                            nx.draw_networkx_edges(G, pos, ax=ax_flow, width=edge_widths, edge_color=rgba_colors, arrowsize=18, connectionstyle='arc3,rad=0.2')
                            
                            labels = nx.draw_networkx_labels(G, pos, ax=ax_flow, font_family=plt.rcParams['font.family'], font_size=10, font_weight='bold', font_color='#F8FAFC')
                            
                            for _, text_obj in labels.items():
                                text_obj.set_path_effects([PathEffects.withStroke(linewidth=3, foreground='#020617')])
                            
                            ax_flow.axis('off')
                            st.pyplot(fig_flow, facecolor='#0F172A')

                st.markdown("<br>#### Basket & Cross-Visitation Analysis", unsafe_allow_html=True)
                with st.spinner("Calculating Cross-Visitation..."):
                    unique_visits = filtered_df.drop_duplicates(subset=['real_user_id', 'zone'])
                    user_zone_matrix = pd.crosstab(unique_visits['real_user_id'], unique_visits['zone'])
                    co_matrix = user_zone_matrix.T.dot(user_zone_matrix)
                    
                    for z in co_matrix.columns:
                        co_matrix.loc[z, z] = 0

                    df_melted = co_matrix.reset_index().melt(id_vars='zone', var_name='Target Zone', value_name='Co-Visitors')
                    df_melted = df_melted[df_melted['Co-Visitors'] > 0]

                    if not df_melted.empty:
                        heatmap = alt.Chart(df_melted).mark_rect().encode(
                            x=alt.X('Target Zone:N', title='동시 방문 구역 (함께 간 곳)', axis=alt.Axis(labelAngle=-45, gridColor='#334155', domainColor='#334155', labelOverlap=False)),
                            y=alt.Y('zone:N', title='기준 구역 (시작점)', axis=alt.Axis(gridColor='#334155', domainColor='#334155', labelOverlap=False)),
                            color=alt.Color('Co-Visitors:Q', scale=alt.Scale(scheme='purples'), legend=alt.Legend(title="동시 방문자 수")),
                            tooltip=[
                                alt.Tooltip('zone:N', title='기준 구역'), 
                                alt.Tooltip('Target Zone:N', title='동시 방문 구역'), 
                                alt.Tooltip('Co-Visitors:Q', title='겹친 방문객 수', format=',.0f')
                            ]
                        ).properties(height=600)
                        
                        st.altair_chart(heatmap, use_container_width=True)
                        
                        with st.expander("💡 Tip"):
                            st.markdown("""
                            - **색상의 의미:** 색상이 진한 보라색일수록 두 구역을 함께 방문한 고객이 많다는 뜻입니다.
                            - **인사이트 도출:** 비 오는 날짜를 선택했을 때 특정 상품군(예: 라면-주류)의 색상이 짙어진다면, 해당 조합의 묶음 할인을 기획하거나 매대를 가깝게 배치하여 크로스셀링(Cross-selling)을 유도할 수 있습니다.
                            - **대각선 빈칸:** 같은 구역(예: 라면-라면)이 만나는 곳은 데이터 방해를 막기 위해 의도적으로 제외(0) 처리되었습니다.
                            """)
                    else:
                        st.info("해당 날짜에 겹치는 방문 데이터가 없습니다.")

            else: st.info("No data available for the selected parameters.")

        with tab2:
            default_selections = available_dates[:2] if len(available_dates) >= 2 else available_dates
            selected_multi_dates = st.multiselect(
                "Select Dates to Compare:", 
                available_dates, 
                default=default_selections,
                format_func=format_date_option
            )
            
            if selected_multi_dates:
                try:
                    trend_df = pd.read_csv("time_trend_light.csv")
                    def is_in_multi(val, targets):
                        for t in targets:
                            if safe_date_match(val, t): return True
                        return False
                        
                    plot_data_multi = trend_df[trend_df['date'].apply(lambda x: is_in_multi(x, selected_multi_dates))].copy()
                    
                    if not plot_data_multi.empty:
                        plot_data_multi['Label'] = plot_data_multi['date'].apply(lambda x: format_date_option(x))
                        base_date = pd.to_datetime("2026-01-01")
                        plot_data_multi['Time'] = pd.to_datetime(base_date.strftime('%Y-%m-%d') + ' ' + plot_data_multi['time_str'])
                        
                        plot_data_multi['Trend'] = plot_data_multi.groupby('date')['visitors'].transform(lambda x: x.rolling(window=3, min_periods=1).mean())
                        
                        hover = alt.selection_point(fields=['Time'], nearest=True, on='mouseover', empty=False)
                        legend_click = alt.selection_point(fields=['Label'], bind='legend')

                        base = alt.Chart(plot_data_multi).encode(
                            x=alt.X('Time:T', title='Time', axis=alt.Axis(format='%H:%M', grid=True, gridColor='#475569', gridDash=[4, 4], gridWidth=0.8, tickCount=15, domainColor='#334155')),
                            y=alt.Y('Trend:Q', title='Trend (Avg Visitors)', axis=alt.Axis(gridColor='#334155', domainColor='#334155')),
                            color=alt.Color('Label:N', title='Legend', scale=alt.Scale(scheme='set2'))
                        )
                        
                        line = base.mark_line(interpolate='monotone', strokeWidth=3.5).encode(
                            opacity=alt.condition(legend_click, alt.value(1.0), alt.value(0.1))
                        ).add_params(legend_click)

                        selectors = base.mark_point().encode(
                            opacity=alt.value(0)
                        ).add_params(hover)

                        points = base.mark_circle(size=80).encode(
                            opacity=alt.condition(hover, alt.value(1), alt.value(0)),
                            tooltip=[alt.Tooltip('Time:T', format='%H:%M'), 'Label:N', alt.Tooltip('visitors:Q', title='Raw Visitors'), alt.Tooltip('Trend:Q', format='.1f', title='Trend')]
                        )

                        rule = alt.Chart(plot_data_multi).mark_rule(color='#F8FAFC', strokeWidth=1.5, strokeDash=[4, 4]).encode(
                            x='Time:T'
                        ).transform_filter(hover)
                        
                        text = base.mark_text(align='left', dx=8, dy=-8, fontSize=14, fontWeight='bold').encode(
                            text=alt.condition(hover, alt.Text('Trend:Q', format='.0f'), alt.value(' ')),
                            color=alt.Color('Label:N', scale=alt.Scale(scheme='set2'))
                        )

                        chart_multi = (line + selectors + rule + points + text).properties(height=400)
                        st.altair_chart(chart_multi, use_container_width=True)
                        st.caption("💡 **[인터랙티브 기능]** 우측 범례(Legend)에서 특정 날짜를 클릭하면 해당 선만 밝게 강조됩니다. (`Shift + 클릭`으로 2개 이상의 날짜를 동시에 켤 수 있습니다.)")
                        
                        st.markdown("#### Performance Summary")
                        cols = st.columns(len(selected_multi_dates))
                        
                        for i, date_str in enumerate(selected_multi_dates):
                            df_single = plot_data_multi[plot_data_multi['date'].apply(lambda x: safe_date_match(x, date_str))]
                            if not df_single.empty:
                                total_vis = df_single['visitors'].sum()
                                peak_row = df_single.loc[df_single['visitors'].idxmax()]
                                peak_time = peak_row['time_str']
                                peak_val = peak_row['visitors']
                                nice_label = format_date_option(date_str).split('[')[0].strip()
                                
                                with cols[i]:
                                    st.markdown(f"""
                                    <div style="background-color: #1E293B; padding: 15px; border-radius: 8px; border-top: 3px solid #38BDF8; text-align: center;">
                                        <p style="color: #94A3B8; font-size: 13px; margin-bottom: 5px;">{nice_label}</p>
                                        <h3 style="color: #F8FAFC; margin: 0; font-size: 20px;">{total_vis:,.0f}</h3>
                                        <p style="color: #F43F5E; font-size: 12px; margin-top: 5px;">Peak: {peak_time} ({peak_val:.0f})</p>
                                    </div>
                                    """, unsafe_allow_html=True)
                except Exception as e: 
                    st.error(f"Multi-Date Chart Error: {e}")

elif menu == "Customer Persona":
    st.title("Customer Behavior Persona (AI Clustering)")

    if not HAS_SKLEARN:
        st.error("이 AI 기능을 사용하려면 scikit-learn 머신러닝 라이브러리가 필요합니다. \n\n터미널에서 `pip install scikit-learn`을 실행해 주세요.")
    elif df_all is not None and 'date' in df_all.columns:
        available_dates = sorted(df_all['date'].unique().tolist(), key=sort_date_smart)
        selected_date = st.selectbox("Select Date for Clustering:", ["All Dates (Cumulative)"] + available_dates, format_func=format_date_option)

        if selected_date == "All Dates (Cumulative)":
            filtered_df = df_all
        else:
            filtered_df = df_all[df_all['date'].apply(lambda x: safe_date_match(x, selected_date))]

        if not filtered_df.empty:
            with st.spinner("AI가 고객 데이터를 학습하여 3가지 행동 페르소나를 도출하고 있습니다..."):
                if 'stay_sec' not in filtered_df.columns:
                    filtered_df['stay_sec'] = 10 

                user_features = filtered_df.groupby('real_user_id').agg(
                    total_dwell=('stay_sec', 'sum'),
                    unique_zones=('zone', 'nunique')
                ).reset_index()

                user_features['total_dwell_min'] = user_features['total_dwell'] / 60.0

                if len(user_features) >= 3:
                    X = user_features[['total_dwell_min', 'unique_zones']]
                    scaler = StandardScaler()
                    X_scaled = scaler.fit_transform(X)

                    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
                    user_features['cluster'] = kmeans.fit_predict(X_scaled)

                    cluster_centers = user_features.groupby('cluster').mean(numeric_only=True)
                    cluster_centers['score'] = cluster_centers['total_dwell_min'] + cluster_centers['unique_zones']
                    sorted_clusters = cluster_centers.sort_values('score', ascending=False).index.tolist()
                    
                    cluster_heavy = sorted_clusters[0]  
                    cluster_medium = sorted_clusters[1] 
                    cluster_light = sorted_clusters[2]  

                    persona_map = {
                        cluster_heavy: '🛒 탐색형 (대형장보기)',
                        cluster_medium: '🚶 일반형 (표준장보기)',
                        cluster_light: '🏃‍♂️ 목적형 (퀵쇼핑)'
                    }
                    
                    color_map = {
                        '🛒 탐색형 (대형장보기)': '#10B981', 
                        '🚶 일반형 (표준장보기)': '#F59E0B', 
                        '🏃‍♂️ 목적형 (퀵쇼핑)': '#38BDF8'   
                    }

                    user_features['Persona'] = user_features['cluster'].map(persona_map)
                    total_customers = len(user_features)
                    counts = user_features['Persona'].value_counts()

                    st.markdown("#### 👥 AI Customer Segmentation Results", unsafe_allow_html=True)

                    cols = st.columns(3)
                    metric_data = [
                        ('🛒 탐색형 (대형장보기)', '매장 곳곳을 돌며 장시간 탐색 (대량 구매 유력)'),
                        ('🚶 일반형 (표준장보기)', '평균적인 시간을 들여 필요한 구역들을 방문'),
                        ('🏃‍♂️ 목적형 (퀵쇼핑)', '살 물건이 있는 1~2개 구역만 빠르게 찍고 이탈')
                    ]

                    for i, (p_name, p_desc) in enumerate(metric_data):
                        p_count = counts.get(p_name, 0)
                        p_pct = (p_count / total_customers) * 100 if total_customers > 0 else 0
                        with cols[i]:
                            st.markdown(f"""
                            <div style="background-color: #1E293B; padding: 20px; border-radius: 8px; border-top: 4px solid {color_map[p_name]}; text-align: center;">
                                <h3 style="color: #F8FAFC; margin-bottom: 5px; font-size: 18px;">{p_name}</h3>
                                <p style="color: #94A3B8; font-size: 13px; margin-bottom: 15px;">{p_desc}</p>
                                <h2 style="color: {color_map[p_name]}; margin: 0; font-size: 32px;">{p_pct:.1f}%</h2>
                                <p style="color: #CBD5E1; font-size: 14px; margin-top: 5px;">{p_count:,} 명</p>
                            </div>
                            """, unsafe_allow_html=True)

                    st.markdown("<br>#### 📊 Persona Distribution Map", unsafe_allow_html=True)
                    scatter = alt.Chart(user_features).mark_circle(size=80, opacity=0.7).encode(
                        x=alt.X('unique_zones:Q', title='방문한 고유 구역 수 (다양성)', axis=alt.Axis(gridColor='#334155', domainColor='#334155')),
                        y=alt.Y('total_dwell_min:Q', title='총 체류 시간 (분)', scale=alt.Scale(type='symlog'), axis=alt.Axis(gridColor='#334155', domainColor='#334155')),
                        color=alt.Color('Persona:N', scale=alt.Scale(domain=list(color_map.keys()), range=list(color_map.values())), legend=alt.Legend(title="고객 페르소나 유형", orient='top')),
                        tooltip=[alt.Tooltip('real_user_id:N', title='고객 ID'), alt.Tooltip('Persona:N', title='분류'), alt.Tooltip('unique_zones:Q', title='방문 구역 수'), alt.Tooltip('total_dwell_min:Q', title='체류 시간(분)', format='.1f')]
                    ).properties(height=450)
                    st.altair_chart(scatter, use_container_width=True)

                    st.markdown("<br>#### 🗺️ 페르소나별 구역 선호 (Top 5)", unsafe_allow_html=True)
                    st.caption("각 페르소나 유형 고객 중 해당 구역을 방문한 비율(%) — 높을수록 해당 유형의 '대표 동선' 구역입니다.")

                    user_zone_visits = filtered_df.groupby(['real_user_id', 'zone'])['stay_sec'].sum().reset_index()
                    user_zone_visits = user_zone_visits.merge(
                        user_features[['real_user_id', 'Persona']], on='real_user_id'
                    )
                    persona_totals = user_features.groupby('Persona').size().to_dict()

                    zone_pref_rows = []
                    for persona_name in color_map.keys():
                        persona_users = user_features[user_features['Persona'] == persona_name]['real_user_id']
                        p_total = persona_totals.get(persona_name, 1)
                        zone_counts = (
                            user_zone_visits[user_zone_visits['real_user_id'].isin(persona_users)]
                            .groupby('zone')['real_user_id'].nunique()
                            .reset_index(name='visitors')
                        )
                        zone_counts['visit_rate'] = (zone_counts['visitors'] / p_total) * 100
                        zone_counts['Persona'] = persona_name
                        zone_pref_rows.append(zone_counts)

                    if zone_pref_rows:
                        zone_pref_df = pd.concat(zone_pref_rows, ignore_index=True)
                        top5_per_persona = (
                            zone_pref_df.sort_values(['Persona', 'visit_rate'], ascending=[True, False])
                            .groupby('Persona', group_keys=False).head(5)
                        )

                        pref_cols = st.columns(3)
                        for i, (p_name, p_color) in enumerate(color_map.items()):
                            p_top = top5_per_persona[top5_per_persona['Persona'] == p_name].sort_values('visit_rate', ascending=True)
                            with pref_cols[i]:
                                if not p_top.empty:
                                    bar_chart = alt.Chart(p_top).mark_bar(color=p_color, cornerRadiusEnd=4).encode(
                                        x=alt.X('visit_rate:Q', title='방문 비율 (%)', axis=alt.Axis(gridColor='#334155', domainColor='#334155')),
                                        y=alt.Y('zone:N', sort='-x', title=None),
                                        tooltip=[
                                            alt.Tooltip('zone:N', title='구역'),
                                            alt.Tooltip('visit_rate:Q', format='.1f', title='방문 비율 (%)'),
                                            alt.Tooltip('visitors:Q', title='방문 고객 수')
                                        ]
                                    ).properties(height=220, title=p_name)
                                    st.altair_chart(bar_chart, use_container_width=True)
                                else:
                                    st.info("데이터 없음")

                        st.markdown("<br>#### 🔥 페르소나 × 구역 선호 히트맵", unsafe_allow_html=True)
                        heatmap_zones = (
                            zone_pref_df.groupby('zone')['visit_rate'].mean()
                            .sort_values(ascending=False).head(12).index.tolist()
                        )
                        heatmap_data = zone_pref_df[zone_pref_df['zone'].isin(heatmap_zones)].copy()
                        if not heatmap_data.empty:
                            persona_heatmap = alt.Chart(heatmap_data).mark_rect().encode(
                                x=alt.X('zone:N', title='구역', axis=alt.Axis(labelAngle=-45, gridColor='#334155', domainColor='#334155')),
                                y=alt.Y('Persona:N', title='페르소나', sort=list(color_map.keys())),
                                color=alt.Color('visit_rate:Q', scale=alt.Scale(scheme='tealblues'), legend=alt.Legend(title='방문 비율 (%)')),
                                tooltip=[
                                    alt.Tooltip('Persona:N', title='페르소나'),
                                    alt.Tooltip('zone:N', title='구역'),
                                    alt.Tooltip('visit_rate:Q', format='.1f', title='방문 비율 (%)')
                                ]
                            ).properties(height=280)
                            st.altair_chart(persona_heatmap, use_container_width=True)

                        st.markdown("<br>#### 💡 페르소나별 매장 전략", unsafe_allow_html=True)
                        strategy_cards = []
                        for p_name in color_map.keys():
                            p_top = top5_per_persona[top5_per_persona['Persona'] == p_name]
                            if not p_top.empty:
                                top_zones = ", ".join(p_top.sort_values('visit_rate', ascending=False)['zone'].head(3).tolist())
                                if '탐색형' in p_name:
                                    tip = f"**{top_zones}** 구역 중심으로 연관 상품 크로스셀링·시식 코너를 배치하세요."
                                elif '목적형' in p_name:
                                    tip = f"**{top_zones}** 구역을 입구 동선에 가깝게 재배치하면 퀵쇼핑 만족도가 올라갑니다."
                                else:
                                    tip = f"**{top_zones}** 구역에 표준형 고객용 기획전·2+1 프로모션을 집중 배치하세요."
                                strategy_cards.append((p_name, color_map[p_name], tip))

                        # ✨ [LLM 연동] 페르소나 분석 결과를 session_state에 저장
                        persona_top_zones = {}
                        for p_name in color_map.keys():
                            p_top_for_save = top5_per_persona[top5_per_persona['Persona'] == p_name]
                            if not p_top_for_save.empty:
                                persona_top_zones[p_name] = p_top_for_save.sort_values('visit_rate', ascending=False)['zone'].head(3).tolist()
                        st.session_state['persona_summary'] = {
                            'date': selected_date,
                            'counts_pct': {
                                p_name: (int(counts.get(p_name, 0)), (counts.get(p_name, 0) / total_customers * 100) if total_customers > 0 else 0)
                                for p_name in color_map.keys()
                            },
                            'top_zones': persona_top_zones,
                        }

                        for p_name, p_color, tip in strategy_cards:
                            st.markdown(f"""
                            <div style="background-color: #1E293B; padding: 14px 18px; border-radius: 8px; border-left: 4px solid {p_color}; margin-bottom: 10px;">
                                <span style="color: #F8FAFC; font-weight: 700;">{p_name}</span>
                                <p style="color: #CBD5E1; margin: 8px 0 0 0; font-size: 14px;">{tip}</p>
                            </div>
                            """, unsafe_allow_html=True)

                    st.markdown("<br>#### 💡 Actionable Insights", unsafe_allow_html=True)

                    explorer_pct = (counts.get('🛒 탐색형 (대형장보기)', 0) / total_customers) * 100
                    goal_pct = (counts.get('🏃‍♂️ 목적형 (퀵쇼핑)', 0) / total_customers) * 100

                    if explorer_pct > 30:
                        insight_text = "현재 선택하신 날짜에는 **'탐색형 고객(대량 구매 유력)'의 비율이 상당히 높습니다.** 고객들이 매장 전체를 돌아다니며 쇼핑을 즐기고 있으므로, 동선 중간중간에 '연관 구매(Cross-selling)'를 유도하는 팝업 매대나 시식 코너를 적극적으로 배치하면 객단가를 극대화할 수 있습니다."
                    elif goal_pct > 50:
                        insight_text = "현재 **'목적형 고객(퀵쇼핑)'이 과반수 이상을 차지하고 있습니다.** 고객들이 목적지만 딱 찍고 빠르게 이탈하고 있습니다. 이들의 체류 시간을 늘리기 위해 입구에서 메인 동선으로 이어지는 길목에 강력한 미끼 상품(Loss Leader)이나 강렬한 시각적 자극을 주는 특별 기획 행사장을 배치할 필요가 있습니다."
                    else:
                        insight_text = "현재 탐색형과 목적형 고객이 비교적 고르게 분포되어 있습니다. 매장 깊숙한 주동선에는 탐색형 고객을 위한 마진율 높은 브랜딩 행사를, 계산대 인근이나 출입구 쪽에는 목적형 고객이 마지막에 충동구매할 수 있는 스낵/음료류를 전진 배치하는 투트랙(Two-track) 레이아웃 전략을 권장합니다."

                    st.markdown(f"""
                    <div style="background-color: #0F172A; padding: 20px; border-radius: 8px; border-left: 4px solid #F59E0B; color: #F8FAFC;">
                        {insight_text}
                    </div>
                    """, unsafe_allow_html=True)

                else:
                    st.info("클러스터링을 수행하기에 고객 데이터가 부족합니다.")
        else:
            st.info("선택한 조건에 해당하는 데이터가 없습니다.")

elif menu == "Weather Impact":
    st.title("Weather Impact Analysis")
    st.markdown("날씨 조건별 트래픽·체류시간·동시 방문 패턴을 비교하여 **기상 변화에 따른 매장 운영 전략**을 도출합니다.")

    if df_all is None or df_weather is None:
        st.error("세션 데이터 또는 날씨 데이터(Day_Weather_Enhanced.csv)를 불러올 수 없습니다.")
    else:
        df_weather_enriched = attach_weather_to_sessions(df_all, df_weather)
        # ✨ [정확도] real_user_id는 날짜마다 다시 매겨지므로 (날짜+ID)를 실제 방문자 키로 사용
        df_weather_enriched['visitor_key'] = df_weather_enriched['date'].astype(str) + "_" + df_weather_enriched['real_user_id'].astype(str)
        df_weather_enriched['is_weekend'] = pd.to_datetime(df_weather_enriched['date'], errors='coerce').dt.dayofweek >= 5
        available_weathers = sorted([w for w in df_weather_enriched['weather'].unique() if w != 'Unknown'])

        if not available_weathers:
            st.info("날짜와 매칭되는 날씨 데이터가 없습니다.")
        else:
            col_w1, col_w2, col_w3 = st.columns(3)
            default_a = "Sunny" if "Sunny" in available_weathers else available_weathers[0]
            default_b = "Rainy" if "Rainy" in available_weathers else (available_weathers[1] if len(available_weathers) > 1 else available_weathers[0])
            with col_w1:
                weather_a = st.selectbox("비교 날씨 A", available_weathers, index=available_weathers.index(default_a) if default_a in available_weathers else 0, key="weather_a")
            with col_w2:
                weather_b = st.selectbox("비교 날씨 B", available_weathers, index=available_weathers.index(default_b) if default_b in available_weathers else 0, key="weather_b")
            with col_w3:
                day_type = st.selectbox("요일 유형 (보정)", ["전체", "평일만", "주말만"], key="weather_day_type",
                                        help="날씨 외에 요일 효과가 섞이지 않도록 평일끼리 / 주말끼리만 비교할 수 있습니다.")

            col_o1, col_o2 = st.columns(2)
            with col_o1:
                dwell_mode = st.selectbox("체류시간 기준", ["평균", "중앙값", "상위 10% (P90)"], key="weather_dwell_mode",
                                          help="구역에서 30초 이상 머문 방문자의 구역별 체류시간을 어떤 값으로 요약할지 선택합니다.")
            with col_o2:
                min_vis = st.slider("최소 일평균 방문객 (소규모 구역 제외)", 0, 50, 5, key="weather_min_vis",
                                    help="방문객이 매우 적은 구역은 몇 명 차이로도 증감률이 크게 나와 인사이트를 왜곡하므로 제외합니다.")

            if weather_a == weather_b:
                st.warning("서로 다른 두 날씨를 선택해 주세요.")
            else:
                if day_type == "평일만":
                    df_base = df_weather_enriched[~df_weather_enriched['is_weekend']]
                elif day_type == "주말만":
                    df_base = df_weather_enriched[df_weather_enriched['is_weekend']]
                else:
                    df_base = df_weather_enriched

                df_a = df_base[df_base['weather'] == weather_a]
                df_b = df_base[df_base['weather'] == weather_b]
                dates_a = df_a['date'].nunique()
                dates_b = df_b['date'].nunique()

                if dates_a == 0 or dates_b == 0:
                    st.warning(f"선택한 조건({day_type})에 해당하는 데이터가 없는 날씨가 있습니다. (A: {dates_a}일, B: {dates_b}일) 요일 유형을 '전체'로 바꿔보세요.")
                    st.stop()

                low_sample = [f"{w} {n}일" for w, n in [(weather_a, dates_a), (weather_b, dates_b)] if n < 3]
                if low_sample:
                    st.warning(f"⚠️ 표본이 적습니다 ({', '.join(low_sample)}). 하루의 우연한 변동이 결과를 크게 좌우할 수 있으니 참고용으로 해석해 주세요.")

                def weather_summary(df_w):
                    days = max(df_w['date'].nunique(), 1)
                    if df_w.empty:
                        return {'visitors_total': 0, 'visitors_per_day': 0, 'dwell_hrs_per_day': 0, 'avg_stay_min': 0, 'avg_zones': 0, 'days': 0}
                    visitors_total = df_w['visitor_key'].nunique()
                    if 'stay_sec' in df_w.columns:
                        dwell_total_hrs = df_w['stay_sec'].sum() / 3600
                        avg_stay_min = df_w.groupby('visitor_key')['stay_sec'].sum().mean() / 60
                    else:
                        dwell_total_hrs, avg_stay_min = 0, 0
                    return {
                        'visitors_total': visitors_total,
                        'visitors_per_day': visitors_total / days,
                        'dwell_hrs_per_day': dwell_total_hrs / days,
                        'avg_stay_min': avg_stay_min,
                        'avg_zones': df_w.groupby('visitor_key')['zone'].nunique().mean(),
                        'days': df_w['date'].nunique()
                    }

                sum_a, sum_b = weather_summary(df_a), weather_summary(df_b)

                def pct_vs(a, b):
                    return f"{(b - a) / a * 100:+.1f}% vs {weather_a}" if a > 0 else None

                st.markdown("#### 📊 날씨별 핵심 지표 비교 (하루 평균 기준)")
                st.caption(f"날씨별로 데이터 일수가 다르므로({weather_a} {sum_a['days']}일 / {weather_b} {sum_b['days']}일) 총량이 아닌 **하루 평균**으로 비교합니다. 방문자는 (날짜+ID)로 구분해 여러 날에 걸쳐 중복 집계되지 않도록 했습니다.")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric(f"{weather_a} 일평균 방문객", f"{sum_a['visitors_per_day']:,.0f}명", f"{sum_a['days']}일 데이터", delta_color="off")
                m2.metric(f"{weather_b} 일평균 방문객", f"{sum_b['visitors_per_day']:,.0f}명", pct_vs(sum_a['visitors_per_day'], sum_b['visitors_per_day']))
                m3.metric(f"{weather_a} 일평균 총 체류", f"{sum_a['dwell_hrs_per_day']:,.0f} hrs")
                m4.metric(f"{weather_b} 일평균 총 체류", f"{sum_b['dwell_hrs_per_day']:,.0f} hrs", pct_vs(sum_a['dwell_hrs_per_day'], sum_b['dwell_hrs_per_day']))
                n1, n2, n3, n4 = st.columns(4)
                n1.metric(f"{weather_a} 1인당 체류", f"{sum_a['avg_stay_min']:.1f}분")
                n2.metric(f"{weather_b} 1인당 체류", f"{sum_b['avg_stay_min']:.1f}분", pct_vs(sum_a['avg_stay_min'], sum_b['avg_stay_min']))
                n3.metric(f"{weather_a} 1인당 방문 구역", f"{sum_a['avg_zones']:.1f}개")
                n4.metric(f"{weather_b} 1인당 방문 구역", f"{sum_b['avg_zones']:.1f}개", pct_vs(sum_a['avg_zones'], sum_b['avg_zones']))

                def zone_stats_by_weather(df_w):
                    n_days = max(df_w['date'].nunique(), 1)
                    if 'stay_sec' in df_w.columns:
                        uz = df_w.groupby(['zone', 'visitor_key'])['stay_sec'].sum().reset_index()
                        visitors = uz.groupby('zone')['visitor_key'].nunique().reset_index(name='Visitors')
                        dwellers = uz[uz['stay_sec'] >= 30]
                        if dwell_mode == "중앙값":
                            dwell = dwellers.groupby('zone')['stay_sec'].median().div(60.0).reset_index(name='Avg_Dwell_Min')
                        elif dwell_mode == "상위 10% (P90)":
                            dwell = dwellers.groupby('zone')['stay_sec'].quantile(0.9).div(60.0).reset_index(name='Avg_Dwell_Min')
                        else:
                            dwell = dwellers.groupby('zone')['stay_sec'].mean().div(60.0).reset_index(name='Avg_Dwell_Min')
                    else:
                        uz = df_w.groupby(['zone', 'visitor_key']).size().reset_index(name='cnt')
                        visitors = uz.groupby('zone')['visitor_key'].nunique().reset_index(name='Visitors')
                        dwell = uz.groupby('zone')['cnt'].apply(lambda x: x.mean() * 10 / 60.0).reset_index(name='Avg_Dwell_Min')
                    stats = pd.merge(visitors, dwell, on='zone', how='left').fillna(0)
                    stats['Visitors_Per_Day'] = stats['Visitors'] / n_days
                    return stats

                stats_a = zone_stats_by_weather(df_a)
                stats_b = zone_stats_by_weather(df_b)
                stats_a['Weather'] = weather_a
                stats_b['Weather'] = weather_b

                TOP_N_ZONES = 10
                zone_wide = pd.merge(
                    stats_a[['zone', 'Visitors_Per_Day', 'Avg_Dwell_Min']],
                    stats_b[['zone', 'Visitors_Per_Day', 'Avg_Dwell_Min']],
                    on='zone', how='outer', suffixes=('_A', '_B')
                ).fillna(0)
                zone_wide['Traffic_Score'] = zone_wide['Visitors_Per_Day_A'] + zone_wide['Visitors_Per_Day_B']
                top_zones = zone_wide.nlargest(TOP_N_ZONES, 'Traffic_Score')['zone'].tolist()
                zone_order = top_zones[::-1]
                plot_wide = zone_wide[zone_wide['zone'].isin(top_zones)]

                def weather_dumbbell_chart(df_plot, col_a, col_b, x_title, height=380):
                    """구역별로 날씨 A·B 값을 점+연결선으로 비교 (막대 겹침 없음)."""
                    base = alt.Chart(df_plot).encode(
                        y=alt.Y('zone:N', sort=zone_order, title=None, axis=alt.Axis(labelLimit=220, gridColor='#334155', domainColor='#334155'))
                    )
                    connector = base.mark_rule(color='#64748B', strokeWidth=2, opacity=0.55).encode(
                        x=alt.X(f'{col_a}:Q', title=x_title, axis=alt.Axis(gridColor='#334155', domainColor='#334155')),
                        x2=f'{col_b}:Q'
                    )
                    dot_a = base.mark_point(filled=True, size=110).encode(
                        x=f'{col_a}:Q',
                        color=alt.value('#38BDF8'),
                        tooltip=[
                            alt.Tooltip('zone:N', title='구역'),
                            alt.Tooltip(f'{col_a}:Q', format='.1f', title=f'{weather_a}'),
                        ]
                    )
                    dot_b = base.mark_point(filled=True, size=110).encode(
                        x=f'{col_b}:Q',
                        color=alt.value('#F43F5E'),
                        tooltip=[
                            alt.Tooltip('zone:N', title='구역'),
                            alt.Tooltip(f'{col_b}:Q', format='.1f', title=f'{weather_b}'),
                        ]
                    )
                    return (connector + dot_a + dot_b).properties(height=height)

                st.markdown(f"<br>#### 🏪 구역별 일평균 방문객 비교 (Top {TOP_N_ZONES})", unsafe_allow_html=True)
                st.caption(f"🔵 {weather_a}  ·  🔴 {weather_b} — 같은 구역에서 두 점 사이 간격이 클수록 날씨별 차이가 큽니다.")
                st.altair_chart(
                    weather_dumbbell_chart(plot_wide, 'Visitors_Per_Day_A', 'Visitors_Per_Day_B', '일평균 방문객 (명)'),
                    use_container_width=True
                )

                st.markdown(f"<br>#### ⏱️ 구역별 체류 시간 비교 (Top {TOP_N_ZONES})", unsafe_allow_html=True)
                st.caption(f"🔵 {weather_a}  ·  🔴 {weather_b} — 구역에서 30초 이상 머문 방문자의 {dwell_mode} (분)")
                st.altair_chart(
                    weather_dumbbell_chart(plot_wide, 'Avg_Dwell_Min_A', 'Avg_Dwell_Min_B', f'체류 시간 · {dwell_mode} (분)'),
                    use_container_width=True
                )

                st.markdown("<br>#### 🔀 날씨별 동시 방문 변화 (Cross-Visitation Delta)", unsafe_allow_html=True)

                def build_co_matrix(df_w):
                    uv = df_w.drop_duplicates(subset=['visitor_key', 'zone'])
                    mat = pd.crosstab(uv['visitor_key'], uv['zone'])
                    co = mat.T.dot(mat)
                    for z in co.columns:
                        co.loc[z, z] = 0
                    return co

                co_a = build_co_matrix(df_a)
                co_b = build_co_matrix(df_b)
                common_zones = sorted(set(co_a.index) & set(co_b.columns) & set(co_b.index) & set(co_a.columns))
                if common_zones:
                    delta_rows = []
                    for z1 in common_zones:
                        for z2 in common_zones:
                            if z1 != z2:
                                va = co_a.loc[z1, z2] / max(dates_a, 1)
                                vb = co_b.loc[z1, z2] / max(dates_b, 1)
                                delta_rows.append({
                                    'zone': z1, 'Target Zone': z2,
                                    'Co_A': va, 'Co_B': vb,
                                    'Delta': vb - va,
                                    'Delta_Pct': ((vb - va) / va * 100) if va > 0 else (100 if vb > 0 else 0)
                                })
                    delta_df = pd.DataFrame(delta_rows)
                    top_increase = delta_df.nlargest(8, 'Delta')
                    top_decrease = delta_df.nsmallest(8, 'Delta')

                    dcol1, dcol2 = st.columns(2)
                    with dcol1:
                        st.markdown(f"**{weather_b}에서 급증한 동시 방문 쌍**")
                        for _, row in top_increase.iterrows():
                            pct = row['Delta_Pct']
                            st.markdown(f"""
                            <div style="background-color:#1E293B; padding:10px 14px; border-radius:6px; border-left:3px solid #10B981; margin-bottom:8px;">
                                <span style="color:#F8FAFC; font-weight:600;">{row['zone']} → {row['Target Zone']}</span>
                                <span style="color:#10B981; float:right;">+{row['Delta']:.1f}/일 ({pct:+.0f}%)</span>
                            </div>
                            """, unsafe_allow_html=True)
                    with dcol2:
                        st.markdown(f"**{weather_b}에서 감소한 동시 방문 쌍**")
                        for _, row in top_decrease.iterrows():
                            pct = row['Delta_Pct']
                            st.markdown(f"""
                            <div style="background-color:#1E293B; padding:10px 14px; border-radius:6px; border-left:3px solid #F43F5E; margin-bottom:8px;">
                                <span style="color:#F8FAFC; font-weight:600;">{row['zone']} → {row['Target Zone']}</span>
                                <span style="color:#F43F5E; float:right;">{row['Delta']:.1f}/일 ({pct:+.0f}%)</span>
                            </div>
                            """, unsafe_allow_html=True)

                st.markdown("<br>#### 💡 날씨 기반 운영 인사이트", unsafe_allow_html=True)
                merged_delta = pd.merge(
                    stats_a[['zone', 'Visitors_Per_Day']].rename(columns={'Visitors_Per_Day': 'Vis_A'}),
                    stats_b[['zone', 'Visitors_Per_Day']].rename(columns={'Visitors_Per_Day': 'Vis_B'}),
                    on='zone', how='outer'
                ).fillna(0)
                merged_delta['Change_Pct'] = ((merged_delta['Vis_B'] - merged_delta['Vis_A']) / merged_delta['Vis_A'].replace(0, np.nan)) * 100
                # ✨ 소규모 구역(일평균 방문객이 기준 미만)은 증감률이 과장되므로 인사이트에서 제외
                merged_delta_all = merged_delta.copy()
                merged_delta = merged_delta[merged_delta['Vis_A'] >= max(min_vis, 0.0001)].dropna(subset=['Change_Pct'])

                if not merged_delta.empty:
                    surge = merged_delta.nlargest(3, 'Change_Pct')
                    drop = merged_delta.nsmallest(3, 'Change_Pct')
                    surge_zones = ", ".join([f"**{r['zone']}**(+{r['Change_Pct']:.0f}%)" for _, r in surge.iterrows()])
                    drop_zones = ", ".join([f"**{r['zone']}**({r['Change_Pct']:.0f}%)" for _, r in drop.iterrows()])

                    # ✨ [LLM 연동] 날씨 영향 분석 결과를 session_state에 저장 (일평균 기준)
                    st.session_state['weather_impact_summary'] = {
                        'weather_a': weather_a, 'weather_b': weather_b,
                        'visitors_a': sum_a['visitors_per_day'], 'visitors_b': sum_b['visitors_per_day'],
                        'days_a': int(sum_a['days']), 'days_b': int(sum_b['days']),
                        'day_type': day_type,
                        'surge_zones': surge[['zone', 'Change_Pct']].to_dict('records'),
                        'drop_zones': drop[['zone', 'Change_Pct']].to_dict('records'),
                    }

                    wb = weather_b.lower()
                    if 'snow' in wb:
                        weather_tip = f"{weather_b}에는 외출이 줄어드는 대신 목적 구매가 두드러집니다. {surge_zones} 구역 재고를 보강하고, {drop_zones} 구역은 인력을 줄이거나 다른 구역으로 재배치하세요."
                    elif 'rain' in wb:
                        weather_tip = f"{weather_b}에는 실내·즉석식품 구역 수요가 변동합니다. {surge_zones} 구역 재고를 보강하고, {drop_zones} 구역 인력을 재배치하세요."
                    elif wb == 'sunny':
                        weather_tip = f"{weather_b}에는 신선·야외 연관 구역 방문이 늘 수 있습니다. {surge_zones} 구역 매대를 전진 배치하고, {drop_zones} 구역은 프로모션으로 트래픽을 보완하세요."
                    else:
                        weather_tip = f"{weather_b} vs {weather_a} 비교 시 {surge_zones} 구역이 상대적으로 강세, {drop_zones} 구역은 약세입니다. 날씨별 발주·인력 계획에 반영하세요."

                    st.markdown(f"""
                    <div style="background-color:#0F172A; padding:20px; border-radius:8px; border-left:4px solid #38BDF8; color:#F8FAFC;">
                        <b>📋 {weather_a} → {weather_b} 전환 시 운영 브리핑</b> <span style="color:#94A3B8; font-size:13px;">({day_type} · {weather_a} {sum_a['days']}일 / {weather_b} {sum_b['days']}일 기준)</span><br><br>
                        {weather_tip}
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.info(f"최소 일평균 방문객({min_vis}명) 기준을 넘는 구역이 없습니다. 슬라이더 값을 낮춰보세요.")

                # ✨ 수치를 직접 검증할 수 있도록 구역별 상세 표 제공
                with st.expander("📋 구역별 상세 수치 보기 (일평균 방문객 · 증감률)"):
                    detail = merged_delta_all.rename(columns={'zone': '구역', 'Vis_A': f'{weather_a} 일평균', 'Vis_B': f'{weather_b} 일평균', 'Change_Pct': '증감률(%)'})
                    detail['기준 충족'] = detail[f'{weather_a} 일평균'] >= min_vis
                    st.dataframe(detail.sort_values(f'{weather_a} 일평균', ascending=False).round(1), use_container_width=True, hide_index=True)

                try:
                    trend_df = pd.read_csv("time_trend_light.csv")
                    # ✨ 선택한 날씨·요일유형에 해당하는 날짜만 골라, 시간대별로 '일평균'을 계산
                    label_map = {}
                    for lab, dfx in [(weather_a, df_a), (weather_b, df_b)]:
                        for d in dfx['date'].unique():
                            label_map[normalize_date_str(d)] = lab
                    trend_df['Label'] = trend_df['date'].apply(lambda x: label_map.get(normalize_date_str(x)))
                    trend_filtered = trend_df.dropna(subset=['Label'])
                    if not trend_filtered.empty:
                        trend_avg = trend_filtered.groupby(['Label', 'time_str'])['visitors'].mean().reset_index()
                        base_date = pd.to_datetime("2026-01-01")
                        trend_avg['Time'] = pd.to_datetime(base_date.strftime('%Y-%m-%d') + ' ' + trend_avg['time_str'])
                        trend_avg = trend_avg.sort_values(['Label', 'Time'])
                        trend_avg['Trend'] = trend_avg.groupby('Label')['visitors'].transform(
                            lambda x: x.rolling(window=3, min_periods=1, center=True).mean()
                        )
                        st.markdown("<br>#### 📈 시간대별 트래픽 패턴 (날씨별 일평균)", unsafe_allow_html=True)
                        trend_chart = alt.Chart(trend_avg).mark_line(interpolate='monotone', strokeWidth=3).encode(
                            x=alt.X('Time:T', title='Time', axis=alt.Axis(format='%H:%M', gridColor='#475569', domainColor='#334155')),
                            y=alt.Y('Trend:Q', title='평균 동시 방문객', axis=alt.Axis(gridColor='#334155', domainColor='#334155')),
                            color=alt.Color('Label:N', scale=alt.Scale(domain=[weather_a, weather_b], range=['#38BDF8', '#F43F5E']), legend=alt.Legend(title="날씨")),
                            tooltip=[alt.Tooltip('Time:T', format='%H:%M'), 'Label', alt.Tooltip('Trend:Q', format='.1f')]
                        ).properties(height=320)
                        st.altair_chart(trend_chart, use_container_width=True)
                except Exception:
                    pass

elif menu == "Journey Paths":
    st.title("Customer Journey Path Analysis")
    st.markdown("고객의 **전체 쇼핑 동선(3~5단계)** 을 추출하여 가장 많이 반복되는 경로 Top N을 분석합니다.")

    if df_all is None or 'date' not in df_all.columns:
        st.error("세션 데이터를 불러올 수 없습니다.")
    else:
        available_dates = sorted(df_all['date'].unique().tolist(), key=sort_date_smart)

        col_j1, col_j2, col_j3, col_j4 = st.columns([1.2, 1, 1, 1])
        with col_j1:
            journey_date = st.selectbox(
                "분석 날짜",
                ["All Dates (Cumulative)"] + available_dates,
                format_func=format_date_option,
                key="journey_date"
            )
        with col_j2:
            path_length = st.slider("동선 단계 수", min_value=3, max_value=5, value=4, key="path_length")
        with col_j3:
            top_n_paths = st.slider("Top N 경로", min_value=5, max_value=20, value=10, step=1, key="top_n_paths")
        with col_j4:
            filter_start = st.selectbox("시작 구역 필터", ["전체"] + list(ZONES.keys()), key="journey_start")

        exact_length_only = st.checkbox(
            f"✅ 정확히 {path_length}단계를 모두 거친 경로만 보기 (짧은 경로에 묻히지 않도록)",
            value=True, key="exact_length_only"
        )

        if journey_date == "All Dates (Cumulative)":
            journey_df_raw = df_all
        else:
            journey_df_raw = df_all[df_all['date'].apply(lambda x: safe_date_match(x, journey_date))]

        if journey_df_raw.empty:
            st.info("선택한 조건에 해당하는 데이터가 없습니다.")
        else:
            with st.spinner("고객 동선 시퀀스를 추출하는 중..."):
                path_stats = build_journey_sequences(journey_df_raw, path_length=path_length)

                if filter_start != "전체":
                    path_stats = path_stats[path_stats['path_tuple'].apply(lambda p: p[0] == filter_start)]

                if exact_length_only and not path_stats.empty:
                    full_length_stats = path_stats[path_stats['path_len'] == path_length]
                    if full_length_stats.empty:
                        st.warning(f"⚠️ 정확히 {path_length}단계를 모두 거친 경로가 없어서, 필터를 끄고 전체 길이의 경로를 표시합니다. (더 짧은 단계 수를 선택하거나 필터를 해제해 보세요)")
                    else:
                        path_stats = full_length_stats

                if path_stats.empty:
                    st.info("분석 가능한 동선 데이터가 없습니다. (최소 2개 이상의 구역 방문 필요)")
                else:
                    total_journeys = path_stats['count'].sum()
                    unique_paths = len(path_stats)
                    top_paths = path_stats.head(top_n_paths).copy()
                    top_paths['pct'] = (top_paths['count'] / total_journeys) * 100
                    top_paths['rank'] = range(1, len(top_paths) + 1)

                    m1, m2, m3 = st.columns(3)
                    m1.metric("총 분석 동선", f"{total_journeys:,}")
                    m2.metric("고유 경로 수", f"{unique_paths:,}")
                    m3.metric(f"Top {top_n_paths} 점유율", f"{top_paths['count'].sum() / total_journeys * 100:.1f}%")

                    st.markdown("<br>#### 🏆 Top Shopping Routes", unsafe_allow_html=True)

                    for _, row in top_paths.iterrows():
                        bar_width = min(row['pct'] * 3, 100)
                        st.markdown(f"""
                        <div style="background-color:#1E293B; padding:14px 18px; border-radius:8px; border:1px solid #334155; margin-bottom:10px;">
                            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                                <span style="color:#94A3B8; font-size:13px;">#{int(row['rank'])}</span>
                                <span style="color:#38BDF8; font-weight:700; font-size:15px;">{row['path_str']}</span>
                                <span style="color:#F8FAFC; font-weight:600;">{int(row['count']):,}명 ({row['pct']:.1f}%)</span>
                            </div>
                            <div style="width:100%; background-color:#334155; border-radius:6px; height:8px;">
                                <div style="width:{bar_width}%; background-color:#8B5CF6; height:100%; border-radius:6px;"></div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                    st.markdown("<br>#### 📊 경로 빈도 차트", unsafe_allow_html=True)
                    chart_paths = top_paths.copy()
                    chart_paths['path_short'] = chart_paths['path_str'].apply(
                        lambda s: s if len(s) <= 40 else s[:37] + '...'
                    )
                    path_bar = alt.Chart(chart_paths).mark_bar(color='#8B5CF6', cornerRadiusEnd=4).encode(
                        x=alt.X('count:Q', title='고객 수', axis=alt.Axis(gridColor='#334155', domainColor='#334155')),
                        y=alt.Y('path_short:N', sort='-x', title=None),
                        tooltip=[
                            alt.Tooltip('path_str:N', title='전체 경로'),
                            alt.Tooltip('count:Q', title='고객 수'),
                            alt.Tooltip('pct:Q', format='.1f', title='비율 (%)')
                        ]
                    ).properties(height=max(280, len(chart_paths) * 32))
                    st.altair_chart(path_bar, use_container_width=True)

                    st.markdown("<br>#### 🌊 Journey Flow Diagram (단계별 Sankey)", unsafe_allow_html=True)
                    link_df = paths_to_step_links(top_paths)

                    if not link_df.empty:
                        flow_col1, flow_col2 = st.columns([2.5, 1])
                        with flow_col1:
                            with st.spinner("플로우 다이어그램 렌더링..."):
                                G_flow = nx.DiGraph()
                                for _, lk in link_df.iterrows():
                                    G_flow.add_edge(lk['source_label'], lk['target_label'], weight=lk['value'])

                                step_of = {}
                                for node in G_flow.nodes():
                                    step_num = int(node.split('Step ')[1].rstrip(')'))
                                    step_of[node] = step_num

                                nodes_by_step = {}
                                for node, step in step_of.items():
                                    nodes_by_step.setdefault(step, []).append(node)

                                pos = {}
                                for step, nodes in sorted(nodes_by_step.items()):
                                    nodes_sorted = sorted(nodes, key=lambda n: -G_flow.degree(n, weight='weight'))
                                    for i, node in enumerate(nodes_sorted):
                                        x = (step - 1) * 2.5
                                        y = i * 1.2 - (len(nodes_sorted) - 1) * 0.6
                                        pos[node] = (x, y)

                                fig_j, ax_j = plt.subplots(figsize=(12, 7), dpi=150)
                                fig_j.patch.set_facecolor('#0F172A')
                                ax_j.set_facecolor('#0F172A')

                                max_w = link_df['value'].max()
                                step_colors = ['#38BDF8', '#10B981', '#F59E0B', '#F43F5E', '#A78BFA']

                                for step in sorted(nodes_by_step.keys()):
                                    ax_j.axvline(x=(step - 1) * 2.5, color='#334155', linestyle='--', alpha=0.4, zorder=0)
                                    ax_j.text(
                                        (step - 1) * 2.5, max(y for _, y in pos.values()) + 1.2 if pos else 1,
                                        f'Step {step}', ha='center', color=step_colors[(step - 1) % len(step_colors)],
                                        fontsize=12, fontweight='bold'
                                    )

                                for u, v, data in G_flow.edges(data=True):
                                    w = data['weight']
                                    x1, y1 = pos[u]
                                    x2, y2 = pos[v]
                                    alpha = 0.3 + 0.7 * (w / max_w)
                                    width = 0.5 + 4.0 * (w / max_w)
                                    step_from = step_of[u]
                                    color = step_colors[(step_from - 1) % len(step_colors)]
                                    ax_j.annotate(
                                        '', xy=(x2 - 0.15, y2), xytext=(x1 + 0.15, y1),
                                        arrowprops=dict(
                                            arrowstyle='->', color=color, lw=width,
                                            alpha=alpha, connectionstyle='arc3,rad=0.15'
                                        )
                                    )

                                node_weights = dict(G_flow.degree(weight='weight'))
                                max_nw = max(node_weights.values()) if node_weights else 1
                                for node, (x, y) in pos.items():
                                    step = step_of[node]
                                    zone_name = node.split(' (Step')[0]
                                    size = 400 + 1600 * (node_weights.get(node, 0) / max_nw)
                                    ax_j.scatter(
                                        x, y, s=size, c=step_colors[(step - 1) % len(step_colors)],
                                        edgecolors='#F8FAFC', linewidths=1.2, zorder=5, alpha=0.9
                                    )
                                    ax_j.text(
                                        x, y, zone_name, ha='center', va='center',
                                        fontsize=7, fontweight='bold', color='#020617', zorder=6
                                    )

                                ax_j.axis('off')
                                ax_j.set_xlim(-0.8, (path_length - 1) * 2.5 + 0.8)
                                st.pyplot(fig_j, facecolor='#0F172A')

                        with flow_col2:
                            st.markdown("**🔗 핵심 구간 전환 Top 5**")
                            for _, lk in link_df.head(5).iterrows():
                                st.markdown(f"""
                                <div style="background-color:#1E293B; padding:10px 14px; border-radius:6px; border-left:3px solid #8B5CF6; margin-bottom:8px;">
                                    <span style="color:#F8FAFC; font-size:13px; font-weight:600;">{lk['source']} → {lk['target']}</span><br>
                                    <span style="color:#38BDF8; font-size:12px;">{int(lk['value']):,}명</span>
                                </div>
                                """, unsafe_allow_html=True)
                            st.caption("Top 경로에서 집계된 단계 간 이동 횟수입니다.")

                    st.markdown("<br>#### 🗺️ Top 1 경로 매장 오버레이", unsafe_allow_html=True)
                    if not top_paths.empty and os.path.exists('map_image.jpg'):
                        top1_path = top_paths.iloc[0]['path_tuple']
                        fig_map, ax_map = plt.subplots(figsize=(10, 7), dpi=150)
                        fig_map.patch.set_facecolor('#0F172A')
                        ax_map.set_facecolor('#0F172A')
                        ax_map.imshow(mpimg.imread('map_image.jpg'), extent=[0, 663, 500, 0], alpha=0.4)

                        path_coords = []
                        for zone_name in top1_path:
                            if zone_name in ZONES:
                                z = ZONES[zone_name]
                                cx = (z['x_min'] + z['x_max']) / 2
                                cy = (z['y_min'] + z['y_max']) / 2
                                path_coords.append((cx, cy, zone_name))

                        step_cmap = ['#38BDF8', '#10B981', '#F59E0B', '#F43F5E', '#A78BFA']
                        for i, (cx, cy, zn) in enumerate(path_coords):
                            ax_map.scatter(cx, cy, s=500, c=step_cmap[i % len(step_cmap)],
                                           edgecolors='#F8FAFC', linewidths=2, zorder=5)
                            ax_map.text(cx, cy - 18, f"{i+1}", ha='center', va='bottom',
                                        fontsize=11, fontweight='bold', color='#F8FAFC', zorder=6)
                            ax_map.annotate(zn, (cx, cy), xytext=(8, 8), textcoords='offset points',
                                            fontsize=9, fontweight='bold', color='#F8FAFC',
                                            bbox=dict(facecolor='#1E293B', alpha=0.85, edgecolor='none', boxstyle='round,pad=0.2'))

                        for i in range(len(path_coords) - 1):
                            x1, y1, _ = path_coords[i]
                            x2, y2, _ = path_coords[i + 1]
                            ax_map.annotate(
                                '', xy=(x2, y2), xytext=(x1, y1),
                                arrowprops=dict(arrowstyle='->', color='#A78BFA', lw=3, alpha=0.85,
                                                connectionstyle='arc3,rad=0.1')
                            )

                        ax_map.set_xlim(0, 663)
                        ax_map.set_ylim(500, 0)
                        ax_map.axis('off')
                        st.pyplot(fig_map, facecolor='#0F172A')
                        st.caption(f"가장 많은 고객({int(top_paths.iloc[0]['count']):,}명, {top_paths.iloc[0]['pct']:.1f}%)이 따르는 경로입니다.")

                    st.markdown("<br>#### 💡 동선 기반 운영 인사이트", unsafe_allow_html=True)
                    if not top_paths.empty:
                        if not link_df.empty:
                            top_transition = link_df.iloc[0]
                            trans_insight = f"가장 강한 구간 전환은 **{top_transition['source']} → {top_transition['target']}** ({int(top_transition['value']):,}명)입니다."
                        else:
                            trans_insight = ""

                        if len(top_paths) >= 2:
                            top1_zones = set(top_paths.iloc[0]['path_tuple'])
                            top2_zones = set(top_paths.iloc[1]['path_tuple'])
                            shared = top1_zones & top2_zones
                            shared_str = ", ".join([f"**{z}**" for z in shared]) if shared else "공통 구역 없음"
                            shared_line = f"Top 2 경로와 공통 구역: {shared_str}. "
                        else:
                            shared_line = ""

                        insight_j = (
                            f"Top 1 경로 **{top_paths.iloc[0]['path_str']}** 가 전체의 **{top_paths.iloc[0]['pct']:.1f}%** 를 차지합니다. "
                            f"{shared_line}"
                            f"{trans_insight} "
                            f"공통 구역 매대를 동선 중심에 배치하고, Top 1 경로의 마지막 구역 인근에 연관 상품을 배치하면 크로스셀링 효과를 높일 수 있습니다."
                        )

                        # ✨ [LLM 연동] 동선 분석 결과를 session_state에 저장 (top_paths가 1개만 있어도 항상 저장)
                        st.session_state['journey_summary'] = {
                            'date': journey_date,
                            'top1_path': top_paths.iloc[0]['path_str'],
                            'top1_pct': top_paths.iloc[0]['pct'],
                            'total_journeys': int(total_journeys),
                            'top_transition': f"{link_df.iloc[0]['source']} → {link_df.iloc[0]['target']} ({int(link_df.iloc[0]['value']):,}명)" if not link_df.empty else None,
                        }
                        st.markdown(f"""
                        <div style="background-color:#0F172A; padding:20px; border-radius:8px; border-left:4px solid #8B5CF6; color:#F8FAFC;">
                            {insight_j}
                        </div>
                        """, unsafe_allow_html=True)

elif menu == "Heatmap Analysis":
    st.title("Heatmap Analysis")
    if df_all is not None and 'date' in df_all.columns:
        available_dates = sorted(df_all['date'].unique().tolist(), key=sort_date_smart)
        selected_date = st.selectbox("Select Date:", available_dates, key="heatmap_date", format_func=format_date_option)
        target_files = glob.glob(f"*{selected_date}*")
        traj_files = [f for f in target_files if 'trajectory' in f.lower() or 'real_users_trajectory' in f.lower()]
        filtered_traj = pd.DataFrame()
        if traj_files:
            try: filtered_traj = pd.read_parquet(traj_files[0]) if traj_files[0].endswith('.parquet') else pd.read_csv(traj_files[0])
            except: pass
                
        if not filtered_traj.empty:
            col1, col2 = st.columns([1, 3])
            with col1:
                selected_time = st.slider("Time Snapshot", datetime.time(9, 0), datetime.time(22, 50), datetime.time(15, 0), step=datetime.timedelta(minutes=10), format="HH:mm")
                blur_sigma = st.slider("Diffusion (Sigma)", 1.0, 10.0, 4.0, step=0.5)
                red_sens = st.slider("Sensitivity", 1, 50, 15, step=1)
            with col2:
                fig, ax = plt.subplots(figsize=(10, 7), dpi=100)
                fig.patch.set_facecolor('#0F172A')
                ax.set_facecolor('#0F172A')
                
                if os.path.exists('map_image.jpg'): ax.imshow(mpimg.imread('map_image.jpg'), extent=[0, 663, 500, 0], zorder=1, alpha=0.35)
                else: ax.set_xlim(0, 663); ax.set_ylim(500, 0); ax.invert_yaxis()
                
                df_exact = filtered_traj[(filtered_traj['x'] >= 0) & (filtered_traj['x'] <= 663) & (filtered_traj['y'] >= 0) & (filtered_traj['y'] <= 500)].copy()
                if 'time_index' in df_exact.columns and not df_exact.empty:
                    total_secs = (pd.to_numeric(df_exact['time_index'], errors='coerce').fillna(0) * 10) % 86400
                    target_sec = selected_time.hour * 3600 + selected_time.minute * 60
                    df_exact = df_exact[(total_secs >= target_sec) & (total_secs < target_sec + 600)]
                if len(df_exact) > 0:
                    heatmap_grid, _, _ = np.histogram2d(df_exact['y'], df_exact['x'], bins=[100, 132], range=[[0, 500], [0, 663]])
                    heatmap_smoothed = gaussian_filter(heatmap_grid, sigma=blur_sigma)
                    max_val = np.max(heatmap_smoothed)
                    if max_val > 0: ax.imshow(heatmap_smoothed, extent=[0, 663, 500, 0], cmap='Reds', alpha=0.6, zorder=3, vmin=max_val*0.01, vmax=max_val*(red_sens/100.0))
                    ax.axis('off')
                    st.pyplot(fig, facecolor='#0F172A')

                    # ✨ [LLM 연동] 해당 시점 구역별 혼잡도를 집계하여 session_state에 저장
                    zone_counts_snapshot = {}
                    for zname, zb in ZONES.items():
                        cnt = len(df_exact[(df_exact['x'] >= zb['x_min']) & (df_exact['x'] <= zb['x_max']) &
                                            (df_exact['y'] >= zb['y_min']) & (df_exact['y'] <= zb['y_max'])])
                        if cnt > 0:
                            zone_counts_snapshot[zname] = cnt
                    top_congested = sorted(zone_counts_snapshot.items(), key=lambda x: x[1], reverse=True)[:5]
                    st.session_state['heatmap_summary'] = {
                        'date': selected_date,
                        'time': str(selected_time),
                        'top_congested_zones': top_congested,
                    }

elif menu == "Demand Forecast":
    st.title("Demand Forecast (XGBoost AI)")
    with st.container():
        row1_col1, row1_col2 = st.columns(2)
        with row1_col1: future_weather = st.selectbox("Weather", ["Sunny", "Cloudy", "Rainy", "Snowy"])
        with row1_col2: future_dayname = st.selectbox("Day of Week", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
        is_weekend = 1 if future_dayname in ["Saturday", "Sunday"] else 0

        row2_col1, row2_col2, row2_col3 = st.columns(3)
        with row2_col1: future_holiday = st.selectbox(f"Public Holiday", ["No", "Yes"]); is_holiday = 1 if future_holiday == "Yes" else 0
        is_long_holiday = 0
        if is_holiday:
            with row2_col2: long_holiday_str = st.selectbox("Holiday Type", ["Standard", "Long Weekend/National"]); is_long_holiday = 1 if "Long" in long_holiday_str else 0
        with row2_col3: pre_post_str = st.selectbox("Proximity", ["N/A", "Pre-Holiday", "Post-Holiday"]); is_pre_holiday = 1 if "Pre" in pre_post_str else 0; is_post_holiday = 1 if "Post" in pre_post_str else 0
            
        if st.button("Run XGBoost Forecast", use_container_width=True):
            try:
                ai_model = joblib.load("ai_forecaster.pkl")
                features = joblib.load("ai_features.pkl")
                
                target_zones = [f.replace('zone_', '') for f in features if f.startswith('zone_')]
                if not target_zones: 
                    target_zones = list(ZONES.keys())

                # ✨ [Snowy 지원] XGBoost가 실제로 눈(Snowy) 조건으로 학습되었는지 확인
                weather_col_map = {"Sunny": "Weather_Clean_Sunny", "Cloudy": "Weather_Clean_Cloudy",
                                    "Rainy": "Weather_Clean_Rainy", "Snowy": "Weather_Clean_Snowy"}
                target_weather_col = weather_col_map.get(future_weather, f"Weather_Clean_{future_weather}")
                weather_col_supported = target_weather_col in features
                if future_weather == "Snowy" and not weather_col_supported:
                    st.warning(f"⚠️ 현재 XGBoost 모델(`ai_forecaster.pkl`)에는 '{future_weather}' 조건이 학습되어 있지 않습니다. 눈 관련 트래픽 변동은 반영되지 않고, 날씨 변수가 없는 기본(평시) 상태로 예측됩니다. 정확한 예측을 위해서는 눈 오는 날 데이터를 포함해 모델을 재학습해야 합니다.")

                predictions = {}
                inputs_dict = {} 
                
                for zone in target_zones:
                    input_data = pd.DataFrame(columns=features)
                    input_data.loc[0] = 0 
                    input_data['Is_Weekend'] = is_weekend; input_data['Is_Holiday'] = is_holiday; input_data['Is_Working_Holiday'] = 1 if (is_holiday and not is_weekend) else 0; input_data['Is_Weekend_Holiday'] = 1 if (is_holiday and is_weekend) else 0; input_data['Is_Long_Holiday'] = is_long_holiday; input_data['Is_Pre_Holiday'] = is_pre_holiday; input_data['Is_Post_Holiday'] = is_post_holiday
                    if weather_col_supported: input_data[target_weather_col] = 1
                    if f"DayName_Clean_{future_dayname}" in input_data.columns: input_data[f"DayName_Clean_{future_dayname}"] = 1
                    
                    if f"zone_{zone}" in input_data.columns: 
                        input_data[f"zone_{zone}"] = 1
                    
                    kor_zone_name = AI_ZONE_MAP.get(zone, zone)
                    
                    predictions[zone] = ai_model.predict(input_data)[0]
                    inputs_dict[zone] = input_data.copy() 
                
                st.session_state['latest_forecast'] = predictions
                st.session_state['sim_weather'] = future_weather
                st.session_state['sim_day'] = future_dayname


                with st.expander("🔍 XGBoost 엔진 작동 증명 및 AI 사고 과정 (Explainable AI)", expanded=True):
                    st.markdown(f"**1. 탑재된 인공지능 모듈 확인:** `<class '{type(ai_model).__module__}.{type(ai_model).__name__}'>`")
                    if 'XGB' in type(ai_model).__name__:
                        st.success(f"✅ XGBoost 머신러닝 알고리즘이 정상적으로 로드되었습니다. (총 {len(target_zones)}개 구역 탐지됨)")
                    else:
                        st.warning("⚠️ XGBoost가 아닌 다른 임시 모델이 로드되었습니다.")
                    
                    st.markdown("---")
                    
                    col_xai1, col_xai2 = st.columns([1.5, 1])
                    
                    with col_xai1:
                        st.markdown("**2. AI 결정 요인 심층 분석 (구역별 체급 vs 외부 변동성):**")
                        if hasattr(ai_model, 'feature_importances_'):
                            
                            base_weights = ai_model.feature_importances_
                            combined_weights = np.zeros_like(base_weights)
                            
                            for z in target_zones:
                                if f"zone_{z}" in inputs_dict[z].columns:
                                    current_inputs = inputs_dict[z].iloc[0].astype(float).values
                                    combined_weights += (base_weights * current_inputs)
                                
                            imp_df = pd.DataFrame({'Feature': features, 'Importance': combined_weights})
                            
                            df_zone = imp_df[imp_df['Feature'].str.contains('zone_')].copy()
                            df_ext = imp_df[~imp_df['Feature'].str.contains('zone_')].copy()
                            
                            if df_zone['Importance'].sum() > 0: 
                                df_zone['Importance'] = df_zone['Importance'] / df_zone['Importance'].sum()
                            if df_ext['Importance'].sum() > 0: 
                                df_ext['Importance'] = df_ext['Importance'] / df_ext['Importance'].sum()
                            
                            df_zone = df_zone[df_zone['Importance'] > 0].sort_values('Importance', ascending=False).head(10)
                            df_ext = df_ext[df_ext['Importance'] > 0].sort_values('Importance', ascending=False).head(5)
                            
                            chart_zone = alt.Chart(df_zone).mark_bar(color='#10B981', cornerRadiusEnd=4).encode(
                                x=alt.X('Importance:Q', axis=alt.Axis(format='%', title='')),
                                y=alt.Y('Feature:N', sort='-x', title='구역별 기본 체급 (Top 10)'),
                                tooltip=['Feature', alt.Tooltip('Importance:Q', format='.1%')]
                            ).properties(height=200)
                            
                            chart_ext = alt.Chart(df_ext).mark_bar(color='#F59E0B', cornerRadiusEnd=4).encode(
                                x=alt.X('Importance:Q', axis=alt.Axis(format='%', title='독립 기여도 (100% 환산)')),
                                y=alt.Y('Feature:N', sort='-x', title='외부 환경 요인'),
                                tooltip=['Feature', alt.Tooltip('Importance:Q', format='.1%')]
                            ).properties(height=140)
                            
                            st.altair_chart(alt.vconcat(chart_zone, chart_ext), use_container_width=True)
                            
                            st.caption("💡 **[해석 가이드]** 위쪽 초록색 차트는 마트 구역별 트래픽 랭킹(고정 체급)을, 아래쪽 주황색 차트는 점장님이 방금 선택하신 날씨/요일 조건들이 트래픽 변화에 얼마나 기여했는지 독립적으로 보여줍니다.")
                            
                    with col_xai2:
                        st.markdown("**3. AI 연산기로 전송된 수학적 텐서(Tensor) 통합 데이터:**")
                        if target_zones:
                            combined_input = inputs_dict[target_zones[0]].copy()
                            for z in target_zones[1:]:
                                if f"zone_{z}" in combined_input.columns:
                                    combined_input[f'zone_{z}'] = 1 
                                
                            st.dataframe(combined_input.T.rename(columns={0: 'Value'}), height=380)
                            st.caption(f"💡 총 {len(target_zones)}개 구역의 조건과 환경 정보가 0과 1의 Matrix로 변환되어 주입되었습니다.")

                try:
                    trend_df = pd.read_csv("time_trend_light.csv")

                    # 평소(전체 기간 평균) 비율 — 베이스라인용
                    overall_ratio = trend_df.groupby('time_str')['visitors'].sum() / trend_df['visitors'].sum()

                    # ✨ [신규] 미래 조건(요일유형+날씨)과 유사한 과거 날짜만 골라 만든 시간대별 비율
                    matched_ratio, match_level, matched_days = get_condition_matched_hourly_ratio(
                        trend_df, df_weather, future_weather, is_weekend
                    )
                    matched_ratio = matched_ratio.reindex(overall_ratio.index, fill_value=0)
                    if matched_ratio.sum() > 0:
                        matched_ratio = matched_ratio / matched_ratio.sum()
                    else:
                        matched_ratio = overall_ratio

                    total_predicted = sum(predictions.values()) 
                    
                    base_total_predicted = 0
                    for zone in target_zones:
                        base_input = pd.DataFrame(columns=features)
                        base_input.loc[0] = 0
                        base_input['Weather_Clean_Sunny'] = 1
                        base_input['DayName_Clean_Wednesday'] = 1
                        if f"zone_{zone}" in base_input.columns: 
                            base_input[f"zone_{zone}"] = 1
                        base_total_predicted += ai_model.predict(base_input)[0]

                    pred_curve = pd.DataFrame({
                        'Time_Str': matched_ratio.index,
                        'Expected Visitors': matched_ratio.values * total_predicted,
                        'Baseline': overall_ratio.values * base_total_predicted
                    })
                    
                    pred_curve['Upper Bound'] = pred_curve['Expected Visitors'] * 1.15
                    pred_curve['Lower Bound'] = pred_curve['Expected Visitors'] * 0.85
                    
                    base_date = pd.to_datetime("2026-01-01")
                    pred_curve['Time'] = pd.to_datetime(base_date.strftime('%Y-%m-%d') + ' ' + pred_curve['Time_Str'])
                    
                    st.markdown("<br>#### Forecasted Traffic Curve (유사조건 기반 시간대별 예측)", unsafe_allow_html=True)
                    st.caption(f"🔎 매칭 방식: **{match_level}** (과거 {matched_days}일 데이터 기반) — {future_weather} · {future_dayname} 조건과 유사한 날들의 시간대별 패턴을 오늘의 예측 총량({total_predicted:,.0f}명)에 맞춰 스케일링했습니다.")
                    
                    band_chart = alt.Chart(pred_curve).mark_area(
                        interpolate='monotone', color='#8B5CF6', opacity=0.15
                    ).encode(
                        x=alt.X('Time:T', axis=alt.Axis(format='%H:%M', grid=True, gridColor='#475569', gridDash=[4, 4], gridWidth=0.8, tickCount=15, domainColor='#334155')),
                        y=alt.Y('Lower Bound:Q', axis=alt.Axis(gridColor='#334155', domainColor='#334155', title='방문객 수 (명)')),
                        y2='Upper Bound:Q'
                    )
                    
                    baseline_chart = alt.Chart(pred_curve).mark_line(
                        interpolate='monotone', color='#94A3B8', strokeWidth=2, strokeDash=[5, 5]
                    ).encode(
                        x='Time:T',
                        y='Baseline:Q'
                    )
                    
                    main_line = alt.Chart(pred_curve).mark_line(
                        interpolate='monotone', color='#A78BFA', strokeWidth=3.5
                    ).encode(
                        x='Time:T', 
                        y='Expected Visitors:Q',
                        tooltip=[alt.Tooltip('Time:T', format='%H:%M', title='시간'), alt.Tooltip('Expected Visitors:Q', format=',.0f', title='오늘 예상 (명)'), alt.Tooltip('Baseline:Q', format=',.0f', title='평소 평균 (명)')]
                    )
                    
                    final_chart = (band_chart + baseline_chart + main_line).properties(height=300)
                    st.altair_chart(final_chart, use_container_width=True)
                    
                    st.caption(f"💡 **[차트 가이드]** 🟪 진한 실선: **{future_weather}·{future_dayname}**와 유사한 과거 조건 기반 예측 추이 / ⬜ 회색 점선: 평소(수요일/맑음) 평균 추이 / 옅은 보라색 띠: AI 예측 오차 범위(±15%)")

                    # ✨ [LLM 연동] 시간대별 예측 곡선 요약을 session_state에 저장
                    peak_row = pred_curve.loc[pred_curve['Expected Visitors'].idxmax()]
                    st.session_state['timeseries_forecast_summary'] = {
                        'weather': future_weather, 'day': future_dayname,
                        'match_level': match_level, 'matched_days': int(matched_days),
                        'total_predicted': float(total_predicted),
                        'peak_time': str(peak_row['Time_Str']), 'peak_visitors': float(peak_row['Expected Visitors']),
                    }
                except Exception as e: 
                    st.error(f"차트 렌더링 에러: {e}")

                st.markdown("<hr style='margin: 40px 0 20px 0; border-color: #334155;'>", unsafe_allow_html=True)
                
                st.markdown("#### 🗣️ AI 매니저 종합 운영 브리핑")
                
                briefing_elements = []
                if "Snowy" in future_weather: briefing_elements.append("**[눈 오는 날씨]**")
                elif "Rainy" in future_weather: briefing_elements.append("**[비 오는 날씨]**")
                elif "Cloudy" in future_weather: briefing_elements.append("**[흐린 날씨]**")
                else: briefing_elements.append("**[맑은 날씨]**")
                
                if is_pre_holiday: briefing_elements.append("**[공휴일 전날]**")
                elif is_post_holiday: briefing_elements.append("**[공휴일 직후]**")
                elif is_weekend: briefing_elements.append("**[주말]**")
                else: briefing_elements.append(f"**[{future_dayname}]**")

                briefing_intro = f"점장님! 내일은 {'와 '.join(briefing_elements)} 요인이 겹치는 날입니다. "
                
                if is_pre_holiday: 
                    briefing_detail = "연휴를 준비하는 목적성 쇼핑객이 몰리면서 **주류와 육류(축산)** 코너 등 파티 용품의 트래픽이 폭발할 것으로 예상됩니다. 해당 구역의 메인 매대를 비우고 행사 상품을 전진 배치하는 '공격적 투트랙 전략'을 제안합니다!"
                elif "Snowy" in future_weather:
                    briefing_detail = "눈이 오면 외부 이동이 번거로워지면서 고객 수 자체는 줄 수 있지만, 방문한 고객은 **국물요리(라면), 냉동식품, 보온·방한 관련 생활용품** 위주로 목적성 구매를 하는 경향이 있습니다. 해당 구역 재고를 넉넉히 확보하고, 매장 입구 안전(제설·미끄럼 방지)에도 신경 써 주세요. (⚠️ 이 조건은 AI 모델이 충분히 학습하지 못했을 수 있으니 실제 트래픽과 비교하며 참고해 주세요.)"
                elif "Rainy" in future_weather:
                    briefing_detail = "비가 오기 때문에 고객들이 매장 전체를 둘러보기보다는 **라면(국물요리), 퍼스널케어(우산/위생)** 등 목적지 위주로 빠르게 쇼핑하고 나갈 확률이 높습니다. 해당 상품들을 입구 쪽 통로로 끌어내어 동선을 단축시켜 주는 전략이 유효합니다."
                elif is_weekend:
                    briefing_detail = "주말 특성상 가족 단위의 탐색형 고객이 많습니다. **장난감, 식품코너, 행사매대** 주변에서 연관 구매(Cross-selling)가 많이 일어날 수 있도록 시식 코너나 팝업을 활성화해 객단가를 높여주세요."
                else:
                    briefing_detail = "평이한 조건이므로 마트의 기본 뼈대인 **냉동식품과 채소 코너** 등 신선/필수 식품 위주의 안정적인 기본 재고 관리에 집중해 주시면 됩니다."

                st.info(f"{briefing_intro}\n\n👉 {briefing_detail}")
                
                st.markdown("<br>#### 🔥 오늘의 집중 관리 구역 (평소 대비 트래픽 변화량)", unsafe_allow_html=True)
                
                insight_data = []
                for zone, traffic in predictions.items():
                    base_input = pd.DataFrame(columns=features)
                    base_input.loc[0] = 0
                    base_input['Weather_Clean_Sunny'] = 1
                    base_input['DayName_Clean_Wednesday'] = 1
                    if f"zone_{zone}" in base_input.columns: 
                        base_input[f"zone_{zone}"] = 1
                    
                    base_pred = ai_model.predict(base_input)[0]
                    delta = traffic - base_pred
                    delta_pct = (delta / base_pred * 100) if base_pred > 0 else 0
                    
                    insight_data.append({
                        'Zone': zone,
                        'Traffic': traffic,
                        'Delta_Pct': delta_pct,
                        'Delta_Raw': delta
                    })
                
                insight_data.sort(key=lambda x: abs(x['Delta_Pct']), reverse=True)
                
                col_i1, col_i2 = st.columns(2)
                for idx, data in enumerate(insight_data[:6]):
                    zone = data['Zone']
                    traffic = data['Traffic']
                    pct = data['Delta_Pct']
                    raw = data['Delta_Raw']
                    
                    if pct > 5:
                        box_color = "rgba(16, 185, 129, 0.1)" 
                        border_color = "#10B981"
                        icon = "🔺"
                        pct_color = "#10B981"
                        action = "수요 급증! 결품 방지를 위해 재고 1.5배 보충 및 매대 전진 배치 요망"
                    elif pct < -5:
                        box_color = "rgba(244, 63, 94, 0.1)" 
                        border_color = "#F43F5E"
                        icon = "🔻"
                        pct_color = "#F43F5E"
                        action = "트래픽 감소 예상. 해당 구역 전담 인력을 타 바쁜 구역으로 재배치 고려"
                    else:
                        box_color = "rgba(148, 163, 184, 0.05)" 
                        border_color = "#475569"
                        icon = "➖"
                        pct_color = "#94A3B8"
                        action = "평소와 유사한 안정적 트래픽. 기존 발주 및 운영 매뉴얼 유지"
                        
                    card_html = f"""
                    <div style="background-color: {box_color}; border-left: 4px solid {border_color}; padding: 15px; border-radius: 6px; margin-bottom: 15px;">
                        <h4 style="margin: 0 0 5px 0; color: #F8FAFC; font-size: 16px;">{zone}</h4>
                        <div style="display: flex; align-items: baseline; gap: 10px; margin-bottom: 5px;">
                            <span style="font-size: 22px; font-weight: bold; color: #F8FAFC;">{traffic:,.0f}명</span>
                            <span style="font-size: 14px; font-weight: bold; color: {pct_color};">{icon} 평소 대비 {abs(pct):.1f}% ({raw:+,.0f}명)</span>
                        </div>
                        <p style="margin: 0; font-size: 13px; color: #CBD5E1;">💡 {action}</p>
                    </div>
                    """
                    if idx % 2 == 0:
                        with col_i1: st.markdown(card_html, unsafe_allow_html=True)
                    else:
                        with col_i2: st.markdown(card_html, unsafe_allow_html=True)

            except Exception as e: 
                st.error(f"XGBoost 모델을 로드하거나 실행하는 중 오류가 발생했습니다. (파일이 있는지 확인하세요): {e}")
# ✨ [LSTM AI 정상화] AI 맞춤 조건 시뮬레이터 (진짜 데이터 기반 시계열 주입)
elif menu == "AI 맞춤 조건 시뮬레이터":
    st.title("🎯 AI 맞춤 조건 트래픽 시뮬레이터 (LSTM)")
    st.markdown("설정한 요일, 날씨, 시간대를 바탕으로 **실제 일치하는 과거 데이터의 흐름을 추적하여 LSTM 모델이 정밀 예측**합니다.")

    @st.cache_resource
    def load_lstm_assets():
        # 모델 로드 시 compile=False 옵션으로 버전 충돌 방지
        model = keras.models.load_model('lstm_traffic_model.h5', compile=False) 
        scaler = joblib.load('traffic_scaler.pkl')
        zone_cols = joblib.load('zone_columns.pkl')
        return model, scaler, zone_cols
        
    try:
        lstm_model, scaler, zone_cols = load_lstm_assets()
        
        st.markdown("#### ⚙️ 시뮬레이션 환경 설정")
        col1, col2, col3, col4 = st.columns(4)
        with col1: 
            sim_weather = st.selectbox("날씨 설정", ["Sunny", "Cloudy", "Rainy", "Snow"])
            w_val = {"Sunny": 0, "Cloudy": 1, "Rainy": 2, "Snow": 3}[sim_weather]
        with col2: 
            sim_weekend = st.selectbox("요일 구분", ["평일", "주말/공휴일"])
            wk_val = 1 if "주말" in sim_weekend else 0
        with col3: 
            sim_hour = st.slider("시간 (Hour)", 10, 23, 14)
        with col4: 
            sim_minute = st.selectbox("분 (Minute)", [0, 10, 20, 30, 40, 50])

        if st.button("🚀 LSTM 시뮬레이션 가동", use_container_width=True, type="primary"):
            if df_all is None or df_all.empty:
                st.error("분석할 과거 세션 데이터(df_all)가 로드되지 않았습니다.")
            else:
                with st.spinner("과거 데이터 패턴 탐색 및 LSTM 딥러닝 추론 중..."):
                    # 1. 사용자가 선택한 조건에 부합하는 날짜 찾기
                    matched_dates = []
                    for d_str, w_info in weather_info.items():
                        try:
                            is_we = 1 if pd.to_datetime(d_str).weekday() >= 5 else 0
                        except:
                            is_we = 0
                        weather_match = re.search(r'\[(.*?)\]', w_info)
                        weather_name = weather_match.group(1) if weather_match else ""
                        
                        if is_we == wk_val and sim_weather.lower() in weather_name.lower():
                            matched_dates.append(d_str)
                    
                    if not matched_dates:
                        matched_dates = df_all['date'].unique().tolist()

                    # ★ [수정할 부분: 임시 데이터프레임 생성 시 exit_time_int도 같이 만들어줍니다]
                    df_sim = df_all[df_all['date'].isin(matched_dates)].copy()
                    df_sim['enter_time_int'] = pd.to_numeric(df_sim['enter_time'], errors='coerce').fillna(-1).astype(int)
                    # exit_time도 정수로 변환 (결측치는 아주 큰 숫자로 채워 체류 중인 것으로 간주)
                    df_sim['exit_time_int'] = pd.to_numeric(df_sim['exit_time'], errors='coerce').fillna(999999).astype(int)

                    target_time = datetime.datetime(2026, 3, 31, sim_hour, sim_minute)
                    sequence_data = []
                    
                    # 2. 10초 단위 정수(0~8640)를 이용한 초고속 과거 데이터 슬라이싱
                    for i in range(6, 0, -1):
                        p_time = target_time - datetime.timedelta(minutes=10 * i)
                        
                        start_idx = (p_time.hour * 3600 + p_time.minute * 60) // 10
                        end_idx = start_idx + 60 
                        
                        # ★ [클로드의 완벽한 Overlap 공식 적용]
                        time_filtered = df_sim[
                            (df_sim['enter_time_int'] < end_idx) & 
                            (df_sim['exit_time_int'] >= start_idx)
                        ]
                        
                        step_zone_counts = []
                        for z_col in zone_cols:
                            kor_zone_names = session_zones_for_ai_zone(z_col)
                            if kor_zone_names:
                                visitors = time_filtered[time_filtered['zone'].isin(kor_zone_names)]['real_user_id'].nunique()
                            else:
                                visitors = 0
                            step_zone_counts.append(visitors)
                        
                        step_features = step_zone_counts + [w_val, wk_val, p_time.hour, p_time.minute]
                        sequence_data.append(step_features)
                    
                    # 3. 모델 주입 및 예측
                    seq_df = pd.DataFrame(sequence_data).fillna(0)
                    
                    # 혹시 모델이 요구하는 피처 수와 안 맞을 경우를 대비한 안전장치
                    expected_features = len(zone_cols) + 4
                    if seq_df.shape[1] != expected_features:
                        st.error(f"데이터 피처 개수 오류: 모델은 {expected_features}개를 원하지만 {seq_df.shape[1]}개가 들어갔습니다. AI_ZONE_MAP을 확인하세요.")
                        st.stop()

                    scaled_in = scaler.transform(seq_df)
                    pred_scaled = lstm_model.predict(np.array([scaled_in]))
                    
                    dummy = np.zeros((1, len(zone_cols) + 4))
                    dummy[0, :pred_scaled.shape[1]] = pred_scaled[0] 
                    pred_actual = scaler.inverse_transform(dummy)[0, :pred_scaled.shape[1]]
                    
                    preds = {ai_zone_display_name(z): max(0, int(v)) for z, v in zip(zone_cols, pred_actual)}

                    # 4. 시각화
                    swards_df = pd.read_csv('swards (1).csv')
                    fx, fy = [], []
                    z_coords = swards_df.groupby('description')[['x', 'y']].mean().to_dict('index')
                    
                    for z_eng, v in zip(zone_cols, pred_actual):
                        if z_eng in z_coords and v > 0:
                            cx, cy = z_coords[z_eng]['x'], z_coords[z_eng]['y']
                            fx.extend(np.clip(np.random.normal(cx, 25, int(v)), 0, 663))
                            fy.extend(np.clip(np.random.normal(cy, 25, int(v)), 0, 500))

                    c_chart, c_insight = st.columns([2.5, 1])
                    with c_chart:
                        fig, ax = plt.subplots(figsize=(10, 7), dpi=150)
                        fig.patch.set_facecolor('#0F172A')
                        ax.set_facecolor('#0F172A')
                        if os.path.exists('map_image.jpg'): 
                            ax.imshow(mpimg.imread('map_image.jpg'), extent=[0, 663, 500, 0], zorder=1, alpha=0.55)
                        else: 
                            ax.set_xlim(0, 663); ax.set_ylim(500, 0); ax.invert_yaxis()
                        
                        if fx:
                            # ✨ [Heatmap Analysis와 통일] magma(어두운 저값) 대신 Reds(밝은 저값) 컬러맵 사용
                            h, x, y = np.histogram2d(fy, fx, bins=[100, 132], range=[[0, 500], [0, 663]])
                            k = gaussian_filter(h, 4.0)
                            mv = np.max(k)
                            if mv > 0: 
                                ax.imshow(k, extent=[0, 663, 500, 0], cmap='Reds', alpha=0.6, zorder=3, vmin=mv*0.01, vmax=mv*0.15)
                        ax.axis('off')
                        st.pyplot(fig)
                    
                    with c_insight:
                        top3 = sorted(preds.items(), key=lambda x: x[1], reverse=True)[:3]
                        st.markdown(f"""
                        <div style="background-color:#1E293B; padding:20px; border-radius:8px; border-left:4px solid #10B981;">
                            <p style="color:#94A3B8; font-size:13px;">타겟 시점: {sim_hour:02d}:{sim_minute:02d} | {sim_weather}</p>
                            <b style="color:#38BDF8;">🔥 예상 혼잡 TOP 3 구역</b>
                            <ul style="margin-top:10px; color:#CBD5E1; font-size:14px;">
                                <li><b>{top3[0][0]}</b>: {top3[0][1]}명</li>
                                <li><b>{top3[1][0]}</b>: {top3[1][1]}명</li>
                                <li><b>{top3[2][0]}</b>: {top3[2][1]}명</li>
                            </ul>
                        </div>
                        """, unsafe_allow_html=True)
                        st.success("✅ 실제 데이터 기반 LSTM 추론 완료!")
                        
                        st.session_state['latest_forecast'] = preds
                        st.session_state['sim_weather'] = sim_weather
                        st.session_state['sim_day'] = sim_weekend
                        
    except Exception as e: 
        st.error(f"LSTM 로드 및 예측 실패: {e}")

# ✨ [완성판] Layout Simulator (동선 복구 + 지색 개선 + 전문 리포트 추가)
elif menu == "Layout Simulator":
    st.title("Hybrid Layout Simulator (XGBoost + Spatial)")
    st.markdown("XGBoost의 기상/요일 예측치에 공간 물리 엔진을 결합하여 **가장 정밀한 매대 교체 효과**를 시뮬레이션합니다.")

    if df_all is not None:
        # 🛠️ 1단계: 조건 및 교체 대상 설정
        with st.container():
            col_in1, col_in2 = st.columns([1.5, 1])
            with col_in1:
                with st.expander("⚙️ 시뮬레이션 환경 조건 (XGBoost 기반)", expanded=True):
                    c1, c2, c3 = st.columns(3)
                    sim_weather = c1.selectbox("가상 날씨", ["Sunny", "Cloudy", "Rainy", "Snowy"], key="sim_w")
                    sim_day = c2.selectbox("가상 요일", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], index=5, key="sim_d")
                    sim_holiday = c3.selectbox("공휴일 여부", ["No", "Yes"], key="sim_h")
            with col_in2:
                with st.expander("🔄 매대 교체 대상 선택", expanded=True):
                    zone_list = list(ZONES.keys())
                    swap_a = st.selectbox("구역 A", zone_list, index=zone_list.index('라면') if '라면' in zone_list else 0)
                    swap_b = st.selectbox("구역 B", zone_list, index=zone_list.index('주류') if '주류' in zone_list else 1)

        if swap_a == swap_b: 
            st.warning("서로 다른 두 구역을 선택해 주세요.")
        else:
            if st.button("🚀 하이브리드 시뮬레이션 가동", use_container_width=True, type="primary"):
                with st.spinner("XGBoost 예측치와 공간 물리 엔진을 연동하여 분석 중입니다..."):
                    # --- [A] XGBoost 기반 베이스라인 예측 (현재 환경 조건 적용) ---
                    try:
                        ai_model = joblib.load("ai_forecaster.pkl")
                        features = joblib.load("ai_features.pkl")
                        
                        def get_xgb_pred(zone_name):
                            input_data = pd.DataFrame(columns=features); input_data.loc[0] = 0
                            input_data['Is_Weekend'] = 1 if sim_day in ["Saturday", "Sunday"] else 0
                            input_data['Is_Holiday'] = 1 if sim_holiday == "Yes" else 0
                            if f"Weather_Clean_{sim_weather}" in input_data.columns: input_data[f"Weather_Clean_{sim_weather}"] = 1
                            if f"DayName_Clean_{sim_day}" in input_data.columns: input_data[f"DayName_Clean_{sim_day}"] = 1
                            if f"zone_{zone_name}" in input_data.columns: input_data[f"zone_{zone_name}"] = 1
                            return ai_model.predict(input_data)[0]

                        zone_predictions = {z: get_xgb_pred(z) for z in ZONES.keys()}
                    except:
                        # 모델 로드 실패 시 평균 데이터로 대체
                        zone_predictions = df_all['zone'].value_counts().to_dict()

                    # --- [B] 수학적 거리 변화율 계산 및 동선 생성 ---
                    orig_centers = {node: ((ZONES[node]['x_min']+ZONES[node]['x_max'])/2, (ZONES[node]['y_min']+ZONES[node]['y_max'])/2) for node in ZONES}
                    sim_centers = orig_centers.copy()
                    sim_centers[swap_a], sim_centers[swap_b] = orig_centers[swap_b], orig_centers[swap_a]

                    flow_df = df_all.copy()
                    if 'next_zone' not in flow_df.columns:
                        flow_df = flow_df.sort_values(['real_user_id', 'enter_time'])
                        flow_df['next_zone'] = flow_df.groupby('real_user_id')['zone'].shift(-1)
                    
                    flow_counts = flow_df.dropna(subset=['next_zone']).groupby(['zone', 'next_zone']).size().reset_index(name='weight')
                    
                    sim_zone_pop = zone_predictions.copy()
                    top_flows_data = []

                    for idx, row in flow_counts.iterrows():
                        u, v = row['zone'], row['next_zone']
                        if u in sim_centers and v in sim_centers:
                            old_d = math.hypot(orig_centers[u][0]-orig_centers[v][0], orig_centers[u][1]-orig_centers[v][1])
                            new_d = math.hypot(sim_centers[u][0]-sim_centers[v][0], sim_centers[u][1]-sim_centers[v][1])
                            if old_d != new_d and old_d > 0 and new_d > 0:
                                # 거리에 따른 방문 확률 변화율 (물리 엔진)
                                ratio = max(0.6, min(old_d / new_d, 1.8)) 
                                new_weight = row['weight'] * ratio
                                diff = new_weight - row['weight']
                                
                                sim_zone_pop[u] += diff * 0.1 # 유입 가중치 반영
                                sim_zone_pop[v] += diff * 0.1
                                
                                top_flows_data.append({'zone': u, 'next_zone': v, 'weight': new_weight})
                            else:
                                top_flows_data.append({'zone': u, 'next_zone': v, 'weight': row['weight']})

                    # 렌더링용 G 생성
                    G_sim = nx.DiGraph()
                    for z in ZONES: G_sim.add_node(z)
                    
                    # 가중치 순으로 상위 동선만 추가 (너무 많으면 지저분함)
                    sim_flows_df = pd.DataFrame(top_flows_data).sort_values('weight', ascending=False).head(70)
                    for _, r in sim_flows_df.iterrows():
                        G_sim.add_edge(r['zone'], r['next_zone'], weight=r['weight'])

                    # --- [C] 시각화 및 리포트 섹션 ---
                    st.markdown("<br>#### 🔮 Simulation Result Map (with Predicted Flows)", unsafe_allow_html=True)
                    st.caption(f"예측 조건: {sim_weather} | {sim_day} | 공휴일({sim_holiday}) -> {swap_a} ↔ {swap_b} 교체 시")
                    
                    map_col, metric_col = st.columns([2.5, 1])
                    
                    with map_col:
                        fig_sim, ax_sim = plt.subplots(figsize=(10, 7), dpi=150)
                        # ✨ [개선] 배경을 흰색으로 변경하고 지도 선명도 강화
                        fig_sim.patch.set_facecolor('#FFFFFF'); ax_sim.set_facecolor('#FFFFFF')
                        if os.path.exists('map_image.jpg'): 
                            ax_sim.imshow(mpimg.imread('map_image.jpg'), extent=[0, 663, 500, 0], alpha=0.8) # alpha 상향
                        
                        # 노드 색상 세팅
                        node_colors = []
                        for node in G_sim.nodes():
                            d = sim_zone_pop[node] - zone_predictions[node]
                            if node in [swap_a, swap_b]: node_colors.append('#8B5CF6') # 대상은 보라색
                            elif d > 0.5: node_colors.append('#10B981') # 증가 초록
                            elif d < -0.5: node_colors.append('#F43F5E') # 감소 빨강
                            else: node_colors.append('#334155') # 변화없음 회색
                        
                        max_weight = sim_flows_df['weight'].max() if not sim_flows_df.empty else 1
                        edge_widths = [(G_sim[u][v]['weight'] / max_weight) * 4 + 1.0 for u, v in G_sim.edges()] # 두께 상향

                        # 동선 화살표 그리기
                        nx.draw_networkx_edges(G_sim, sim_centers, ax=ax_sim, width=edge_widths, edge_color='#6366F1', arrowsize=15, alpha=0.8, connectionstyle='arc3,rad=0.15')
                        
                        # 노드 및 라벨
                        nx.draw_networkx_nodes(G_sim, sim_centers, ax=ax_sim, node_size=600, node_color=node_colors, edgecolors='#334155', linewidths=1)
                        nx.draw_networkx_labels(G_sim, sim_centers, ax=ax_sim, font_family=plt.rcParams['font.family'], font_size=8, font_weight='bold', font_color='#F8FAFC', bbox=dict(facecolor='#1E293B', alpha=0.8, edgecolor='none', boxstyle='round,pad=0.2'))
                        
                        ax_sim.axis('off'); st.pyplot(fig_sim)

                    with metric_col:
                        st.markdown("<div style='height:30px;'></div>", unsafe_allow_html=True)
                        diff_a = sim_zone_pop[swap_a] - zone_predictions[swap_a]
                        diff_b = sim_zone_pop[swap_b] - zone_predictions[swap_b]
                        st.metric(f"{swap_a} 예측", f"{int(sim_zone_pop[swap_a]):,}명", f"{diff_a:+,.1f}명", help="XGBoost 예측치에 물리 엔진 변화율을 적용한 최종 값")
                        st.markdown("<div style='height:20px;'></div>", unsafe_allow_html=True)
                        st.metric(f"{swap_b} 예측", f"{int(sim_zone_pop[swap_b]):,}명", f"{diff_b:+,.1f}명")
                        st.markdown("<div style='height:30px;'></div>", unsafe_allow_html=True)
                        st.caption("🟢 초록: 트래픽 증가 구역\n\n🔴 빨강: 트래픽 감소 구역")

                        # ✨ [LLM 연동] 레이아웃 시뮬레이션 결과를 session_state에 저장
                        st.session_state['layout_sim_summary'] = {
                            'swap_a': swap_a, 'swap_b': swap_b,
                            'diff_a': diff_a, 'diff_b': diff_b,
                            'weather': sim_weather, 'day': sim_day, 'holiday': sim_holiday,
                        }

                    # ✨ [신규] 전문 데이터 분석 리포트 섹션 추가
                    st.markdown("<hr style='margin: 30px 0; border-color: #334155;'>", unsafe_allow_html=True)
                    st.markdown("### 📊 시뮬레이션 심층 분석 보고서")
                    
                    rep_col1, rep_col2 = st.columns(2)
                    
                    with rep_col1:
                        st.markdown("#### 🏆 주요 수혜(낙수 효과) 구역 Top 3")
                        beneficiaries = []
                        for node in ZONES.keys():
                            if node not in [swap_a, swap_b]:
                                diff = sim_zone_pop[node] - zone_predictions[node]
                                if diff > 0: beneficiaries.append({'Zone': node, 'Diff': diff})
                        
                        if beneficiaries:
                            df_ben = pd.DataFrame(beneficiaries).sort_values('Diff', ascending=False).head(3)
                            for idx, row in df_ben.iterrows():
                                st.markdown(f"""
                                <div style="background-color: #1E293B; padding: 12px; border-radius: 6px; border-left: 3px solid #10B981; margin-bottom: 10px;">
                                    <span style="color: #CBD5E1; font-size: 14px;">{idx+1}위</span>
                                    <span style="color: #F8FAFC; font-weight: bold; font-size: 16px; margin-left: 10px;">{row['Zone']}</span>
                                    <span style="color: #10B981; font-weight: bold; float: right;">+{row['Diff']:.1f}명</span>
                                </div>
                                """, unsafe_allow_html=True)
                        else:
                            st.write("뚜렷한 반사이익을 얻은 주변 구역이 없습니다.")

                    with rep_col2:
                        st.markdown("#### ⚠️ 주의(트래픽 감소) 구역 Top 3")
                        losers = []
                        for node in ZONES.keys():
                            if node not in [swap_a, swap_b]:
                                diff = sim_zone_pop[node] - zone_predictions[node]
                                if diff < 0: losers.append({'Zone': node, 'Diff': diff})
                        
                        if losers:
                            df_los = pd.DataFrame(losers).sort_values('Diff', ascending=True).head(3)
                            for idx, row in df_los.iterrows():
                                st.markdown(f"""
                                <div style="background-color: #1E293B; padding: 12px; border-radius: 6px; border-left: 3px solid #F43F5E; margin-bottom: 10px;">
                                    <span style="color: #CBD5E1; font-size: 14px;">{idx+1}위</span>
                                    <span style="color: #F8FAFC; font-weight: bold; font-size: 16px; margin-left: 10px;">{row['Zone']}</span>
                                    <span style="color: #F43F5E; font-weight: bold; float: right;">{row['Diff']:.1f}명</span>
                                </div>
                                """, unsafe_allow_html=True)
                        else:
                            st.write("트래픽이 크게 감소한 주변 구역이 없습니다.")

                    # Gemini AI의 하이브리드 리포트
                    if HAS_GENAI:
                        st.markdown("<br>", unsafe_allow_html=True)
                        with st.spinner("Gemini AI가 하이브리드 데이터를 기반으로 전략 리포트를 생성 중입니다..."):
                            try:
                                if "GEMINI_API_KEY" not in st.secrets:
                                    st.error("🔑 스트림릿 설정(Secrets)에 'GEMINI_API_KEY'가 등록되지 않았습니다!")
                                else:
                                    genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
                                    valid_model_name = pick_gemini_text_model()
                                                
                                    if valid_model_name:
                                        model = genai.GenerativeModel(valid_model_name)
                                        prompt = f"""
                                        당신은 마트 데이터 분석 전문가입니다. {sim_weather} 날씨의 {sim_day} 상황(공휴일 {sim_holiday})을 가정한 XGBoost 예측치에 
                                        공간 거리 알고리즘을 결합하여 '{swap_a}'와 '{swap_b}' 구역 위치 변경 시뮬레이션을 수행했습니다.
                                        그 결과 {swap_a}는 {diff_a:+.1f}명, {swap_b}는 {diff_b:+.1f}명의 트래픽 변화가 예상됩니다.
                                        이 하이브리드 결과의 전략적 의미와 현장 적용 시 주의사항을 전문적으로 분석해줘.
                                        """
                                        res = model.generate_content(prompt)
                                        st.info(res.text)
                            except Exception as e:
                                st.error(f"🤖 AI 에러 상세 원인: {e}")

# ✨ [기능 복구 완료] LLM 어드바이저 (실시간 데이터 컨텍스트 포함)
elif menu == "LLM Assistant":
    st.title("LLM Operations Advisor")
    if not HAS_GENAI: 
        st.error("google-generativeai module not found.")
    else:
        with st.container():
            try:
                if "GEMINI_API_KEY" in st.secrets:
                    genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
                else:
                    raise ValueError("Secrets 설정에 GEMINI_API_KEY가 없습니다.")
                
                ai_model_name = pick_gemini_text_model()
                
                system_context = (
                    "당신은 리테일 매장의 공간 분석 및 운영 어드바이저입니다.\n\n"
                    "## 답변 스타일 규칙 (반드시 지킬 것)\n"
                    "1. 서론·인사말·불필요한 배경 설명 없이 바로 본론부터 답하세요.\n"
                    "2. 장황한 문장을 나열하지 말고, 가능하면 마크다운 **표(table)**로 정리해서 보여주세요. "
                    "(예: 구역별 수치 비교, 페르소나별 비율, 날씨별 변화 등은 전부 표로)\n"
                    "3. 표로 담기 어려운 제안·전략만 표 아래에 짧은 불릿(-) 2~4개로 추가하세요. 긴 서술형 문단은 쓰지 마세요.\n"
                    "4. 전체 답변은 꼭 필요한 경우가 아니면 표 1~2개 + 짧은 불릿 몇 개 정도의 분량을 넘기지 마세요.\n\n"
                    "다음은 현재 대시보드에서 분석 중인 실시간 데이터 맥락입니다:\n"
                )
                
                # 1. 기본 과거 누적 데이터
                if df_all is not None and not df_all.empty:
                    total_visitors = df_all['real_user_id'].nunique()
                    top_zone = df_all['zone'].value_counts().index[0]
                    total_stay_hrs = df_all['stay_sec'].sum() / 3600 if 'stay_sec' in df_all.columns else 0
                    system_context += f"- [기본 데이터] 누적 방문객: {total_visitors:,.0f}명, 총 체류: {total_stay_hrs:,.0f}시간, 인기 구역: {top_zone}\n"
                
                # 2. [핵심] 사용자가 방금 시뮬레이션한 '최신 수요 예측 결과' 동적 주입
                if 'latest_forecast' in st.session_state:
                    preds = st.session_state['latest_forecast']
                    # 혼잡도가 높은 Top 3 구역만 추려서 전달
                    top_3_preds = sorted(preds.items(), key=lambda x: x[1], reverse=True)[:3]
                    pred_str = ", ".join([f"{k}({v:,.0f}명)" for k, v in top_3_preds])
                    
                    system_context += f"\n- [최신 수요 예측 시뮬레이션 결과]\n"
                    system_context += f"  * 가상 환경: {st.session_state.get('sim_weather', '알 수 없음')}, {st.session_state.get('sim_day', '알 수 없음')}\n"
                    system_context += f"  * 폭발적 트래픽 집중 예상 구역 Top 3: {pred_str}\n"

                # 2-1. [신규] 시간대별 트래픽 예측(Forecasted Traffic Curve) 결과 주입
                if 'timeseries_forecast_summary' in st.session_state:
                    ts = st.session_state['timeseries_forecast_summary']
                    system_context += f"\n- [시간대별 트래픽 예측 - {ts['weather']}·{ts['day']}]\n"
                    system_context += f"  * 예측 총량: {ts['total_predicted']:,.0f}명 (매칭 방식: {ts['match_level']}, 과거 {ts['matched_days']}일 데이터 기반)\n"
                    system_context += f"  * 예상 피크 시간대: {ts['peak_time']} ({ts['peak_visitors']:,.0f}명)\n"

                # 3. [신규] 고객 페르소나(Customer Persona) 분석 결과 주입
                if 'persona_summary' in st.session_state:
                    ps = st.session_state['persona_summary']
                    system_context += f"\n- [고객 페르소나 분석 결과 - {ps['date']}]\n"
                    for p_name, (cnt, pct) in ps['counts_pct'].items():
                        top_zones_str = ", ".join(ps['top_zones'].get(p_name, [])) or "데이터 없음"
                        system_context += f"  * {p_name}: {pct:.1f}% ({cnt:,}명), 대표 구역: {top_zones_str}\n"

                # 4. [신규] 날씨 영향(Weather Impact) 분석 결과 주입
                if 'weather_impact_summary' in st.session_state:
                    ws = st.session_state['weather_impact_summary']
                    surge_str = ", ".join([f"{r['zone']}(+{r['Change_Pct']:.0f}%)" for r in ws['surge_zones']]) or "없음"
                    drop_str = ", ".join([f"{r['zone']}({r['Change_Pct']:.0f}%)" for r in ws['drop_zones']]) or "없음"
                    system_context += f"\n- [날씨 영향 분석: {ws['weather_a']} vs {ws['weather_b']}]\n"
                    system_context += f"  * 일평균 방문객: {ws['weather_a']} {ws['visitors_a']:,.0f}명({ws.get('days_a', '?')}일) vs {ws['weather_b']} {ws['visitors_b']:,.0f}명({ws.get('days_b', '?')}일), 요일유형: {ws.get('day_type', '전체')}\n"
                    system_context += f"  * {ws['weather_b']}일 때 급증 구역: {surge_str}\n"
                    system_context += f"  * {ws['weather_b']}일 때 감소 구역: {drop_str}\n"

                # 5. [신규] 고객 동선(Journey Paths) 분석 결과 주입
                if 'journey_summary' in st.session_state:
                    js = st.session_state['journey_summary']
                    system_context += f"\n- [고객 동선 분석 - {js['date']}]\n"
                    system_context += f"  * 최다 경로: {js['top1_path']} (전체의 {js['top1_pct']:.1f}%, 총 {js['total_journeys']:,}건 중)\n"
                    if js['top_transition']:
                        system_context += f"  * 핵심 전환 구간: {js['top_transition']}\n"

                # 6. [신규] 혼잡도 히트맵(Heatmap Analysis) 스냅샷 결과 주입
                if 'heatmap_summary' in st.session_state:
                    hs = st.session_state['heatmap_summary']
                    top_str = ", ".join([f"{z}({c}건)" for z, c in hs['top_congested_zones']]) or "데이터 없음"
                    system_context += f"\n- [혼잡도 히트맵 스냅샷 - {hs['date']} {hs['time']}]\n"
                    system_context += f"  * 최다 혼잡 구역: {top_str}\n"

                # 7. [신규] 매대 배치 시뮬레이션(Layout Simulator) 결과 주입
                if 'layout_sim_summary' in st.session_state:
                    ls = st.session_state['layout_sim_summary']
                    system_context += f"\n- [매대 교체 시뮬레이션: {ls['swap_a']} ↔ {ls['swap_b']}]\n"
                    system_context += f"  * 조건: {ls['weather']}, {ls['day']}, 공휴일({ls['holiday']})\n"
                    system_context += f"  * 결과: {ls['swap_a']} {ls['diff_a']:+.1f}명, {ls['swap_b']} {ls['diff_b']:+.1f}명\n"

                system_context += "\n위의 모든 분석 결과(수요예측, 페르소나, 날씨영향, 동선, 혼잡도, 레이아웃 시뮬레이션 중 존재하는 항목)를 종합적으로 반영해서, 위 답변 스타일 규칙(표 우선, 간결하게)에 맞춰 잉여 인력 배치·재고 보충·매대 배치 조정 등을 조언해 주세요. 사용자가 아직 실행하지 않은 분석(위 목록에 없는 항목)은 추측하지 말고, 필요하면 해당 탭을 먼저 실행해 달라고 한 줄로만 안내하세요."
                
                model = genai.GenerativeModel(model_name=ai_model_name, system_instruction=system_context)
                if "chat_history" not in st.session_state: st.session_state.chat_history = []
                for msg in st.session_state.chat_history:
                    with st.chat_message(msg["role"]): st.markdown(msg["content"])
                if prompt := st.chat_input("Ask advisor..."):
                    st.session_state.chat_history.append({"role": "user", "content": prompt})
                    with st.chat_message("user"): st.markdown(prompt)
                    with st.chat_message("assistant"):
                        response = model.generate_content(prompt)
                        st.markdown(response.text)
                        st.session_state.chat_history.append({"role": "assistant", "content": response.text})
            except Exception as e: st.error(f"API 연결에 실패했습니다: {e}")

# ✨ [기능 유지] 센서 맵 (하드웨어 배치도)
elif menu == "Sensor Map":
    st.title("Hardware Deployment Map")
    try:
        sward_df = pd.read_csv('swards (1).csv')
        fig, ax = plt.subplots(figsize=(10, 7), dpi=200)
        fig.patch.set_facecolor('#0F172A'); ax.set_facecolor('#0F172A')
        if os.path.exists('map_image.jpg'): 
            ax.imshow(mpimg.imread('map_image.jpg'), extent=[0, 663, 500, 0], alpha=0.35)
        else: 
            ax.set_xlim(0, 663); ax.set_ylim(500, 0); ax.invert_yaxis()
        
        ax.scatter(sward_df['x'], sward_df['y'], color='#F43F5E', s=55, edgecolors='#F8FAFC', linewidth=1, zorder=2)
        for _, row in sward_df.iterrows(): 
            ax.annotate(str(row['description']), (row['x'], row['y']), xytext=(5, 5), textcoords='offset points', fontsize=8, color='#F8FAFC', fontweight='bold', bbox=dict(facecolor='#1E293B', alpha=0.7, edgecolor='none', boxstyle='round,pad=0.2'))
        ax.axis('off'); st.pyplot(fig)
    except: st.error("센서 설정 파일을 찾을 수 없습니다.")
