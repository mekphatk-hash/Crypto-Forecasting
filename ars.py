import streamlit as st
import pandas as pd
import numpy as np
import ccxt
import plotly.graph_objects as go
from datetime import datetime
import feedparser  # ⭐️ NEW: สำหรับดึงข่าว RSS
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer # ⭐️ NEW: สำหรับวิเคราะห์ Sentiment
import re

# --- Model Imports ---
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from statsmodels.tsa.arima.model import ARIMA
from pmdarima import auto_arima

# --- Metrics & Scaling ---
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import RobustScaler
from streamlit_autorefresh import st_autorefresh

# -------------------------------------------------
# 1. UI Settings & NLTK Setup
# -------------------------------------------------
st.set_page_config(page_title="Crypto Forecasting", layout="wide", initial_sidebar_state="expanded")

@st.cache_resource
def setup_nltk():
    """ดาวน์โหลด NLTK VADER lexicon ครั้งเดียว"""
    nltk.download('vader_lexicon')
    sid = SentimentIntensityAnalyzer()
    return sid

# โหลด NLTK Sentiment Analyzer
sid = setup_nltk()


# -------------------------------------------------
# 2. Data & News Fetching Functions
# -------------------------------------------------
@st.cache_data(ttl=300)
def get_live_crypto_data(exchange_name, ticker, timeframe='4h', limit=1000):
    """ดึงข้อมูล OHLCV จาก CCXT"""
    try:
        exchange = getattr(ccxt, exchange_name)()
        if exchange.has.get('fetchOHLCV', False):
            ohlcv = exchange.fetch_ohlcv(ticker, timeframe=timeframe, limit=limit)
            if not isinstance(ohlcv, list) or len(ohlcv) == 0:
                st.error(f"Invalid data from {exchange_name}.")
                return pd.DataFrame()

            df = pd.DataFrame(ohlcv, columns=['timestamp', 'Open', 'High', 'Low', 'Close', 'Volume'])
            df['Date'] = pd.to_datetime(df['timestamp'], unit='ms').dt.tz_localize('UTC').dt.tz_convert("Asia/Bangkok")
            df.set_index('Date', inplace=True)
            df = df.sort_index()
            return df
        else:
            st.error(f"Exchange {exchange_name} does not support fetchOHLCV.")
            return pd.DataFrame()
    except Exception as e:
        st.error(f"Error fetching data: {e}")
        return pd.DataFrame()

@st.cache_data(ttl=1800) # Cache ข่าว 30 นาที
def get_crypto_news(crypto_name, limit=10):
    """⭐️ NEW: ดึงข่าวจาก Google News RSS"""
    query = crypto_name.split('/')[0] # เช่น 'BTC'
    url = f"https://news.google.com/rss/search?q={query}%20crypto&hl=en-US&gl=US&ceid=US:en"
    feed = feedparser.parse(url)
    
    articles = []
    for entry in feed.entries[:limit]:
        articles.append({
            'title': entry.title,
            'link': entry.link,
            'published': entry.published
        })
    return articles

def analyze_sentiment(text, sid):
    """⭐️ NEW: วิเคราะห์ Sentiment ด้วย VADER"""
    return sid.polarity_scores(text)['compound']

def calculate_current_rsi(data: pd.Series, window=14):
    """⭐️ NEW: คำนวณ RSI ปัจจุบัน (จาก logic เดิม)"""
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / (loss + 1e-10)
    rsi = 100 - (100 / (1 + rs))
    return rsi.iloc[-1] # เอาค่าล่าสุด


# -------------------------------------------------
# 3. Feature Engineering (For ML Models)
# -------------------------------------------------
# (ใช้ฟังก์ชันเดียวสำหรับ RF และ SVR เพราะเหมือนกัน)
def create_ml_features(df: pd.DataFrame, lags: int = 10):
    df_features = df[['Close']].copy()
    
    for i in range(1, lags + 1):
        df_features[f'lag_{i}'] = df_features['Close'].shift(i)
    
    for window in [5, 10, 20]:
        df_features[f'ma_{window}'] = df_features['Close'].rolling(window=window).mean()
        df_features[f'ma_ratio_{window}'] = df_features['Close'] / df_features[f'ma_{window}']
    
    df_features['price_change'] = df_features['Close'].pct_change()
    df_features['price_change_2'] = df_features['Close'].pct_change(2)
    df_features['price_change_5'] = df_features['Close'].pct_change(5)
    
    for window in [5, 10, 20]:
        df_features[f'volatility_{window}'] = df_features['Close'].rolling(window=window).std()
    
    delta = df_features['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    df_features['rsi'] = 100 - (100 / (1 + gain / (loss + 1e-10)))
    
    df_features['momentum'] = df_features['Close'] - df_features['Close'].shift(10)
    
    y = df_features['Close'].shift(-1)
    
    df_features = df_features.drop(['Close'], axis=1)
    valid_idx = df_features.notna().all(axis=1) & y.notna()
    
    X = df_features[valid_idx]
    y = y[valid_idx]
    
    return X, y

def create_ml_features_for_forecast(latest_close, lags):
    features = []
    
    for i in range(1, lags + 1):
        features.append(latest_close[-i] if i <= len(latest_close) else latest_close[0])
    
    for window in [5, 10, 20]:
        ma = np.mean(latest_close[-window:]) if len(latest_close) >= window else np.mean(latest_close)
        features.append(ma)
        features.append(latest_close[-1] / ma if ma > 0 else 1.0)
    
    for lag in [1, 2, 5]:
        if len(latest_close) > lag:
            pct_change = (latest_close[-1] - latest_close[-lag-1]) / latest_close[-lag-1]
        else:
            pct_change = 0
        features.append(pct_change)
    
    for window in [5, 10, 20]:
        vol = np.std(latest_close[-window:]) if len(latest_close) >= window else 0
        features.append(vol)
    
    if len(latest_close) >= 14:
        changes = np.diff(latest_close[-15:])
        gains = np.mean(changes[changes > 0]) if len(changes[changes > 0]) > 0 else 0
        losses = abs(np.mean(changes[changes < 0])) if len(changes[changes < 0]) > 0 else 1e-10
        rsi = 100 - (100 / (1 + gains / losses))
    else:
        rsi = 50
    features.append(rsi)
    
    mom = latest_close[-1] - (latest_close[-10] if len(latest_close) >= 10 else latest_close[0])
    features.append(mom)
    
    return features


# -------------------------------------------------
# 4. Model Functions (RF, SVR, ARIMA)
# -------------------------------------------------

# ========== 🌲 MODEL 1: RandomForest ==========
def model_walk_forward_forecast(
    close_series: pd.Series, test_size: int, future_steps: int, lags: int,
    n_estimators: int, max_depth: int, min_samples_leaf: int
):
    series = close_series.dropna().astype(float)
    if len(series) < 100: return None

    X, y = create_ml_features(pd.DataFrame(series), lags=lags)
    
    # ⭐️ [แก้ไข] ปรับการคำนวณ test_size ให้แม่นยำขึ้นสำหรับ ML
    if TEST_PERCENT is not None:
        actual_test_size = int(len(X) * TEST_PERCENT / 100)
    else:
        actual_test_size = test_size # ใช้ค่าคงที่
        
    train_size = len(X) - actual_test_size
    if train_size < 50: return None
    
    model = RandomForestRegressor(
        n_estimators=n_estimators, max_depth=max_depth,
        min_samples_leaf=min_samples_leaf, random_state=42, n_jobs=-1
    )
    
    test_predictions, test_actuals = [], []
    progress_bar = st.progress(0, text="Running RandomForest Walk-Forward...")
    
    for idx, i in enumerate(range(train_size, len(X))):
        progress_bar.progress((idx + 1) / actual_test_size, text=f"RandomForest Step {idx+1}/{actual_test_size}")
        X_train, y_train = X.iloc[:i], y.iloc[:i]
        X_test, y_test = X.iloc[i:i+1], y.iloc[i]
        
        scaler_X, scaler_y = RobustScaler(), RobustScaler()
        X_train_scaled = scaler_X.fit_transform(X_train)
        y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).flatten()
        
        model.fit(X_train_scaled, y_train_scaled)
        
        X_test_scaled = scaler_X.transform(X_test)
        pred_scaled = model.predict(X_test_scaled)[0]
        pred = scaler_y.inverse_transform([[pred_scaled]])[0][0]
        
        test_predictions.append(pred)
        test_actuals.append(y_test)
    
    progress_bar.empty()
    
    scaler_X_full, scaler_y_full = RobustScaler(), RobustScaler()
    X_scaled = scaler_X_full.fit_transform(X)
    y_scaled = scaler_y_full.fit_transform(y.values.reshape(-1, 1)).flatten()
    
    model_full = RandomForestRegressor(
        n_estimators=n_estimators, max_depth=max_depth,
        min_samples_leaf=min_samples_leaf, random_state=42, n_jobs=-1
    )
    model_full.fit(X_scaled, y_scaled)
    
    future_preds = []
    latest_close = list(series.iloc[-lags-20:].values) # ข้อมูลเผื่อสำหรับ features
    
    for _ in range(future_steps):
        features = create_ml_features_for_forecast(latest_close, lags)
        features_array = np.array(features).reshape(1, -1)
        features_scaled = scaler_X_full.transform(features_array)
        
        pred_scaled = model_full.predict(features_scaled)[0]
        pred = scaler_y_full.inverse_transform([[pred_scaled]])[0][0]
        
        future_preds.append(pred)
        latest_close.append(pred)
    
    return _calculate_metrics(test_actuals, test_predictions, y.index[train_size:]), future_preds

# ========== 🤖 MODEL 2: SVR ==========
def svr_walk_forward_forecast(
    close_series: pd.Series, test_size: int, future_steps: int, lags: int,
    C: float, epsilon: float, gamma: str, kernel: str
):
    series = close_series.dropna().astype(float)
    if len(series) < 100: return None
    
    X, y = create_ml_features(pd.DataFrame(series), lags=lags)
    
    # ⭐️ [แก้ไข] ปรับการคำนวณ test_size ให้แม่นยำขึ้นสำหรับ ML
    if TEST_PERCENT is not None:
        actual_test_size = int(len(X) * TEST_PERCENT / 100)
    else:
        actual_test_size = test_size # ใช้ค่าคงที่
        
    train_size = len(X) - actual_test_size
    if train_size < 50: return None
    
    model = SVR(kernel=kernel, C=C, epsilon=epsilon, gamma=gamma, cache_size=500)
    
    test_predictions, test_actuals = [], []
    progress_bar = st.progress(0, text="Running SVR Walk-Forward...")
    
    for idx, i in enumerate(range(train_size, len(X))):
        progress_bar.progress((idx + 1) / actual_test_size, text=f"SVR Step {idx+1}/{actual_test_size}")
        X_train, y_train = X.iloc[:i], y.iloc[:i]
        X_test, y_test = X.iloc[i:i+1], y.iloc[i]
        
        scaler_X, scaler_y = RobustScaler(), RobustScaler()
        X_train_scaled = scaler_X.fit_transform(X_train)
        y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).flatten()
        
        model.fit(X_train_scaled, y_train_scaled)
        
        X_test_scaled = scaler_X.transform(X_test)
        pred_scaled = model.predict(X_test_scaled)[0]
        pred = scaler_y.inverse_transform([[pred_scaled]])[0][0]
        
        test_predictions.append(pred)
        test_actuals.append(y_test)
    
    progress_bar.empty()
    
    scaler_X_full, scaler_y_full = RobustScaler(), RobustScaler()
    X_scaled = scaler_X_full.fit_transform(X)
    y_scaled = scaler_y_full.fit_transform(y.values.reshape(-1, 1)).flatten()
    
    model_full = SVR(kernel=kernel, C=C, epsilon=epsilon, gamma=gamma, cache_size=500)
    model_full.fit(X_scaled, y_scaled)
    
    future_preds = []
    latest_close = list(series.iloc[-lags-20:].values) # ข้อมูลเผื่อสำหรับ features
    
    for _ in range(future_steps):
        features = create_ml_features_for_forecast(latest_close, lags)
        features_array = np.array(features).reshape(1, -1)
        features_scaled = scaler_X_full.transform(features_array)
        
        pred_scaled = model_full.predict(features_scaled)[0]
        pred = scaler_y_full.inverse_transform([[pred_scaled]])[0][0]
        
        future_preds.append(pred)
        latest_close.append(pred)
    
    return _calculate_metrics(test_actuals, test_predictions, y.index[train_size:]), future_preds

# ========== 📈 MODEL 3: ARIMA ==========
def arima_walk_forward_forecast(
    close_series: pd.Series, test_size: int, future_steps: int,
    p: int, d: int, q: int, seasonal: bool, m: int, timeframe: str
):
    series = close_series.dropna().astype(float)
    if len(series) < 100: 
        st.warning("ARIMA Error: ข้อมูลดิบมีน้อยกว่า 100 จุด")
        return None, None
    
    # ⭐️ [แก้ไข] ปรับการคำนวณ test_size ให้แม่นยำขึ้นสำหรับ ARIMA
    if TEST_PERCENT is not None:
        actual_test_size = int(len(series) * TEST_PERCENT / 100)
    else:
        actual_test_size = test_size # ใช้ค่าคงที่

    train_size = len(series) - actual_test_size
    if train_size < 50: 
        st.warning("ARIMA Error: ข้อมูล Train มีน้อยกว่า 50 จุด (กรุณาลด Test Set)")
        return None, None
    
    order = (p, d, q) if p is not None and d is not None and q is not None else None
    seasonal_order = (0, 0, 0, 0)
    
    if order is None:
        st.info("🔍 กำลังหา ARIMA parameters (Auto ARIMA)...")
        with st.spinner("Auto ARIMA กำลังทำงาน..."):
            train_data = series[:train_size]
            try:
                auto_model = auto_arima(
                    train_data, seasonal=seasonal, m=m, stepwise=True,
                    suppress_warnings=True, trace=False, error_action='ignore',
                    max_p=5, max_q=5, max_d=2, start_p=1, start_q=1
                )
                order = auto_model.order
                if seasonal: seasonal_order = auto_model.seasonal_order
                st.success(f"✅ Auto Order: {order}, Seasonal: {seasonal_order}")
            except Exception as e:
                st.warning(f"Auto ARIMA failed: {e}. Using (1,1,1)")
                order = (1, 1, 1)
    else:
        st.info(f"ℹ️ Using ARIMA({p},{d},{q})")
        if seasonal: seasonal_order = (1, 0, 1, m)
    
    test_predictions, test_actuals = [], []
    progress_bar = st.progress(0, text="Running ARIMA Walk-Forward (Recursive)...")
    
    for idx, i in enumerate(range(train_size, len(series))):
        progress_bar.progress((idx + 1) / actual_test_size, text=f"ARIMA Step {idx+1}/{actual_test_size}")
        
        if idx == 0:
            train_data = series[:i]
        else:
            train_data = pd.concat([
                series[:train_size],
                pd.Series(test_predictions, index=series.index[train_size:i])
            ])
        
        test_actual = series.iloc[i]
        
        try:
            model = ARIMA(train_data, order=order, seasonal_order=seasonal_order)
            fitted = model.fit()
            pred = fitted.forecast(steps=1)[0]
        except Exception:
            pred = test_predictions[-1] if len(test_predictions) > 0 else train_data.iloc[-1]
        
        test_predictions.append(pred)
        test_actuals.append(test_actual)
    
    progress_bar.empty()
    
    st.info("🔮 กำลังทำนายอนาคตแบบ Recursive...")
    with st.spinner("Creating future forecast..."):
        try:
            full_model = ARIMA(series, order=order, seasonal_order=seasonal_order)
            fitted_full = full_model.fit()
            
            future_preds = []
            forecast_series = series.copy()
            
            # ⭐️⭐️⭐️ เพิ่ม Timeframe ที่รองรับ ⭐️⭐️⭐️
            timedelta_map = {
                '1m': pd.Timedelta(minutes=1), 
                '5m': pd.Timedelta(minutes=5), 
                '15m': pd.Timedelta(minutes=15), 
                '1h': pd.Timedelta(hours=1), 
                '4h': pd.Timedelta(hours=4), 
                '1d': pd.Timedelta(days=1)
            }
            time_delta = timedelta_map.get(timeframe, pd.Timedelta(hours=1)) # Default 1h
            
            for step in range(future_steps):
                if step > 0:
                    new_index = forecast_series.index[-1] + time_delta
                    forecast_series = pd.concat([forecast_series, pd.Series([future_preds[-1]], index=[new_index])])
                    temp_model = ARIMA(forecast_series, order=order, seasonal_order=seasonal_order)
                    fitted_temp = temp_model.fit()
                    pred = fitted_temp.forecast(steps=1)[0]
                else:
                    pred = fitted_full.forecast(steps=1)[0]
                future_preds.append(pred)
        except Exception as e:
            st.warning(f"⚠️ Recursive forecast error: {e}. Using simple forecast.")
            future_preds = fitted_full.forecast(steps=future_steps)
            
    return _calculate_metrics(test_actuals, test_predictions, series.index[train_size:]), np.array(future_preds)

# ========== Metrics Helper ==========
def _calculate_metrics(test_actuals, test_predictions, index):
    """Helper สำหรับคำนวณ Metrics (ใช้ร่วมกัน)"""
    test_actuals = np.array(test_actuals)
    test_predictions = np.array(test_predictions)
    
    rmse = float(np.sqrt(mean_squared_error(test_actuals, test_predictions)))
    mae = float(mean_absolute_error(test_actuals, test_predictions))
    mse = float(mean_squared_error(test_actuals, test_predictions))
    mape = float(np.mean(np.abs((test_actuals - test_predictions) / (test_actuals + 1e-10))) * 100)
    try:
        r2 = float(r2_score(test_actuals, test_predictions))
    except Exception:
        r2 = float('nan')
    
    test_df = pd.DataFrame({"Actual": test_actuals, "Predicted": test_predictions}, index=index)
    return {
        "rmse": rmse, "mae": mae, "mse": mse, "r2": r2, "mape": mape, "test_df": test_df
    }


# -------------------------------------------------
# 5. Streamlit UI
# -------------------------------------------------

st.title("🎯 Crypto Forecasting")
st.info("รวมโมเดลพยากรณ์ (RandomForest, SVR, ARIMA) พร้อมระบบวิเคราะห์ข่าว (NLTK) และ RSI")

# ========== Sidebar (ตัวเลือก) ==========
st.sidebar.header("⚙️ Master Settings")

MODEL_TYPE = st.sidebar.selectbox(
    "1. Select Model:",
    ['🌲 RandomForest', '🤖 SVR (Support Vector)', '📈 ARIMA'],
    key='model_type'
)
st.sidebar.info(f"📡 Data Source: **BINANCE API**")

CRYPTO = st.sidebar.selectbox("2. Select Cryptocurrency:", ['BTC/USDT', 'ETH/USDT', 'XRP/USDT', 'SOL/USDT', 'BNB/USDT'])

# ⭐️⭐️⭐️ [แก้ไขจุดที่ 1] ⭐️⭐️⭐️
# ใส่ตัวเลือกตามที่คุณต้องการ
TIME_OPTIONS = ['1m', '5m', '15m', '1h']
TIMEFRAME = st.sidebar.selectbox("3. Timeframe:", TIME_OPTIONS, index=3, # เริ่มที่ 1h
                                 help="เลือก Timeframe สำหรับการวิเคราะห์และการพยากรณ์")

st.sidebar.markdown("---")

# ========== Sidebar (ตัวเลือกทั่วไป) ==========
st.sidebar.subheader("🛠️ Common Parameters")
USE_PERCENT = st.sidebar.checkbox("📊 ใช้สัดส่วน % (แนะนำ)", value=True)

if USE_PERCENT:
    TEST_PERCENT = st.sidebar.slider("Test Set (%)", 10, 40, 20, 5)
    TEST_SIZE = None
else:
    TEST_SIZE = st.sidebar.slider("Test Size (periods):", 10, 100, 30)
    TEST_PERCENT = None

FORECAST_STEPS = st.sidebar.slider("Future Forecast Steps:", 1, 60, 30)

st.sidebar.markdown("---")

# ========== Sidebar (ตัวเลือกตามโมเดล) ==========
if MODEL_TYPE == '🌲 RandomForest':
    st.sidebar.subheader("🎯 RandomForest Parameters")
    LAG_COUNT = st.sidebar.slider("Lag Features", 5, 30, 10)
    N_ESTIMATORS = st.sidebar.slider("Number of Trees (n_estimators)", 50, 500, 100, 10)
    MAX_DEPTH = st.sidebar.slider("Max Depth of Trees", 5, 50, 10, 1)
    MIN_SAMPLES_LEAF = st.sidebar.slider("Min Samples per Leaf", 1, 20, 5, 1)

elif MODEL_TYPE == '🤖 SVR (Support Vector)':
    st.sidebar.subheader("🎯 SVR Parameters")
    LAG_COUNT = st.sidebar.slider("Lag Features", 5, 30, 10)
    SVR_KERNEL = st.sidebar.selectbox("Kernel Type:", ['rbf', 'linear', 'poly'], index=0)
    C_PARAM = st.sidebar.number_input("C (Regularization)", 0.1, 100.0, 1.0, 0.5)
    EPSILON = st.sidebar.number_input("Epsilon (Tube)", 0.01, 5.0, 0.1, 0.05)
    if SVR_KERNEL == 'rbf':
        GAMMA = st.sidebar.selectbox("Gamma", ['scale', 'auto', 0.01, 0.1], index=0)
    else:
        GAMMA = 'scale'

elif MODEL_TYPE == '📈 ARIMA':
    st.sidebar.subheader("📈 ARIMA Order (p, d, q)")
    st.sidebar.info("ใส่ 0 ทั้งหมดเพื่อใช้ auto_arima")
    p_param = st.sidebar.number_input("p (AR order)", min_value=0, max_value=10, value=0, step=1)
    d_param = st.sidebar.number_input("d (differencing)", min_value=0, max_value=5, value=0, step=1)
    q_param = st.sidebar.number_input("q (MA order)", min_value=0, max_value=10, value=0, step=1)
    
    st.sidebar.subheader("SARIMA (Seasonal)")
    seasonal_param = st.sidebar.checkbox("Enable Seasonal (SARIMA)", value=False)
    m_param = st.sidebar.number_input(
        "m (Seasonal Period)", min_value=1, max_value=100,
        value=24 if TIMEFRAME == '1h' else 60 if TIMEFRAME == '1m' else 12 if TIMEFRAME == '5m' else 4,
        step=1
    )
    p_to_pass = p_param if p_param > 0 or d_param > 0 or q_param > 0 else None
    d_to_pass = d_param if p_param > 0 or d_param > 0 or q_param > 0 else None
    q_to_pass = q_param if p_param > 0 or d_param > 0 or q_param > 0 else None

if st.sidebar.button("🔄 Refresh Data & Run"):
    st.cache_data.clear()
    st.rerun()

# -------------------------------------------------
# 6. Main App Body
# -------------------------------------------------

# ⭐️⭐️⭐️ [แก้ไขจุดที่ 2] ⭐️⭐️⭐️
# ตรรกะ "เกราะป้องกัน" (Safety Net)
fetch_timeframe = TIMEFRAME
forecast_interval = TIMEFRAME

if MODEL_TYPE == '📈 ARIMA':
    if TIMEFRAME in ['1m', '5m', '15m']:
        # ถ้าผู้ใช้เลือก 1m, 5m, 15m (ซึ่ง ARIMA ไม่เสถียร)
        # ให้บังคับเปลี่ยนไปใช้ 1h (ซึ่งเป็นตัวเลือกที่ปลอดภัยที่สุดในลิสต์)
        st.sidebar.warning(f"ARIMA ไม่เสถียรสำหรับ {TIMEFRAME} ขอบังคับใช้ '1h' แทน")
        fetch_timeframe = '1h'
        forecast_interval = '1h'
    # ถ้าผู้ใช้เลือก '1h' อยู่แล้ว, fetch_timeframe ก็จะเป็น '1h' (ถูกต้อง)

# ดึงข้อมูล (ใช้ fetch_timeframe ที่ผ่านการตรวจสอบแล้ว)
data = get_live_crypto_data('binance', CRYPTO, timeframe=fetch_timeframe, limit=1000)

if not data.empty:
    
    # ========== ⭐️ NEW: Quick Analysis (RSI & News) ==========
    st.subheader(f"💡 Quick Analysis ({CRYPTO} @ {fetch_timeframe})")
    
    col_rsi, col_news = st.columns([1, 2])
    
    with col_rsi:
        st.markdown("##### 🌡️ RSI Indicator")
        current_rsi = calculate_current_rsi(data['Close'])
        
        rsi_color = "normal"
        rsi_help = "Neutral (30-70)"
        if current_rsi > 70:
            rsi_color = "inverse" # แดง
            rsi_help = "Overbought (>70) - อาจมีการกลับตัวลง"
        elif current_rsi < 30:
            rsi_color = "normal" # เขียว
            rsi_help = "Oversold (<30) - อาจมีการกลับตัวขึ้น"
        
        st.metric(
            label=f"Current RSI (14-period)",
            value=f"{current_rsi:.2f}",
            delta="Overbought" if current_rsi > 70 else "Oversold" if current_rsi < 30 else "Neutral",
            delta_color=rsi_color,
            help=rsi_help
        )
        
        st.markdown("---")
        st.markdown("##### 🧠 News Sentiment")
        news_articles = get_crypto_news(CRYPTO, limit=10)
        
        if news_articles:
            scores = [analyze_sentiment(item['title'], sid) for item in news_articles]
            avg_score = np.mean(scores)
            
            sentiment_text = "Neutral 😐"
            if avg_score > 0.1:
                sentiment_text = "Positive 😃"
            elif avg_score < -0.1:
                sentiment_text = "Negative 😠"

            st.metric(
                label="Avg. News Sentiment (10 articles)",
                value=f"{avg_score:.3f}",
                delta=sentiment_text
            )
        else:
            st.info("No news found for sentiment analysis.")

    with col_news:
        st.markdown("##### 📰 Latest News (from Google)")
        if news_articles:
            with st.container(height=300): # Scrollable container
                for i, item in enumerate(news_articles):
                    st.markdown(f"**{i+1}.** [{item['title']}]({item['link']})")
        else:
            st.warning("No news articles found.")

    st.markdown("---")

    # ========== Live Market Data (เหมือนเดิม) ==========
    st.subheader(f"📊 Live Market Data ({CRYPTO} @ {fetch_timeframe})")
    col1, col2 = st.columns([2, 1])
    with col1:
        fig = go.Figure(data=[go.Candlestick(
            x=data.index, open=data['Open'], high=data['High'],
            low=data['Low'], close=data['Close']
        )])
        fig.update_layout(title=f"{CRYPTO} Price Chart", xaxis_title="Time", yaxis_title="Price", xaxis_rangeslider_visible=False)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.dataframe(data[['Open', 'Close', 'High', 'Low', 'Volume']].tail(10))

    st.markdown("---")
    
    # ========== Model Execution ==========
    model_name = MODEL_TYPE.split(' ')[1] # RandomForest, SVR, ARIMA
    st.subheader(f"🔧 {MODEL_TYPE} - Walk-Forward Validation + Forecast")
    
    # ⭐️ [แก้ไข] ย้ายการคำนวณ actual_test_size ไปไว้ในฟังก์ชันของโมเดล
    # เพราะ ML (ที่ใช้ X) กับ ARIMA (ที่ใช้ series) มีความยาวไม่เท่ากัน
    st.info(f"📊 Data Split: Train={100-TEST_PERCENT}% / Test={TEST_PERCENT}% (คำนวณจากข้อมูลที่ใช้ได้จริง)")
    
    res_metrics = None
    future_vals = None
    
    try:
        if MODEL_TYPE == '🌲 RandomForest':
            res_metrics, future_vals = model_walk_forward_forecast(
                close_series=data['Close'], 
                test_size=TEST_SIZE, # ส่งค่าดิบไป
                future_steps=FORECAST_STEPS, lags=LAG_COUNT,
                n_estimators=N_ESTIMATORS, max_depth=MAX_DEPTH, min_samples_leaf=MIN_SAMPLES_LEAF
            )
        
        elif MODEL_TYPE == '🤖 SVR (Support Vector)':
            gamma_val = GAMMA if isinstance(GAMMA, str) else float(GAMMA)
            res_metrics, future_vals = svr_walk_forward_forecast(
                close_series=data['Close'], 
                test_size=TEST_SIZE, # ส่งค่าดิบไป
                future_steps=FORECAST_STEPS, lags=LAG_COUNT,
                C=C_PARAM, epsilon=EPSILON, gamma=gamma_val, kernel=SVR_KERNEL
            )
            
        elif MODEL_TYPE == '📈 ARIMA':
            # ⭐️⭐️⭐️ [แก้ไขจุดที่ 3.1] ⭐️⭐️⭐️
            # ส่ง forecast_interval (ที่ผ่าน Safety Net แล้ว) เข้าไป
            res_metrics, future_vals = arima_walk_forward_forecast(
                close_series=data['Close'], 
                test_size=TEST_SIZE, # ส่งค่าดิบไป
                future_steps=FORECAST_STEPS,
                p=p_to_pass, d=d_to_pass, q=q_to_pass,
                seasonal=seasonal_param, m=m_param, 
                timeframe=forecast_interval 
            )
            
    except Exception as e:
        st.error(f"❌ An error occurred during model execution: {e}")
        st.exception(e)

    # ========== Model Results (แสดงผล) ==========
    if res_metrics is None or future_vals is None:
        st.warning("ข้อมูลไม่เพียงพอ หรือเกิดข้อผิดพลาดในการรันโมเดล (โปรดตรวจสอบ Console)")
    else:
        rmse, mae, mse, r2 = res_metrics["rmse"], res_metrics["mae"], res_metrics["mse"], res_metrics["r2"]
        test_df = res_metrics["test_df"]
        
        st.markdown("### 📊 Performance Metrics (Test Set)")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("📉 RMSE", f"{rmse:.2f}")
        col2.metric("📏 MAE", f"{mae:.2f}")
        col3.metric("📊 MSE", f"{mse:.2f}")
        col4.metric("🎯 R²", f"{r2:.4f}")
        
        with st.expander("📉 Walk-Forward Validation Results", expanded=True):
            fig_test = go.Figure()
            
            split_time = test_df.index.min()
            train_mask = data.index < split_time
            
            fig_test.add_trace(go.Scatter(
                x=data.index[train_mask], y=data['Close'][train_mask],
                mode='lines', name='Train', line=dict(width=1, color='gray')
            ))
            fig_test.add_trace(go.Scatter(
                x=test_df.index, y=test_df['Actual'],
                mode='lines', name='Actual (Test)', line=dict(width=2, color='blue')
            ))
            fig_test.add_trace(go.Scatter(
                x=test_df.index, y=test_df['Predicted'],
                mode='lines', name='Predicted (Test)', line=dict(width=2, dash='dash', color='red')
            ))
            fig_test.update_layout(
                title=f"{model_name} - Actual vs Predicted (Test Set)",
                xaxis_title="Time", yaxis_title="Price", hovermode='x unified'
            )
            st.plotly_chart(fig_test, use_container_width=True)
            st.dataframe(test_df.tail(50))

        # ⭐️⭐️⭐️ [แก้ไขจุดที่ 3.2] ⭐️⭐️⭐️
        freq_map = {'1m': 'T', '5m': '5T', '15m': '15T', '1h': 'H', '4h': '4H', '1d': 'D'}
        freq = freq_map.get(forecast_interval, 'H') # ใช้ forecast_interval
        
        future_index = pd.date_range(start=data.index[-1], periods=FORECAST_STEPS + 1, freq=freq)[1:]
        forecast_df = pd.DataFrame({f"{model_name} Forecast": future_vals}, index=future_index)

        st.subheader("🔮 Future Forecast")
        fig_future = go.Figure()
        fig_future.add_trace(go.Scatter(
            x=data.index[-200:], y=data['Close'][-200:],
            mode='lines', name='Historical', line=dict(color='#2E86C1', width=2)
        ))
        fig_future.add_trace(go.Scatter(
            x=forecast_df.index, y=forecast_df.iloc[:, 0],
            mode='lines+markers', name='Forecast',
            line=dict(color='#E74C3C', width=3, dash='dash'),
            marker=dict(size=6)
        ))
        fig_future.update_layout(
            title=f"{CRYPTO} - Future Price Forecast ({model_name})",
            xaxis_title="Time", yaxis_title="Price (USD)", hovermode='x unified',
            height=500, template="plotly_white"
        )
        st.plotly_chart(fig_future, use_container_width=True)

        st.subheader("📋 Forecast Data")
        st.dataframe(forecast_df)

        csv = forecast_df.to_csv().encode('utf-8')
        st.download_button(
            "📅 Download Forecast CSV",
            data=csv,
            file_name=f'{CRYPTO.replace("/", "_").lower()}_{model_name.lower()}_forecast.csv',
            mime='text/csv'
        )
else:
    st.error("❌ ไม่สามารถดึงข้อมูลได้ กรุณาตรวจสอบ Exchange, เหรียญ, หรือ Timeframe")

st.sidebar.markdown(f"\n---\n💡 **Model Active:** {MODEL_TYPE}")