import streamlit as st
import numpy as np
import plotly.graph_objects as go
from models.model import fetch_data, prepare_data, build_model

st.set_page_config(page_title="📈 Stock Market Predictor", layout="wide")

st.title("📈 AI Stock Market Predictor")
st.markdown("### Predict stock prices using LSTM Deep Learning")

st.sidebar.header("⚙️ Settings")
ticker = st.sidebar.text_input("Stock Ticker", value="AAPL").upper()
period = st.sidebar.selectbox("Data Period", ["6mo", "1y", "2y", "5y"], index=2)
epochs = st.sidebar.slider("Training Epochs", 5, 30, 10)

if st.sidebar.button("🚀 Train & Predict"):
    with st.spinner(f"Fetching {ticker} data..."):
        df = fetch_data(ticker, period)

    if df is None or len(df) < 61:
        st.error(f"❌ Could not fetch enough data for '{ticker}'. Please check the ticker symbol. (e.g. AAPL, TSLA, GOOG, TCS.NS)")
    else:
        st.success(f"✅ Loaded {len(df)} days of data for {ticker}")

        with st.spinner("Training LSTM model... (this takes 1-2 mins)"):
            X, y, scaler = prepare_data(df)
            split = int(len(X) * 0.8)
            model = build_model((X.shape[1], 1))
            model.fit(X[:split], y[:split], epochs=epochs, batch_size=32, verbose=0,
                      validation_data=(X[split:], y[split:]))
            st.success("✅ Model trained!")

        preds = scaler.inverse_transform(model.predict(X[split:]))
        actual = scaler.inverse_transform(y[split:].reshape(-1, 1))
        dates = df.index[60 + split:]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=dates, y=actual.flatten(), name="Actual Price", line=dict(color="cyan", width=2)))
        fig.add_trace(go.Scatter(x=dates, y=preds.flatten(), name="Predicted Price", line=dict(color="orange", width=2)))
        fig.update_layout(
            title=f"{ticker} — Actual vs Predicted Price",
            xaxis_title="Date", yaxis_title="Price (USD)",
            template="plotly_dark", height=500
        )
        st.plotly_chart(fig, use_container_width=True)

        last_60 = scaler.transform(df['Close'].values[-60:].reshape(-1, 1)).reshape(1, 60, 1)
        next_price = scaler.inverse_transform(model.predict(last_60))[0][0]
        last_close = float(np.array(df['Close'].values[-1]).flatten()[0])

        col1, col2, col3 = st.columns(3)
        col1.metric("📌 Last Close Price", f"${last_close:.2f}")
        col2.metric("🔮 Next Day Prediction", f"${next_price:.2f}")
        change = next_price - last_close
        col3.metric("📊 Expected Change", f"${change:.2f}", delta=f"{(change/last_close)*100:.2f}%")

else:
    st.info("👈 Enter a stock ticker on the left and click **Train & Predict** to start!")
    st.markdown("""
    **Try these tickers:**
    - `AAPL` — Apple
    - `TSLA` — Tesla  
    - `GOOG` — Google
    - `RELIANCE.NS` — Reliance (India)
    - `TCS.NS` — TCS (India)
    """)

st.sidebar.markdown("---")
st.sidebar.markdown("Built by **Rohith V** | [🔗 LinkedIn](https://www.linkedin.com/in/rohithv0507/)")
