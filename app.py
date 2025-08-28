import streamlit as st
import numpy as np
import pickle
import os

# ===========================
# Config
# ===========================

FEATURE_NAMES = [
    'CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE',
    'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT'
]

FEATURE_LABELS = {
    'CRIM': 'Tỷ lệ tội phạm theo khu vực',
    'ZN': 'Tỷ lệ diện tích đất dành cho lô lớn (>25,000 ft²)',
    'INDUS': 'Tỷ lệ diện tích thương mại không bán lẻ (%)',
    'CHAS': 'Chạy dọc sông (1 nếu có, 0 nếu không)',
    'NOX': 'Nồng độ NOx (phần mười triệu)',
    'RM': 'Số phòng ngủ trung bình trong nhà',
    'AGE': 'Tỷ lệ nhà cũ (xây trước 1940) (%)',
    'DIS': 'Khoảng cách đến 5 trung tâm việc làm',
    'RAD': 'Chỉ số tiếp cận đường vành đai',
    'TAX': 'Thuế tài sản (mỗi $10,000)',
    'PTRATIO': 'Tỷ lệ học sinh trên giáo viên',
    'B': 'Chỉ báo dân số (1000(Bk - 0.63)^2)',
    'LSTAT': 'Tỷ lệ dân thu nhập thấp (%)'
}

SAMPLE_VALUES = {
  "CRIM": 0.1,
  "ZN": 5,
  "INDUS": 8.0,
  "CHAS": 0,
  "NOX": 0.5,
  "RM": 6.0,
  "AGE": 50,
  "DIS": 4,
  "RAD": 4,
  "TAX": 300,
  "PTRATIO": 18.5,
  "B": 390,
  "LSTAT": 12
}

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model.pkl')


# ===========================
# Helper functions
# ===========================

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, 'rb') as f:
        return pickle.load(f)

model = load_model()

def predict_price(values):
    if model is None:
        raise ValueError("Model not found. Hãy train model và lưu model.pkl trước")

    if isinstance(values, dict):
        values = [float(values.get(feat, 0.0)) for feat in FEATURE_NAMES]

    arr = np.array(values).reshape(1, -1)
    pred = model.predict(arr)[0]
    return round(float(pred), 2)


# ===========================
# Streamlit App
# ===========================

st.set_page_config(page_title="Dự đoán giá nhà", layout="centered")

st.title("🏠 Dự đoán giá nhà Boston")

st.write("Nhập thông tin các đặc trưng để dự đoán:")

with st.form("prediction_form"):
    inputs = {}
    cols = st.columns(2)
    for i, feat in enumerate(FEATURE_NAMES):
        label = FEATURE_LABELS.get(feat, feat)
        default = SAMPLE_VALUES.get(feat, 0.0)
        with cols[i % 2]:
            inputs[feat] = st.number_input(label, value=float(default))

    submitted = st.form_submit_button("🔮 Dự đoán")

if submitted:
    try:
        price = predict_price(inputs)
        st.success(f"💰 Giá nhà dự đoán: **{price:,.2f}** (ngàn USD)")
    except Exception as e:
        st.error(f"Lỗi: {e}")
