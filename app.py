from flask import Flask, render_template, request, jsonify
import numpy as np
import pickle
import os
import traceback

app = Flask(__name__)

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

def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, 'rb') as f:
        return pickle.load(f)


model = load_model()


def predict_price(values):
    """Predict house price from feature values (list or dict)."""
    if model is None:
        raise ValueError("Model not found. Run save_model.py to create model.pkl")

    if isinstance(values, dict):
        values = [float(values.get(feat, 0.0)) for feat in FEATURE_NAMES]

    arr = np.array(values).reshape(1, -1)
    pred = model.predict(arr)[0]
    return round(float(pred), 2)


# ===========================
# Routes
# ===========================

@app.route('/', methods=['GET'])
def index():
    return render_template(
        'index.html',
        features=FEATURE_NAMES,
        labels=FEATURE_LABELS,
        samples=SAMPLE_VALUES
    )


@app.route('/predict', methods=['POST'])
def predict_form():
    try:
        values = []
        for feat in FEATURE_NAMES:
            raw = request.form.get(feat, '').strip()
            val = float(raw) if raw else 0.0
            values.append(val)

        price = predict_price(values)
        return render_template('result.html', price=price)

    except Exception as e:
        print(traceback.format_exc())
        return render_template('error.html', message=str(e))


@app.route('/api/predict', methods=['POST'])
def predict_api():
    """JSON API for predictions"""
    try:
        data = request.get_json(force=True)
        price = predict_price(data)
        return jsonify({"predicted_price": price})
    except Exception as e:
        print(traceback.format_exc())
        return jsonify({"error": str(e)}), 400


# ===========================
# Main
# ===========================

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
