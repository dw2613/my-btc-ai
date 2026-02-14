import pyupbit
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from flask import Flask, jsonify
from flask_cors import CORS
import os

app = Flask(__name__)
CORS(app)  # 닷홈(외부 도메인)에서 접속할 수 있도록 허용

def get_prediction():
    ticker = "KRW-BTC"
    # 데이터 수집 (5000시간)
    df = pyupbit.get_ohlcv(ticker, interval="minute60", count=5000)
    
    # 지표 생성
    df['ret'] = df['close'].pct_change()
    diff = df['close'].diff()
    df['rsi'] = 100 - (100 / (1 + (diff.where(diff > 0, 0).rolling(14).mean() / -diff.where(diff < 0, 0).rolling(14).mean())))
    df['vola'] = df['high'] - df['low']
    df['ma20'] = df['close'].rolling(20).mean()
    df['disparity'] = (df['close'] / df['ma20']) * 100
    
    results = []
    times = [1, 2, 6, 12, 24]
    curr_price = pyupbit.get_current_price(ticker)

    for t in times:
        # 타겟 설정: t시간 후 0.2% 이상 상승 시 1, 아니면 0
        df['target'] = np.where(df['close'].shift(-t) > df['close'] * 1.002, 1, 0)
        df_clean = df.dropna()
        
        features = ['ret', 'rsi', 'vola', 'disparity']
        X = df_clean[features]
        y = df_clean['target']
        
        scaler = StandardScaler()
        X_s = scaler.fit_transform(X)
        
        # 모델 학습
        model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
        model.fit(X_s, y)
        
        # 정확도(score) 계산 추가
        accuracy = model.score(X_s, y) 
        
        results.append({
            'time': t, 
            'prob': round(float(prob)*100, 1), 
            'price': int(pred_price),
            'accuracy': round(float(accuracy)*100, 1) # 이 줄 추가!
        })

    return int(curr_price), results

        # 현재 시점 예측 확률
        curr_X = scaler.transform(X.tail(1))
        prob = model.predict_proba(curr_X)[0][1]
        
        # 가격 추정 로직
        if prob > 0.5:
            move = (df_clean[df_clean['target']==1]['close'].shift(-t) / df_clean[df_clean['target']==1]['close']).mean()
        else:
            move = (df_clean[df_clean['target']==0]['close'].shift(-t) / df_clean[df_clean['target']==0]['close']).mean()
        
        pred_price = curr_price * move
        results.append({
            'time': t, 
            'prob': round(float(prob)*100, 1), 
            'price': int(pred_price)
        })

    return int(curr_price), results

@app.route('/predict')
def predict():
    try:
        curr_price, forecasts = get_prediction()
        return jsonify({
            'status': 'success',
            'curr_price': curr_price,
            'forecasts': forecasts
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

if __name__ == '__main__':
    # Render는 환경변수 PORT를 사용하므로 아래와 같이 설정하는 것이 정석입니다.
    port = int(os.environ.get("PORT", 10000))
    app.run(host='0.0.0.0', port=port)
