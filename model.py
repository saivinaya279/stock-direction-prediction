import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

def train_model_and_plot():
    df = pd.read_csv("data/RELIANCE.csv")

    # Feature Engineering
    df['Open_Close'] = df['Open'] - df['Close']
    df['High_Low'] = df['High'] - df['Low']

    X = df[['Open_Close', 'High_Low']]
    y = np.where(df['Close'].shift(-1) > df['Close'], 1, 0)

    split = int(0.8 * len(df))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = SVC(kernel='rbf')
    model.fit(X_train, y_train)

    accuracy = accuracy_score(y_test, model.predict(X_test))

    # 🔹 Strategy Implementation
    df['Predicted_Signal'] = model.predict(X)

    # Daily stock returns
    df['Return'] = df['Close'].pct_change()

    # Strategy returns (shift avoids future leakage)
    df['Strategy_Return'] = df['Return'] * df['Predicted_Signal'].shift(1)

    # Cumulative returns
    df['Cum_Return'] = df['Return'].cumsum()
    df['Cum_Strategy'] = df['Strategy_Return'].cumsum()

    # 🔹 Plot
    plt.figure(figsize=(10,5))
    plt.plot(df['Cum_Return'], label='Stock Performance', color='red')
    plt.plot(df['Cum_Strategy'], label='Strategy Performance', color='blue')
    plt.legend()
    plt.title("Strategy vs Stock Performance")
    plt.xlabel("Time")
    plt.ylabel("Cumulative Returns")
    plt.grid(True)

    # Save graph
    plt.savefig("static/strategy_vs_stock.png")
    plt.close()

    return model, accuracy
