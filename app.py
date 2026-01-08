from flask import Flask, render_template, request
from model import train_model_and_plot

app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def home():
    result = None

    model, accuracy = train_model_and_plot()

    if request.method == 'POST':
        open_price = float(request.form['open'])
        high_price = float(request.form['high'])
        low_price = float(request.form['low'])
        close_price = float(request.form['close'])

        open_close = open_price - close_price
        high_low = high_price - low_price

        prediction = model.predict([[open_close, high_low]])
        result = "📈 BUY" if prediction[0] == 1 else "⛔ NO POSITION"

    return render_template(
        'index.html',
        result=result,
        accuracy=round(accuracy * 100, 2)
    )

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000)

