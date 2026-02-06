from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# load trained model and vectorizer
model = joblib.load("model/sentiment_model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    sentiment = None
    if request.method == "POST":
        text = request.form["tweet"]
        text_vector = vectorizer.transform([text])
        sentiment = model.predict(text_vector)[0]
    return render_template("index.html", sentiment=sentiment)

if __name__ == "__main__":
    app.run(debug=True)