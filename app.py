from flask import Flask, render_template, request, redirect
from transformers import pipeline
import sqlite3

app = Flask(__name__)

# Load AI Sentiment Model
classifier = pipeline(
    "sentiment-analysis",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
)

# Create Database
def init_db():
    conn = sqlite3.connect("sentiment.db")
    c = conn.cursor()

    c.execute("""
        CREATE TABLE IF NOT EXISTS history(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT,
            sentiment TEXT,
            score REAL
        )
    """)

    conn.commit()
    conn.close()

init_db()


@app.route("/", methods=["GET", "POST"])
def home():

    result = None

    if request.method == "POST":

        text = request.form["text"]

        prediction = classifier(text)[0]

        sentiment = prediction["label"]
        score = round(prediction["score"] * 100, 2)

        if sentiment == "POSITIVE":
            sentiment = "😊 Positive"
        else:
            sentiment = "😡 Negative"

        conn = sqlite3.connect("sentiment.db")
        c = conn.cursor()

        c.execute(
            "INSERT INTO history(text,sentiment,score) VALUES(?,?,?)",
            (text, sentiment, score)
        )

        conn.commit()
        conn.close()

        result = {
            "text": text,
            "sentiment": sentiment,
            "score": score
        }

    conn = sqlite3.connect("sentiment.db")
    c = conn.cursor()

    c.execute("SELECT * FROM history ORDER BY id DESC")

    history = c.fetchall()

    conn.close()

    return render_template(
        "index.html",
        result=result,
        history=history
    )


@app.route("/clear-history")
def clear_history():

    conn = sqlite3.connect("sentiment.db")
    c = conn.cursor()

    c.execute("DELETE FROM history")

    conn.commit()
    conn.close()

    return redirect("/")


if __name__ == "__main__":
    app.run(debug=True)