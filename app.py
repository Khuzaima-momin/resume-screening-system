from flask import Flask, render_template, request
import pandas as pd

from resume_ranker import rank_resumes

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/screen", methods=["POST"])
def screen():

    job_description = request.form["job"]

    file = request.files["file"]

    df = pd.read_csv(file)

    ranked_df = rank_resumes(df, job_description)

    return ranked_df.head(10).to_html(classes="table")


if __name__ == "__main__":
    app.run(debug=True)