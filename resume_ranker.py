import re
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def clean_text(text):

    text = str(text).lower()

    text = re.sub(
        r'[^a-zA-Z ]',
        ' ',
        text
    )

    return text


def rank_resumes(df, job_description):

    resume_column = None

    for col in df.columns:

        if "resume" in col.lower():
            resume_column = col
            break

    if resume_column is None:
        resume_column = df.columns[0]

    df["clean_resume"] = (
        df[resume_column]
        .astype(str)
        .apply(clean_text)
    )

    job_description = clean_text(
        job_description
    )

    documents = (
        df["clean_resume"].tolist()
    )

    documents.append(job_description)

    tfidf = TfidfVectorizer()

    matrix = tfidf.fit_transform(
        documents
    )

    resume_vectors = matrix[:-1]

    job_vector = matrix[-1]

    scores = cosine_similarity(
        resume_vectors,
        job_vector
    )

    df["Match Score"] = scores

    ranked_df = df.sort_values(
        by="Match Score",
        ascending=False
    )

    return ranked_df