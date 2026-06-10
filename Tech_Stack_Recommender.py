import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import ast



df = pd.read_csv("raw_skills.csv")

def get_skills(x):
    return " ".join(ast.literal_eval(x))

def get_title(url):
    part = url.split("/detail/")[1]
    words = part.split("-")[:3]
    return " ".join(words)


df["skills_clean"] = df["raw_skills"].apply(get_skills)
df["job_title"] = df["url"].apply(get_title)


# User input
skills = input("Enter 3 skills (comma separated): ").strip()


# TF-IDF + cosine similarity
corpus = df["skills_clean"].tolist() + [skills]
matrix = TfidfVectorizer().fit_transform(corpus)
df["score"] = cosine_similarity(matrix[-1], matrix[:-1]).flatten()


# Top 3 results
for i, row in df.nlargest(3, "score").iterrows():
    print(f"\n{i+1}. {row['job_title']}  (score: {row['score']:.4f})\n   {row['url']}")