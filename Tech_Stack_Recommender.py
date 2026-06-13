import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import ast



df = pd.read_csv("raw_skills.csv")

def decode_text(text):
    # Decode percent encoding
    i = 0
    res = []
    while i < len(text):
        if text[i] == '%' and i + 2 < len(text):
            try:
                res.append(chr(int(text[i+1:i+3], 16)))
                i += 3
            except ValueError:
                res.append(text[i])
                i += 1
        else:
            res.append(text[i])
            i += 1
    decoded = "".join(res)
    
    # Decode HTML entities
    replacements = {
        "&#47;": "/", "&#47": "/",
        "&#45;": "-", "&#45": "-",
        "&#38;": "&", "&#38": "&",
        "&#39;": "'", "&#39": "'",
        "&#34;": '"', "&#34": '"',
        "&#37;": "%", "&#37": "%",
        "&#40;": "(", "&#40": "(",
        "&#41;": ")", "&#41": ")",
    }
    for k, v in replacements.items():
        decoded = decoded.replace(k, v)
    return decoded

def get_skills(x):
    return " ".join(ast.literal_eval(x))

def get_title(url):
    part = url.split("/detail/")[1]
    words = part.split("-")[:3]
    raw_title = " ".join(words)
    return decode_text(raw_title)


df["skills_clean"] = df["raw_skills"].apply(get_skills)
df["job_title"] = df["url"].apply(get_title)


# User input
skills = input("Enter 3 skills (comma separated): ").strip()


# TF-IDF + cosine similarity
corpus = df["skills_clean"].tolist() + [skills]
matrix = TfidfVectorizer().fit_transform(corpus)
df["score"] = cosine_similarity(matrix[-1], matrix[:-1]).flatten()


# Top 3 results
for idx, (_, row) in enumerate(df.nlargest(3, "score").iterrows(), 1):
    title = row['job_title']
    score = f"{row['score']:.4f}"
    url = decode_text(row['url'])
    print(f"\n{idx} — {title}")
    print(f"   ├── Score — {score}")
    print(f"   └── Link  — {url}")