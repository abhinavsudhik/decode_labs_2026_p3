# Tech Stack Recommender

A Python-based utility that recommends the most relevant job postings from Dice.com based on a user's entered technical skills. By leveraging natural language processing (NLP) and similarity matching techniques, this tool connects your skillset to real-world job roles.

---

## 🚀 How It Works (The Algorithm)

The recommendation engine works through a pipeline of text cleaning, feature extraction, and similarity matching:

### 1. Data Loading & Preprocessing
* **Dataset**: The script loads `raw_skills.csv` which contains job IDs, list of skills, and raw job URLs from Dice.
* **Text Extraction**: The `get_skills` helper extracts python-formatted lists of skills from the CSV using `ast.literal_eval` and joins them into space-separated string tokens.
* **Title Extraction**: Since titles aren't explicitly saved as a column, they are parsed directly from the Dice URLs by extracting words following `/detail/` in the URL string.
* **Text Decoding**: Raw URLs and extracted titles are percent-decoded and cleaned of HTML entities (such as `&#47;` for `/`, `&#45;` for `-`, and `&#38;` for `&`) using a custom text-decoding function (`decode_text`).

### 2. TF-IDF Vectorization
* The user's input skills are combined with the corpus of cleaned job skills.
* The combined list is passed to scikit-learn's `TfidfVectorizer`.
* This calculates the Term Frequency-Inverse Document Frequency (TF-IDF) weights for all terms in the corpus, turning text data into numerical feature vectors.

### 3. Cosine Similarity Matching
* The script calculates the cosine similarity between the user's vector (the last row in the vector matrix) and all job posting vectors.
* Cosine similarity measures the cosine of the angle between two multi-dimensional vectors, outputting a similarity score between `0.0` (no similarity) and `1.0` (perfect match).

### 4. Ranking & Presentation
* Job postings are ranked based on their similarity score in descending order.
* The top 3 matching job postings are formatted and printed to the terminal, showing the index, parsed job title, score, and decoded url.

---

## 📥 How to Run and Input

### Prerequisites
Make sure you have the required Python libraries installed:
```bash
pip install pandas scikit-learn
```

### Execution
Run the script using python:
```bash
python3 Tech_Stack_Recommender.py
```

### Input Format
When prompted, enter your skills separated by commas. While the prompt asks for 3 skills, the algorithm handles any comma-separated list of skills.

**Example input**:
```text
python , sql , machine learning
```

---

## 📤 Expected Outputs

The script outputs the top 3 most relevant jobs. The outputs are formatted as a tree-structure:

```text
[Index] — [Job Title]
   ├── Score — [Similarity Score]
   └── Link  — [Dice Job Posting URL]
```

### Real Execution Example

Here is an example run of the program:

```text
Enter 3 skills (comma separated): python , sql , machine learning

1 — Data Scientist With
   ├── Score — 1.0000
   └── Link  — https://www.dice.com/jobs/detail/Data-Scientist-With-Python-Kavi-Software-Atlanta-GA-30354/10119154/PD0003?icid=sr265-9p&q="Data+Scientist"&l=

2 — Data Scientist -
   ├── Score — 0.8112
   └── Link  — https://www.dice.com/jobs/detail/Data-Scientist---Only-locals-to-California-SRS-Consulting-Inc-San-Jose-CA-95101/10124308/650025?icid=sr323-11p&q="Data+Scientist"&l=

3 — Data scientist Vy
   ├── Score — 0.7816
   └── Link  — https://www.dice.com/jobs/detail/Data-scientist-Vy-Systems-Malvern-PA-19355/10114746/960458?icid=sr40-2p&q="Data+Scientist"&l=
```

---

## 📸 Execution Screenshot

Below is the terminal screenshot showing the recommender in action:

![Terminal Screenshot](screenshots/Screenshot%202026-06-13%20at%203.46.36%20PM.png)
