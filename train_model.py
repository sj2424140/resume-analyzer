import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# ---------------- LOAD DATASET ----------------
df = pd.read_csv("AI_Resume_Screening.csv")

# ---------------- CLEAN DATA ----------------
df = df.fillna("")

# ---------------- CREATE TEXT FEATURE ----------------
df['combined'] = (
    df['Skills'].astype(str) + " " +
    df['Education'].astype(str) + " " +
    df['Certifications'].astype(str) + " " +
    df['Job Role'].astype(str)
)

# ---------------- CREATE LABEL ----------------
def convert_label(x):
    x = str(x).lower().strip()
    if x in ['hire', 'selected', 'yes', '1']:
        return 1
    else:
        return 0

df['label'] = df['Recruiter Decision'].apply(convert_label)

# ---------------- FEATURES & TARGET ----------------
X_text = df['combined']
y = df['label']

# ---------------- TF-IDF ----------------
vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words='english'
)

X = vectorizer.fit_transform(X_text)

# ---------------- TRAIN MODEL ----------------
model = LogisticRegression(max_iter=1000)
model.fit(X, y)

# ---------------- SAVE FILES ----------------
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("✅ Model trained and saved successfully!")