from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "news.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_DIR.mkdir(exist_ok=True)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        "Missing dataset/news.csv. Create a CSV with columns: text,label. "
        "Labels should identify articles as REAL or FAKE."
    )

df = pd.read_csv(DATA_PATH)
required = {"text", "label"}
if not required.issubset(df.columns):
    raise ValueError("CSV must contain columns named 'text' and 'label'.")

df = df[["text", "label"]].dropna()
df["text"] = df["text"].astype(str).str.strip()
df["label"] = df["label"].astype(str).str.strip().str.lower()
df = df[df["text"].str.len() >= 40]

# Normalize common dataset label conventions.
mapping = {
    "true": "REAL", "real": "REAL", "reliable": "REAL", "0": "REAL",
    "fake": "FAKE", "false": "FAKE", "unreliable": "FAKE", "1": "FAKE"
}
df["label"] = df["label"].map(mapping).fillna(df["label"].str.upper())
df = df[df["label"].isin(["REAL", "FAKE"])]

if len(df) < 20 or df["label"].nunique() < 2:
    raise ValueError("Provide at least 20 labelled examples and include both REAL and FAKE labels.")

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True, stop_words="english",
        max_features=50000, ngram_range=(1, 2),
        min_df=1, sublinear_tf=True
    )),
    ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
])

pipeline.fit(X_train, y_train)
predictions = pipeline.predict(X_test)

print(f"Test accuracy: {accuracy_score(y_test, predictions):.3f}")
print(classification_report(y_test, predictions))

bundle = {
    "pipeline": pipeline,
    "labels": ["FAKE", "REAL"]
}
joblib.dump(bundle, MODEL_DIR / "fake_news_model.pkl")
print("Saved model to model/fake_news_model.pkl")
