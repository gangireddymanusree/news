# VerityAI — AI Fake News Verification Website

A multi-page Flask website with an HTML/CSS/JavaScript frontend and a TF-IDF + Logistic Regression text-classification backend.

## Pages
- `/` — Home
- `/verify` — Submit news text for model screening
- `/how-it-works` — Explain the ML workflow
- `/about` — Project purpose and principles
- `/resources` — News-literacy checklist and external resources

## 1. Requirements
Install Python 3.10 or newer. Open a terminal in this project folder.

## 2. Create and activate a virtual environment

Windows:
```bash
py -m venv venv
venv\Scripts\activate
```

macOS/Linux:
```bash
python3 -m venv venv
source venv/bin/activate
```

## 3. Install packages
```bash
pip install -r requirements.txt
```

## 4. Add a labelled dataset
Place a CSV file at `dataset/news.csv` with exactly these column names:

| text | label |
|---|---|
| Full news article text... | REAL |
| Full news article text... | FAKE |

Use a reputable, appropriately licensed dataset. Check its documentation because label conventions differ between datasets. The training script accepts REAL/FAKE, TRUE/FALSE, 0/1 and a few common equivalents. Ensure both classes are present and that each row contains enough text.

## 5. Train the machine-learning model
```bash
python train_model.py
```
The script creates `model/fake_news_model.pkl` and prints test-set metrics. Do not treat accuracy as proof of real-world reliability. Evaluate precision, recall, F1-score, class balance, dataset age, leakage and performance on new sources.

## 6. Start the website
```bash
python app.py
```
Open `http://127.0.0.1:5000` in your browser.

## How the backend works
1. The browser sends the submitted text to `POST /api/verify`.
2. Flask validates the input.
3. The saved scikit-learn pipeline applies TF-IDF and Logistic Regression.
4. Flask returns a JSON prediction and model confidence.
5. JavaScript displays the result without reloading the page.

## Important limitations
- The website performs text classification; it does not search the web or independently fact-check claims.
- Model confidence is not the probability that a story is true.
- The prediction depends on the quality, balance, representativeness and age of the training data.
- Never use this prototype as the sole basis for consequential decisions.
- The included images are loaded from Unsplash image URLs and therefore require an internet connection. Replace them with locally licensed images if needed.
- Before public deployment, turn off Flask debug mode, configure production hosting, add request limits, CSRF/security controls as appropriate, privacy disclosures and monitoring.
