import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# 1. Load Dataset (Ensure 'news.csv' is in your directory with 'text' and 'label' columns)
# If you don't have a dataset ready instantly, you can replace this with a dummy dataframe for testing.
try:
    df = pd.read_csv('news.csv')
    print("Dataset loaded successfully! Shape:", df.shape)
except FileNotFoundError:
    print("Please place your 'news.csv' dataset in the project directory.")
    exit()

# 2. Define Features and Labels
X = df['text']
y = df['label']

# 3. Split Data into Training and Testing Sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Convert Text Data to Numerical TF-IDF Vectors
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

# 5. Train the Model using Logistic Regression
model = LogisticRegression()
model.fit(X_train_vectorized, y_train)

# 6. Evaluate the Model
predictions = model.predict(X_test_vectorized)
print("\n--- Model Evaluation ---")
print(f"Accuracy Score: {accuracy_score(y_test, predictions) * 100:.2f}%")
print("\nClassification Report:\n", classification_report(y_test, predictions))

# 7. Test with a Custom Input
def predict_news(news_text):
    input_vectorized = vectorizer.transform([news_text])
    prediction = model.predict(input_vectorized)
    return "Fake News" if prediction[0] == 1 or prediction[0] == "FAKE" else "Real News"

# Example test
sample_article = "Government announces a brand new initiative to boost technology education across universities."
print(f"\nPrediction for sample text: {predict_news(sample_article)}")
