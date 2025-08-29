import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pickle
import os
import re
import warnings

warnings.filterwarnings("ignore")

print("🚀 Enhanced Sentiment Analysis Model Training")
print("=" * 50)

# Load sample dataset
try:
    df = pd.read_csv(os.path.join(os.path.dirname(__file__), "sample_dataset.csv"))
    print(f"✅ Dataset loaded: {df.shape[0]} samples")
    print(f"📊 Label distribution: {dict(df['label'].value_counts())}")
except FileNotFoundError:
    print("❌ Error: sample_dataset.csv not found!")
    print("Please ensure the dataset file is in the same directory as this script.")
    exit(1)


# Enhanced text preprocessing
def preprocess_text(text):
    """Enhanced text preprocessing function"""
    if pd.isna(text):
        return ""

    # Convert to lowercase
    text = text.lower()

    # Remove URLs, mentions, hashtags
    text = re.sub(r"http\S+|www.\S+|@\w+|#", "", text)

    # Remove extra punctuation but keep some for sentiment
    text = re.sub(r"[^\w\s!?.:;-]", "", text)

    # Replace multiple spaces with single space
    text = re.sub(r"\s+", " ", text).strip()

    return text


# Apply preprocessing
print("\n🔄 Preprocessing text data...")
df["text_cleaned"] = df["text"].apply(preprocess_text)
print("✅ Text preprocessing completed")

# Prepare features and labels
X = df["text_cleaned"]
y = df["label"]

# Split the data with stratification for balanced classes
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n📈 Training set size: {len(X_train)}")
print(f"📉 Test set size: {len(X_test)}")

# Enhanced feature extraction with optimized parameters
vectorizer = CountVectorizer(
    max_features=5000,  # Limit features for efficiency
    ngram_range=(1, 2),  # Use unigrams and bigrams
    min_df=2,  # Remove rare words
    max_df=0.95,  # Remove very common words
    stop_words="english",  # Remove English stopwords
)

print("\n🔧 Extracting features...")
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)
print(f"✅ Feature matrix shape: {X_train_vec.shape}")

# Test multiple models to find the best one
models = {
    "Naive Bayes": MultinomialNB(alpha=0.1),
    "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(random_state=42, probability=True),
}

print("\n🤖 Training and evaluating models...")
best_score = 0
best_model = None
best_model_name = ""

for name, model in models.items():
    print(f"  📊 Training {name}...")

    # Cross-validation to get reliable performance estimate
    cv_scores = cross_val_score(model, X_train_vec, y_train, cv=5, scoring="accuracy")
    cv_mean = cv_scores.mean()

    print(f"    ✓ CV Accuracy: {cv_mean:.4f} ± {cv_scores.std():.4f}")

    # Keep track of the best model
    if cv_mean > best_score:
        best_score = cv_mean
        best_model = model
        best_model_name = name

print(f"\n🏆 Best Model: {best_model_name}")
print(f"🎯 Best CV Score: {best_score:.4f}")

# Hyperparameter tuning for the best model
print(f"\n🔬 Fine-tuning {best_model_name}...")

if best_model_name == "Logistic Regression":
    param_grid = {"C": [0.1, 1, 10], "solver": ["lbfgs", "liblinear"]}
elif best_model_name == "Naive Bayes":
    param_grid = {"alpha": [0.01, 0.1, 0.5, 1.0]}
elif best_model_name == "Random Forest":
    param_grid = {"n_estimators": [50, 100, 200], "max_depth": [10, 20, None]}
elif best_model_name == "SVM":
    param_grid = {"C": [0.1, 1, 10], "kernel": ["linear", "rbf"]}

# Grid search for optimal hyperparameters
grid_search = GridSearchCV(
    models[best_model_name], param_grid, cv=5, scoring="accuracy", n_jobs=-1
)
grid_search.fit(X_train_vec, y_train)

print(f"🎛️ Best parameters: {grid_search.best_params_}")
print(f"📈 Optimized CV score: {grid_search.best_score_:.4f}")

# Final model training
final_model = grid_search.best_estimator_

# Evaluate on test set
y_pred = final_model.predict(X_test_vec)
test_accuracy = accuracy_score(y_test, y_pred)

print(f"\n📊 Final Model Performance:")
print(f"🎯 Test Accuracy: {test_accuracy:.4f}")
print("\n📋 Detailed Classification Report:")
print(classification_report(y_test, y_pred))

# Create model directory
model_dir = os.path.join(os.path.dirname(__file__), "model")
if not os.path.exists(model_dir):
    os.makedirs(model_dir)
    print(f"📁 Created model directory: {model_dir}")

# Save the trained model and vectorizer
model_path = os.path.join(model_dir, "sentiment_model.pkl")
vectorizer_path = os.path.join(model_dir, "vectorizer.pkl")

with open(model_path, "wb") as f:
    pickle.dump(final_model, f)

with open(vectorizer_path, "wb") as f:
    pickle.dump(vectorizer, f)

print(f"\n💾 Model saved to: {model_path}")
print(f"💾 Vectorizer saved to: {vectorizer_path}")

# Test the saved model with sample predictions
print(f"\n🧪 Testing model with sample texts:")
test_samples = [
    "This product is absolutely amazing! I love it so much!",
    "Terrible quality. Worst purchase ever. Complete waste of money.",
    "It's okay, works as expected. Nothing special but decent.",
    "Outstanding service and excellent quality! Highly recommend!",
    "Poor customer service. Very disappointed with this experience.",
]

for i, text in enumerate(test_samples, 1):
    processed_text = preprocess_text(text)
    text_vec = vectorizer.transform([processed_text])
    prediction = final_model.predict(text_vec)[0]

    # Get confidence score
    probabilities = final_model.predict_proba(text_vec)[0]
    confidence = max(probabilities)

    print(f"\n{i}. Text: '{text[:50]}{'...' if len(text) > 50 else ''}'")
    print(f"   Prediction: {prediction.upper()} (confidence: {confidence:.3f})")

print("\n" + "=" * 50)
print("✅ Enhanced sentiment analysis model training completed!")
print(f"🎖️ Final model: {best_model_name}")
print(f"📊 Performance: {test_accuracy:.1%} accuracy")
print(f"📁 Files saved in: {model_dir}")
print("\n🚀 Your Flask API will now use this enhanced model!")
