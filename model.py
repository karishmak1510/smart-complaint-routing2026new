import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import pickle

# Load dataset
data = pd.read_csv("dataset.csv")

# Clean department names (remove extra spaces)
data["department"] = data["department"].astype(str).str.strip()

# Remove accidental header rows inside dataset
data = data[data["department"] != "department"]

# Remove empty rows
data = data.dropna(subset=["text", "department"])

print("\n📌 Departments Found:")
print(sorted(data["department"].unique()))

print("\n📊 Department Counts:")
print(data["department"].value_counts())

# Input and Output
X = data["text"]
y = data["department"]

# Convert text to numerical vectors
vectorizer = CountVectorizer()
X_vec = vectorizer.fit_transform(X)

# Train model
model = MultinomialNB()
model.fit(X_vec, y)

print("\n🎯 Learned Classes:")
print(model.classes_)

# Save model and vectorizer
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("\n✅ Model trained successfully")
print("✅ model.pkl saved")
print("✅ vectorizer.pkl saved")