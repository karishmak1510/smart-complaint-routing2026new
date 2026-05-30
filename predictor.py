import pickle

# Load trained model
model = pickle.load(open("model.pkl", "rb"))

# Load vectorizer
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

def predict(text):

    # Convert to lowercase
    text = text.lower()

    # Convert text to vector
    text_vec = vectorizer.transform([text])

    # Predict department
    result = model.predict(text_vec)[0]

    # Debug Output
    print("\n==============================")
    print("Complaint:", text)
    print("Predicted Department:", result)
    print("==============================\n")

    return result