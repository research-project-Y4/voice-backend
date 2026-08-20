from sentence_transformers import SentenceTransformer
import joblib
import os

#Load models at start in singleton

embedder = SentenceTransformer('all-MiniLM-L6-v2')

BASE_DIR = os.path.dirname(os.path.dirname(__file__))  # app/
MODEL_DIR = os.path.join(BASE_DIR, "models")

intent_clf = joblib.load(os.path.join(MODEL_DIR, "intent_classifier_lr.joblib"))
intent_encoder = joblib.load(os.path.join(MODEL_DIR, "intent_encoder_lr.joblib"))
service_clf = joblib.load(os.path.join(MODEL_DIR, "service_classifier_lr.joblib"))
service_encoder = joblib.load(os.path.join(MODEL_DIR, "service_encoder_lr.joblib"))
urgency_clf = joblib.load(os.path.join(MODEL_DIR, "urgency_classifier_lr.joblib"))
urgency_encoder = joblib.load(os.path.join(MODEL_DIR, "urgency_encoder_lr.joblib"))

# Ground truth label list, derived from the trained encoder so it can never
# drift from what the classifier actually knows about (used to constrain the
# vision model's service-type guess to the same closed vocabulary).
SERVICE_TYPE_LABELS: list[str] = list(service_encoder.classes_)

def predict(translated_text: str):
    # TURN translated text similar to trained vector
    vector = embedder.encode([translated_text])

    # ask each classifier to predict
    intent_prediction = intent_clf.predict(vector)[0]
    service_prediction = service_clf.predict(vector)[0]
    urgency_prediction = urgency_clf.predict(vector)[0]

    # confidence score
    intent_probability = intent_clf.predict_proba(vector)[0]
    service_probability = service_clf.predict_proba(vector)[0]
    urgency_probability = urgency_clf.predict_proba(vector)[0]

    # convert back to human-readable text
    intent_label = intent_encoder.inverse_transform([intent_prediction])[0]
    service_label = service_encoder.inverse_transform([service_prediction])[0]
    urgency_label = urgency_encoder.inverse_transform([urgency_prediction])[0]

    return {
        "intent": intent_label,
        "intent_confidence": float(intent_probability.max()),
        "service_type": service_label,
        "service_confidence": float(service_probability.max()),
        "urgency": urgency_label,
        "urgency_confidence": float(urgency_probability.max()),
    }

if __name__ == "__main__":
    examples = [
        "the toilet is clogged",
        "someone has collapsed",
        "i need a plumber immediately",
        "my ac is not working",
    ]
    for text in examples:
        result = predict(text)
        print(f"{text!r} -> {result}")



