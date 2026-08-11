"""
Full pipeline : dataset->embedding->train classifiers -> save models

Install requirements first:
    pip install sentence-transformers scikit-learn joblib pandas openpyxl

Run this on first built if needed or going to train another model
"""
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
import joblib

# STEP 1 : Load labeled dataset

DATA_PATH = "Intent_Classification_Dataset_V2_labeled.xlsx"
df = pd.read_excel(DATA_PATH)
df.columns = [c.strip() for c in df.columns]
df = df.dropna(subset=["transcript", "intent", "service_type", "urgency_level"])

print(df.columns)
print(f"Loaded {len(df)} rows")
print(df["intent"].value_counts())
print(df["urgency_level"].value_counts())

#STEP 2 : Loading the embedding module

embedder = SentenceTransformer('all-MiniLM-L6-v2')

#STEP 3: Turn every transcript into vectors

transcripts = df["transcript"].tolist()

print("Generating embeddings for the all rows ... (this may take a few minutes)")
embeddings = embedder.encode(transcripts,batch_size = 64, show_progress_bar=True, convert_to_numpy=True)
print("Embedding shape:", embeddings.shape)

#SAVE embeddings to disk we do not need to recompute again
np.save("transcript_embeddings.npy", embeddings)
df.to_csv("dataset_with_index.csv", index=False)


#STEP 4: Encode the labels
intent_encoder = LabelEncoder()
y_intent = intent_encoder.fit_transform(df["intent"])

service_encoder = LabelEncoder()
y_service = service_encoder.fit_transform(df["service_type"])

urgency_encoder = LabelEncoder()
y_urgency = urgency_encoder.fit_transform(df["urgency_level"])


#STEP 5: Split into train/test sets
(X_train, X_test,
 y_intent_train, y_intent_test,
 y_service_train, y_service_test,
 y_urgency_train, y_urgency_test) = train_test_split(
    embeddings, y_intent, y_service, y_urgency,
    test_size=0.2, random_state=42, stratify=y_intent
)


#STEP 6: Train a classifier for INTENT
intent_clf = LogisticRegression(max_iter=1000,class_weight="balanced")
intent_clf.fit(X_train,y_intent_train)

print("\n=== INTENT CLASSIFICATION REPORT ===")
y_pred = intent_clf.predict(X_test)
print(classification_report(y_intent_test,y_pred,target_names=intent_encoder.classes_))


service_clf = LogisticRegression(max_iter=1000,class_weight="balanced")
service_clf.fit(X_train,y_service_train)

print("\n=== SERVICE CLASSIFICATION REPORT ===")
y_pred_service = service_clf.predict(X_test)
print(classification_report(y_service_test,y_pred_service,target_names=service_encoder.classes_))


# STEP 6b: Train a classifier for URGENCY
urgency_clf = LogisticRegression(max_iter=1000, class_weight="balanced")
urgency_clf.fit(X_train, y_urgency_train)

print("\n=== URGENCY CLASSIFICATION REPORT ===")
y_pred_urgency = urgency_clf.predict(X_test)
print(classification_report(y_urgency_test, y_pred_urgency, target_names=urgency_encoder.classes_))


#STEP 7 save model for later use
joblib.dump(intent_clf, "../models/intent_classifier_lr.joblib")
joblib.dump(service_clf, "../models/service_classifier_lr.joblib")
joblib.dump(intent_encoder, "../models/intent_encoder_lr.joblib")
joblib.dump(service_encoder, "../models/service_encoder_lr.joblib")

joblib.dump(urgency_clf, "../models/urgency_classifier_lr.joblib")
joblib.dump(urgency_encoder, "../models/urgency_encoder_lr.joblib")

print("\nSaved: intent_classifier_lr.joblib, service_classifier_lr.joblib,")
print("       intent_encoder_lr.joblib, service_encoder_lr.joblib,")
print("       urgency_classifier_lr.joblib, urgency_encoder_lr.joblib")
print("\nDone. See predict_example.py for how to use these on new input.")