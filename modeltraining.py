from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pandas as pd
import pickle
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("gesture_data.csv")

# Split dataset into features (X) and labels (y)
X = df.iloc[:, :-1]  # All columns except the last one (landmarks)
y = df.iloc[:, -1]   # Last column (gesture label)

# Train-test split (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest Classifier
clf = RandomForestClassifier(n_estimators=100)
clf.fit(X_train, y_train)

# Perform 5-fold cross-validation
cv_scores = cross_val_score(clf, X, y, cv=5)
print(f"\n📊 Cross-Validation Accuracy: {np.mean(cv_scores) * 100:.2f}%")

# Predictions on test set
y_pred = clf.predict(X_test)

# Calculate and print accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\n✅ Model Accuracy: {accuracy * 100:.2f}%")

# Print classification report
print("\n🔹 Classification Report:\n")
print(classification_report(y_test, y_pred))

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=set(y), yticklabels=set(y))
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# Save trained model
with open("gesture_classifier.pkl", "wb") as f:
    pickle.dump(clf, f)

print("\n✅ Model Trained and Saved!")
