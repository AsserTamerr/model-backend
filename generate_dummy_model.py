# generate_dummy_model.py

from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import joblib
from sklearn.svm import SVC


# Dummy training data: 2 samples
X = pd.DataFrame({
    "pclass": [1, 3],
    "sex": [0, 1],  # Assume 0=male, 1=female
    "age": [25, 30],
    "fare": [80, 7],
    "embarked": [0, 2],  # encoded as 0/1/2
    "title": [1, 3],
    "is_alone": [1, 0],
    "age*class": [25, 90]
})
y = [1, 0]  # survived or not

# Train dummy model
clf = RandomForestClassifier()
clf.fit(X, y)

# Save to trained_models/
joblib.dump(clf, "trained_models/random_forest.pkl")
print("✅ Dummy model saved.")

# Dummy SVM model
svm = SVC(probability=True)
svm.fit(X, y)
joblib.dump(svm, "trained_models/svm.pkl")
print("✅ Dummy SVM model saved.")