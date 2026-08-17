import json
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

FEATURE_NAMES = ["nose_x", "nose_y", "shoulder_x", "shoulder_y", "head_drop", "head_forward"]

with open("training_data.json", "r") as f:
    records = json.load(f)

X = []
y = []

for record in records:
    features = record["features"]
    X.append([features[name] for name in FEATURE_NAMES])
    y.append(record["label"])

print("データ件数:", len(X))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("正解率:", round(accuracy_score(y_test, y_pred) * 100, 1), "%")
print()
print(classification_report(y_test, y_pred, target_names=["休憩", "集中"]))

print("どの特徴量が重要だったか:")
for name, importance in zip(FEATURE_NAMES, model.feature_importances_):
    print(" ", name, ":", round(importance * 100, 1), "%")

joblib.dump(model, "model.joblib")
print()
print("モデルを model.joblib に保存しました")
