from sklearn.ensemble import RandomForestClassifier
import joblib, os

def train(X, y):
    model = RandomForestClassifier(n_estimators=120, random_state=42)
    model.fit(X, y)

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_dir = os.path.join(base, "models")
    os.makedirs(model_dir, exist_ok=True)

    joblib.dump(model, os.path.join(model_dir, "model.pkl"))
    return model