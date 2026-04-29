from sklearn.model_selection import train_test_split
from src.data_loader import load_data
from src.preprocess import preprocess
from src.model import train
from src.database import save_to_db
import joblib, os

def run():
    print("Loading data...")
    df = load_data()

    print("Saving to database...")
    save_to_db(df)

    print("Preprocessing...")
    X, y, scaler = preprocess(df)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    print("Training model...")
    model = train(X_train, y_train)

    base = os.path.dirname(os.path.abspath(__file__))
    joblib.dump(scaler, os.path.join("models", "scaler.pkl"))

    print("Completed successfully.")

if __name__ == "__main__":
    run()