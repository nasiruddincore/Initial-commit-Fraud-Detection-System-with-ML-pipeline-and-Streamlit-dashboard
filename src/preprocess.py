from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

def preprocess(df):
    X = df.drop("Class", axis=1)
    y = df["Class"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    smote = SMOTE()
    X_res, y_res = smote.fit_resample(X_scaled, y)

    return X_res, y_res, scaler