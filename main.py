import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

TRAIN_FILE = "train.csv"
FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
TARGET = "Survived"
NUMERIC_FEATURES = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
CATEGORICAL_FEATURES = ["Sex", "Embarked"]


def build_model() -> Pipeline:
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, NUMERIC_FEATURES),
        ("cat", categorical_transformer, CATEGORICAL_FEATURES),
    ])

    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=200, random_state=42)),
    ])


def print_passenger_predictions(model: Pipeline, passengers: pd.DataFrame) -> None:
    predictions = model.predict(passengers)
    probabilities = model.predict_proba(passengers)

    for i, (prediction, probability) in enumerate(zip(predictions, probabilities), start=1):
        print(f"Passenger {i}:")
        print("Predicted survival:", "Survived" if prediction == 1 else "Did not survive")
        print("Chance of not surviving:", round(probability[0] * 100, 2), "%")
        print("Chance of surviving:", round(probability[1] * 100, 2), "%")
        print()


def main() -> None:
    df = pd.read_csv(TRAIN_FILE)
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = build_model()
    model.fit(X_train, y_train)

    test_predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, test_predictions)
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print(classification_report(y_test, test_predictions))

    my_passengers = pd.DataFrame([
        {
            "Pclass": 2,
            "Sex": "male",
            "Age": 24,
            "SibSp": 0,
            "Parch": 1,
            "Fare": 15,
            "Embarked": "S",
        },
        {
            "Pclass": 1,
            "Sex": "female",
            "Age": 35,
            "SibSp": 1,
            "Parch": 0,
            "Fare": 80,
            "Embarked": "C",
        },
        {
            "Pclass": 3,
            "Sex": "male",
            "Age": 19,
            "SibSp": 0,
            "Parch": 0,
            "Fare": 8,
            "Embarked": "Q",
        },
        {
            "Pclass": 3,
            "Sex": "female",
            "Age": 28,
            "SibSp": 2,
            "Parch": 1,
            "Fare": 22,
            "Embarked": "S",
        },
    ])

    print_passenger_predictions(model, my_passengers)


if __name__ == "__main__":
    main()