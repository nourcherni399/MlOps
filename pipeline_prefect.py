import argparse
import subprocess
import sys

from prefect import flow, task

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
]


# 1. Installer les dependances
@task(name="install-dependencies")
def install_dependencies():
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        check=True,
    )
    print("Dependencies installed.")


# 2. Formater le code
@task(name="format-code")
def format_code():
    subprocess.run(
        [sys.executable, "-m", "black"] + FILES,
        check=True,
    )
    print("Code formatted.")


# 3. Verifier la qualite du code
@task(name="code-quality")
def code_quality():
    subprocess.run(
        [sys.executable, "-m", "ruff", "check"] + FILES,
        check=True,
    )
    print("Code quality checked.")


# 4. Verifier la securite du code
@task(name="code-security")
def code_security():
    subprocess.run(
        [sys.executable, "-m", "bandit", "-ll"] + FILES,
        check=True,
    )
    print("Code security checked.")


# 5. Executer les tests unitaires
@task(name="unit-tests")
def run_tests():
    subprocess.run(
        [sys.executable, "-m", "pytest", "-v"],
        check=True,
    )
    print("Unit tests passed.")


# 6. Preparer les donnees
@task(name="prepare-data")
def prepare_data_task():
    return prepare_data()


# 7. Entrainer le modele
@task(name="train-model")
def train_model_task(x_train, y_train):
    return train_model(x_train, y_train)


# 8. Sauvegarder le modele
@task(name="save-model")
def save_model_task(model):
    save_model(model)


# 9. Charger le modele
@task(name="load-model")
def load_model_task():
    return load_model()


# 10. Evaluer le modele
@task(name="evaluate-model")
def evaluate_model_task(model, x_test, y_test):
    return evaluate_model(model, x_test, y_test)


# 11. Effectuer des predictions
@task(name="predict-model")
def predict_model_task(model, x_test):
    predictions = model.predict(x_test)
    print("Predictions:", predictions[:10])
    return predictions


# FLOW ALL : toutes les etapes
@flow(name="all")
def all_flow():
    install_dependencies()
    format_code()
    code_quality()
    code_security()
    run_tests()

    x_train, x_test, y_train, y_test = prepare_data_task()

    model = train_model_task(x_train, y_train)

    save_model_task(model)

    evaluate_model_task(model, x_test, y_test)

    predict_model_task(model, x_test)


# FLOW TRAIN : preparation et entrainement
@flow(name="train")
def train_flow():
    x_train, _, y_train, _ = prepare_data_task()

    model = train_model_task(x_train, y_train)

    save_model_task(model)


# FLOW EVALUATE : chargement et evaluation
@flow(name="evaluate")
def evaluate_flow():
    _, x_test, _, y_test = prepare_data_task()

    model = load_model_task()

    evaluate_model_task(model, x_test, y_test)

    predict_model_task(model, x_test)


# FLOW CODE : controles du code
@flow(name="code")
def code_flow():
    install_dependencies()
    format_code()
    code_quality()
    code_security()
    run_tests()


# FLOW PREDICTION : chargement et prediction
@flow(name="prediction")
def predict_flow():
    _, x_test, _, _ = prepare_data_task()

    model = load_model_task()

    predict_model_task(model, x_test)


# Lancement depuis le terminal
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--flow",
        required=True,
        choices=[
            "all",
            "train",
            "entrainement",
            "evaluate",
            "code",
            "prediction",
        ],
    )

    args = parser.parse_args()

    if args.flow == "all":
        all_flow()

    elif args.flow in ["train", "entrainement"]:
        train_flow()

    elif args.flow == "evaluate":
        evaluate_flow()

    elif args.flow == "code":
        code_flow()

    elif args.flow == "prediction":
        predict_flow()


if __name__ == "__main__":
    main()
