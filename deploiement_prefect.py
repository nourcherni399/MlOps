
from prefect import serve
from prefect.client.schemas.schedules import CronSchedule

from pipeline_prefect import (
    all_flow,
    train_flow,
    predict_flow,
    code_flow
)

if __name__ == "__main__":

    # Pipeline complet : chaque nuit à 2h
    pipeline_deployment = all_flow.to_deployment(
        name="ml-pipeline-all",
        schedule=CronSchedule(
            cron="0 2 * * *",
            timezone="Africa/Tunis"
        )
    )

    # Réentraînement : chaque lundi à 3h
    train_deployment = train_flow.to_deployment(
        name="ml-pipeline-train",
        schedule=CronSchedule(
            cron="0 3 * * 1",
            timezone="Africa/Tunis"
        )
    )

    # Prédiction : toutes les heures
    prediction_deployment = predict_flow.to_deployment(
        name="ml-pipeline-prediction",
        schedule=CronSchedule(
            cron="0 * * * *",
            timezone="Africa/Tunis"
        )
    )

    # Vérification du code : lancement manuel uniquement
    code_deployment = code_flow.to_deployment(
        name="ml-pipeline-code"
    )

    serve(
        pipeline_deployment,
        train_deployment,
        prediction_deployment,
        code_deployment
    )
