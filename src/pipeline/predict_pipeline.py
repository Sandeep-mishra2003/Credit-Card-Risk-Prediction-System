import os
import sys
import pandas as pd
from dataclasses import dataclass
from flask import request

from src.logger import logging
from src.exception import CustomException
from src.constant import *
from src.utils.main_utils import MainUtils


@dataclass
class PredictionPipelineConfig:
    prediction_output_dirname: str = "predictions"
    prediction_file_name: str = "predicted_file.csv"
    trained_model_file_path: str = os.path.join(artifact_folder, "model.pkl")
    preprocessor_path: str = os.path.join(artifact_folder, "preprocessor.pkl")
    prediction_file_path: str = os.path.join(
        prediction_output_dirname, prediction_file_name
    )


class PredictionPipeline:
    def __init__(self, request: request):
        self.request = request
        self.utils = MainUtils()
        self.prediction_pipeline_config = PredictionPipelineConfig()

    # ---------------- SAVE INPUT FILE ---------------- #

    def save_input_files(self) -> str:
        try:
            pred_file_input_dir = "prediction_artifacts"
            os.makedirs(pred_file_input_dir, exist_ok=True)

            input_csv_file = self.request.files.get("file")

            if input_csv_file is None or input_csv_file.filename == "":
                raise Exception("No file uploaded. Please upload a valid CSV file.")

            pred_file_path = os.path.join(
                pred_file_input_dir, input_csv_file.filename
            )

            input_csv_file.save(pred_file_path)

            return pred_file_path

        except Exception as e:
            raise CustomException(e, sys)

    # ---------------- PREDICT ---------------- #

    def predict(self, features: pd.DataFrame):
        try:
            model_path = self.prediction_pipeline_config.trained_model_file_path
            preprocessor_path = self.prediction_pipeline_config.preprocessor_path

            model = self.utils.load_object(file_path=model_path)
            preprocessor = self.utils.load_object(file_path=preprocessor_path)

            transformed_features = preprocessor.transform(features)
            preds = model.predict(transformed_features)

            return preds

        except Exception as e:
            raise CustomException(e, sys)

    # ---------------- GET PREDICTION DATAFRAME ---------------- #

    def get_predicted_dataframe(self, input_dataframe_path: str):
        try:
            prediction_column_name: str = TARGET_COLUMN

            # Try reading CSV safely
            try:
                input_dataframe = pd.read_csv(
                    input_dataframe_path,
                    engine="python",
                    on_bad_lines="skip"
                )
            except:
                input_dataframe = pd.read_csv(
                    input_dataframe_path,
                    sep=";",
                    engine="python",
                    on_bad_lines="skip"
                )

            if input_dataframe.empty:
                raise Exception("Uploaded CSV is empty or incorrectly formatted.")

            # Drop unwanted column
            if "Unnamed: 0" in input_dataframe.columns:
                input_dataframe = input_dataframe.drop(columns=["Unnamed: 0"])

            predictions = self.predict(input_dataframe)

            input_dataframe[prediction_column_name] = predictions

            os.makedirs(
                self.prediction_pipeline_config.prediction_output_dirname,
                exist_ok=True
            )

            input_dataframe.to_csv(
                self.prediction_pipeline_config.prediction_file_path,
                index=False
            )

            logging.info("Predictions completed successfully.")

        except Exception as e:
            raise CustomException(e, sys) from e

    # ---------------- RUN PIPELINE ---------------- #

    def run_pipeline(self):
        try:
            input_csv_path = self.save_input_files()
            self.get_predicted_dataframe(input_csv_path)

            return self.prediction_pipeline_config

        except Exception as e:
            raise CustomException(e, sys)
