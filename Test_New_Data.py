import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import Electricity_Bill_Power_Usage_Predictor as Project


class TestElectricityProject(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.TempDirectory = tempfile.TemporaryDirectory()

        cls.TestPath = Path(cls.TempDirectory.name)

        cls.TestOutput = cls.TestPath / "outputs"
        cls.TestImages = cls.TestPath / "images"

        cls.TestOutput.mkdir()
        cls.TestImages.mkdir()

        # Generate test input data

        np.random.seed(42)

        Dates = pd.date_range(
            start="2007-01-01",
            periods=15 * 24 * 60,
            freq="min"
        )

        cls.RawData = pd.DataFrame({

            "Date": Dates.strftime("%d/%m/%Y"),

            "Time": Dates.strftime("%H:%M:%S"),

            "Global_active_power": np.random.uniform(
                0.2, 5.0, len(Dates)
            ),

            "Global_reactive_power": np.random.uniform(
                0.0, 0.5, len(Dates)
            ),

            "Voltage": np.random.uniform(
                220, 245, len(Dates)
            ),

            "Global_intensity": np.random.uniform(
                1, 25, len(Dates)
            ),

            "Sub_metering_1": np.random.uniform(
                0, 5, len(Dates)
            ),

            "Sub_metering_2": np.random.uniform(
                0, 5, len(Dates)
            ),

            "Sub_metering_3": np.random.uniform(
                0, 10, len(Dates)
            )
        })

    @classmethod
    def tearDownClass(cls):

        cls.TempDirectory.cleanup()

    # Prepare test data with DateTime column

    def get_test_data(self):

        Data = self.RawData.copy()

        Data["DateTime"] = pd.to_datetime(
            Data["Date"].astype(str) + " " + Data["Time"].astype(str),
            format="%d/%m/%Y %H:%M:%S",
            errors="coerce"
        )

        Data = Data.dropna(
            subset=["DateTime"]
        )

        return Data

    def setUp(self):

        self.OutputPatch = patch.object(
            Project,
            "OUTPUT_DIR",
            self.TestOutput
        )

        self.ImagePatch = patch.object(
            Project,
            "IMAGE_DIR",
            self.TestImages
        )

        self.OutputPatch.start()
        self.ImagePatch.start()

    def tearDown(self):

        self.OutputPatch.stop()
        self.ImagePatch.stop()

    # TEST 1: Dataset Loading

    def test_dataset_loading(self):

        DatasetPath = self.TestPath / "test_dataset.txt"

        self.RawData.to_csv(
            DatasetPath,
            sep=";",
            index=False
        )

        with patch.object(
            Project,
            "DATA_PATH",
            DatasetPath
        ):

            Data = Project.LoadDataset()

        self.assertFalse(Data.empty)

        self.assertIn(
            "DateTime",
            Data.columns
        )

        print("\nTEST 1 PASSED: Dataset Loading")

    # TEST 2: Data Quality Analysis

    def test_data_quality_analysis(self):

        Result = Project.DataQualityAnalysis(
            self.RawData.copy()
        )

        self.assertFalse(Result.empty)

        self.assertTrue(
            (self.TestOutput / "data_quality_summary.csv").exists()
        )

        print("\nTEST 2 PASSED: Data Quality Analysis")

    # TEST 3: Data Preprocessing

    def test_data_preprocessing(self):

        Data = Project.PrepareData(
            self.get_test_data()
        )

        self.assertFalse(Data.empty)

        self.assertIn(
            "Energy_kWh",
            Data.columns
        )

        self.assertIn(
            "Previous_Hour_Usage",
            Data.columns
        )

        self.assertIn(
            "Rolling_24_Hour_Usage",
            Data.columns
        )

        print("\nTEST 3 PASSED: Data Preprocessing")

    # TEST 4: Graph Generation

    def test_graph_generation(self):

        Data = Project.PrepareData(
            self.get_test_data()
        )

        Project.CreateGraphs(Data)

        self.assertTrue(
            (self.TestImages / "hourly_consumption.png").exists()
        )

        self.assertTrue(
            (self.TestImages / "usage_by_hour.png").exists()
        )

        self.assertTrue(
            (self.TestImages / "monthly_consumption.png").exists()
        )

        print("\nTEST 4 PASSED: Graph Generation")

    # TEST 5: Machine Learning Model Training

    def test_model_training(self):

        Data = Project.PrepareData(
            self.get_test_data()
        )

        Model = Project.TrainModels(Data)

        self.assertIsNotNone(Model)

        self.assertTrue(
            (self.TestOutput / "Power_Usage_Model.pkl").exists()
        )

        self.assertTrue(
            (self.TestOutput / "model_comparison.csv").exists()
        )

        print("\nTEST 5 PASSED: Model Training")

    # TEST 6: Next Hour Prediction

    def test_next_hour_prediction(self):

        Data = Project.PrepareData(
            self.get_test_data()
        )

        Project.TrainModels(Data)

        Project.PredictNextHour(Data)

        self.assertTrue(
            (self.TestOutput / "next_hour_prediction.csv").exists()
        )

        print("\nTEST 6 PASSED: Next Hour Prediction")

    # TEST 7: Anomaly Detection

    def test_anomaly_detection(self):

        Data = Project.PrepareData(
            self.get_test_data()
        )

        Project.DetectAnomalies(Data)

        self.assertTrue(
            (self.TestOutput / "anomaly_detection_results.csv").exists()
        )

        self.assertTrue(
            (self.TestImages / "anomaly_detection.png").exists()
        )

        print("\nTEST 7 PASSED: Anomaly Detection")

    # TEST 8: Monthly Bill Estimation

    def test_monthly_bill_estimation(self):

        Data = Project.PrepareData(
            self.get_test_data()
        )

        Project.EstimateBill(Data)

        self.assertTrue(
            (self.TestOutput / "monthly_bill_estimates.csv").exists()
        )

        print("\nTEST 8 PASSED: Monthly Bill Estimation")

    # TEST 9: Energy Usage Insights

    def test_energy_usage_insights(self):

        Data = Project.PrepareData(
            self.get_test_data()
        )

        Project.ShowInsights(Data)

        print("\nTEST 9 PASSED: Energy Usage Insights")


# =====================================================
# RUN ALL TESTS
# =====================================================

if __name__ == "__main__":

    unittest.main(verbosity=2)