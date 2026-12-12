import logging
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor,
    IsolationForest
)

from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.model_selection import TimeSeriesSplit, cross_val_score

from sklearn.pipeline import Pipeline


# =====================================================
# PROJECT SETTINGS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "Data" / "household_power_consumption.txt"

OUTPUT_DIR = BASE_DIR / "outputs"
IMAGE_DIR = BASE_DIR / "images"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

TARIFF_PER_UNIT = 8.0

SHOW_GRAPHS = True

NUMERIC_COLUMNS = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3"
]

logging.basicConfig(
    filename=OUTPUT_DIR / "project.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


# =====================================================
# STEP 1: LOAD DATASET
# =====================================================

def LoadDataset():

    print("\nSTEP 1: LOAD DATASET")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    Data = pd.read_csv(
        DATA_PATH,
        sep=";",
        na_values=["?"],
        low_memory=False
    )

    RequiredColumns = ["Date", "Time"] + NUMERIC_COLUMNS

    MissingColumns = [
        Column for Column in RequiredColumns
        if Column not in Data.columns
    ]

    if MissingColumns:
        raise ValueError(
            f"Missing required columns: {MissingColumns}"
        )

    Data["DateTime"] = pd.to_datetime(
        Data["Date"].astype(str) + " " + Data["Time"].astype(str),
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce"
    )

    for Column in NUMERIC_COLUMNS:

        Data[Column] = pd.to_numeric(
            Data[Column],
            errors="coerce"
        )

    InvalidRows = int(Data["DateTime"].isna().sum())

    Data = Data.dropna(
        subset=["DateTime"]
    ).sort_values("DateTime").copy()

    DuplicateRows = int(
        Data.duplicated(subset=["DateTime"]).sum()
    )

    Data = Data.drop_duplicates(
        subset=["DateTime"],
        keep="first"
    )

    print("Dataset loaded successfully.")
    print("Total rows:", len(Data))
    print("Invalid date rows removed:", InvalidRows)
    print("Duplicate timestamps removed:", DuplicateRows)

    logging.info("Dataset loaded successfully")

    return Data


# =====================================================
# STEP 2: DATA QUALITY ANALYSIS
# =====================================================

def DataQualityAnalysis(Data):

    print("\nSTEP 2: DATA QUALITY ANALYSIS")

    QualitySummary = pd.DataFrame({

        "Column": Data.columns,

        "Data_Type": [
            str(Data[Column].dtype)
            for Column in Data.columns
        ],

        "Missing_Values": [
            int(Data[Column].isna().sum())
            for Column in Data.columns
        ],

        "Missing_Percentage": [
            round(Data[Column].isna().mean() * 100, 2)
            for Column in Data.columns
        ],

        "Unique_Values": [
            int(Data[Column].nunique(dropna=True))
            for Column in Data.columns
        ]
    })

    print("Total rows:", len(Data))
    print("Total columns:", len(Data.columns))

    print(
        "Duplicate rows:",
        int(Data.duplicated().sum())
    )

    print(
        "Total missing values:",
        int(Data.isna().sum().sum())
    )

    print("\nData Quality Report:")

    print(QualitySummary.to_string(index=False))

    NumericSummary = Data[NUMERIC_COLUMNS].describe().T

    print("\nStatistical Summary:")

    print(NumericSummary.round(3).to_string())

    QualitySummary.to_csv(
        OUTPUT_DIR / "data_quality_summary.csv",
        index=False
    )

    NumericSummary.to_csv(
        OUTPUT_DIR / "numeric_data_summary.csv"
    )

    MissingValues = Data[NUMERIC_COLUMNS].isna().sum()

    plt.figure(figsize=(10, 5))

    MissingValues.plot(kind="bar")

    plt.title("Missing Values Analysis")
    plt.xlabel("Columns")
    plt.ylabel("Missing Values")

    plt.xticks(rotation=35, ha="right")

    plt.tight_layout()

    plt.savefig(
        IMAGE_DIR / "missing_values_analysis.png"
    )

    if SHOW_GRAPHS:
        plt.show()

    plt.close()

    print("Data quality reports saved.")

    logging.info("Data quality analysis completed")


# =====================================================
# STEP 3: DATA PREPROCESSING
# =====================================================

def PrepareData(Data):

    print("\nSTEP 3: DATA PREPROCESSING")

    Data = Data.copy()

    Data = Data.set_index(
        "DateTime"
    ).sort_index()

    # Convert minute-wise kW readings into hourly kWh.

    HourlyEnergy = (
        Data["Global_active_power"]
        .resample("h")
        .sum(min_count=1) / 60
    )

    ValidReadings = (
        Data["Global_active_power"]
        .resample("h")
        .count()
    )

    # Ignore hours having fewer than 45 readings.

    HourlyEnergy.loc[
        ValidReadings < 45
    ] = np.nan

    HourlyData = pd.DataFrame({

        "Energy_kWh": HourlyEnergy

    })

    HourlyData = HourlyData.replace(
        [np.inf, -np.inf],
        np.nan
    )

    HourlyData = HourlyData.dropna(
        subset=["Energy_kWh"]
    )

    if HourlyData.empty:

        raise ValueError(
            "No valid hourly electricity readings found."
        )

    print("Preprocessing completed.")

    print(
        "Usable hourly records:",
        len(HourlyData)
    )

    return HourlyData


# =====================================================
# STEP 4: FEATURE ENGINEERING
# =====================================================

def CreateFeatures(Data):

    print("\nSTEP 4: FEATURE ENGINEERING")

    FeatureData = Data.copy()

    # Time-based features

    FeatureData["Hour"] = FeatureData.index.hour

    FeatureData["Day"] = FeatureData.index.day

    FeatureData["Month"] = FeatureData.index.month

    FeatureData["DayOfWeek"] = FeatureData.index.dayofweek

    FeatureData["DayOfYear"] = FeatureData.index.dayofyear

    FeatureData["IsWeekend"] = (
        FeatureData.index.dayofweek >= 5
    ).astype(int)

    # Cyclical hour features

    FeatureData["Hour_Sin"] = np.sin(
        2 * np.pi * FeatureData["Hour"] / 24
    )

    FeatureData["Hour_Cos"] = np.cos(
        2 * np.pi * FeatureData["Hour"] / 24
    )

    # Cyclical day features

    FeatureData["Day_Sin"] = np.sin(
        2 * np.pi * FeatureData["DayOfWeek"] / 7
    )

    FeatureData["Day_Cos"] = np.cos(
        2 * np.pi * FeatureData["DayOfWeek"] / 7
    )

    # Cyclical month features

    FeatureData["Month_Sin"] = np.sin(
        2 * np.pi * FeatureData["Month"] / 12
    )

    FeatureData["Month_Cos"] = np.cos(
        2 * np.pi * FeatureData["Month"] / 12
    )

    # Lag features

    LagHours = [1, 2, 3, 24, 48, 168]

    for Lag in LagHours:

        FeatureData[f"Lag_{Lag}"] = (
            FeatureData["Energy_kWh"].shift(Lag)
        )

    # Rolling features use past readings only.

    FeatureData["Rolling_Mean_6"] = (
        FeatureData["Energy_kWh"]
        .shift(1)
        .rolling(6)
        .mean()
    )

    FeatureData["Rolling_Mean_24"] = (
        FeatureData["Energy_kWh"]
        .shift(1)
        .rolling(24)
        .mean()
    )

    FeatureData["Rolling_Mean_168"] = (
        FeatureData["Energy_kWh"]
        .shift(1)
        .rolling(168)
        .mean()
    )

    FeatureData["Rolling_Std_24"] = (
        FeatureData["Energy_kWh"]
        .shift(1)
        .rolling(24)
        .std()
    )

    FeatureData = FeatureData.replace(
        [np.inf, -np.inf],
        np.nan
    )

    FeatureData = FeatureData.dropna()

    if FeatureData.empty:

        raise ValueError(
            "Not enough data to create lag features."
        )

    print("Feature engineering completed.")

    print(
        "Total features:",
        len(FeatureData.columns) - 1
    )

    print(
        "Usable records:",
        len(FeatureData)
    )

    return FeatureData


# =====================================================
# STEP 5: DATA VISUALIZATION
# =====================================================

def CreateGraphs(HourlyData):

    print("\nSTEP 5: DATA VISUALIZATION")

    HourlyData = HourlyData.copy()

    # Create time-based columns
    HourlyData["Hour"] = HourlyData.index.hour
    HourlyData["Month"] = HourlyData.index.month
    HourlyData["DayOfWeek"] = HourlyData.index.dayofweek

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    # Graph 1: Hourly Energy Consumption
    plt.figure(figsize=(12, 5))
    plt.plot(HourlyData.index, HourlyData["Energy_kWh"])
    plt.title("Hourly Electricity Consumption")
    plt.xlabel("Date")
    plt.ylabel("Energy (kWh)")
    plt.tight_layout()
    plt.savefig(IMAGE_DIR / "hourly_consumption.png")
    if SHOW_GRAPHS:
        plt.show()
    plt.close()

    # Graph 2: Energy Usage by Hour
    HourlyData.groupby("Hour")["Energy_kWh"].mean().plot(
        kind="bar", figsize=(10, 5)
    )
    plt.title("Average Energy Usage by Hour")
    plt.xlabel("Hour")
    plt.ylabel("Average Energy (kWh)")
    plt.tight_layout()
    plt.savefig(IMAGE_DIR / "usage_by_hour.png")
    if SHOW_GRAPHS:
        plt.show()
    plt.close()

    # Graph 3: Monthly Energy Consumption
    MonthlyUsage = HourlyData["Energy_kWh"].resample("ME").sum()

    plt.figure(figsize=(12, 5))
    MonthlyUsage.plot(kind="bar")
    plt.title("Monthly Electricity Consumption")
    plt.xlabel("Month")
    plt.ylabel("Energy (kWh)")
    plt.tight_layout()
    plt.savefig(IMAGE_DIR / "monthly_consumption.png")
    if SHOW_GRAPHS:
        plt.show()
    plt.close()

    # Graph 4: Daily Energy Consumption
    DailyUsage = HourlyData["Energy_kWh"].resample("D").sum()

    plt.figure(figsize=(12, 5))
    DailyUsage.plot()
    plt.title("Daily Electricity Consumption")
    plt.xlabel("Date")
    plt.ylabel("Energy (kWh)")
    plt.tight_layout()
    plt.savefig(IMAGE_DIR / "daily_consumption.png")
    if SHOW_GRAPHS:
        plt.show()
    plt.close()

    # Graph 5: Energy Usage by Weekday
    HourlyData.groupby("DayOfWeek")["Energy_kWh"].mean().plot(
        kind="bar", figsize=(10, 5)
    )
    plt.title("Average Energy Usage by Day of Week")
    plt.xlabel("Day (0 = Monday)")
    plt.ylabel("Average Energy (kWh)")
    plt.tight_layout()
    plt.savefig(IMAGE_DIR / "weekday_consumption.png")
    if SHOW_GRAPHS:
        plt.show()
    plt.close()

    # Graph 6: Energy Consumption Distribution
    plt.figure(figsize=(10, 5))
    plt.hist(HourlyData["Energy_kWh"].dropna(), bins=40)
    plt.title("Energy Consumption Distribution")
    plt.xlabel("Energy (kWh)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(IMAGE_DIR / "energy_distribution.png")
    if SHOW_GRAPHS:
        plt.show()
    plt.close()

    print("All visualization graphs created and saved successfully.")

# =====================================================
# STEP 6: MODEL TRAINING AND EVALUATION
# =====================================================

def TrainModels(Data):

    print("\nSTEP 6: MODEL TRAINING")

    FeatureColumns = [

        "Hour",
        "Day",
        "Month",
        "DayOfWeek",
        "DayOfYear",
        "IsWeekend",

        "Hour_Sin",
        "Hour_Cos",

        "Day_Sin",
        "Day_Cos",

        "Month_Sin",
        "Month_Cos",

        "Lag_1",
        "Lag_2",
        "Lag_3",
        "Lag_24",
        "Lag_48",
        "Lag_168",

        "Rolling_Mean_6",
        "Rolling_Mean_24",
        "Rolling_Mean_168",
        "Rolling_Std_24"
    ]

    X = Data[FeatureColumns]

    Y = Data["Energy_kWh"]

    if len(Data) < 100:

        raise ValueError(
            "Not enough records for model training."
        )

    # Chronological train-test split.

    SplitIndex = int(len(Data) * 0.80)

    X_Train = X.iloc[:SplitIndex]

    X_Test = X.iloc[SplitIndex:]

    Y_Train = Y.iloc[:SplitIndex]

    Y_Test = Y.iloc[SplitIndex:]

    print("Training records:", len(X_Train))

    print("Testing records:", len(X_Test))

    # Baseline: predict next hour using previous hour usage.

    BaselinePredictions = X_Test["Lag_1"].to_numpy()

    BaselineMAE = mean_absolute_error(
        Y_Test,
        BaselinePredictions
    )

    BaselineRMSE = np.sqrt(
        mean_squared_error(
            Y_Test,
            BaselinePredictions
        )
    )

    print("\nBASELINE MODEL")

    print("Baseline MAE:", round(BaselineMAE, 4))

    print("Baseline RMSE:", round(BaselineRMSE, 4))

    # Machine learning models

    Models = {

        "Linear Regression": Pipeline([

            (
                "imputer",
                SimpleImputer(strategy="median")
            ),

            (
                "model",
                LinearRegression()
            )

        ]),

        "Random Forest": Pipeline([

            (
                "imputer",
                SimpleImputer(strategy="median")
            ),

            (
                "model",
                RandomForestRegressor(
                    n_estimators=100,
                    max_depth=20,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1
                )
            )

        ]),

        "Hist Gradient Boosting": Pipeline([

            (
                "imputer",
                SimpleImputer(strategy="median")
            ),

            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=150,
                    learning_rate=0.08,
                    max_leaf_nodes=20,
                    l2_regularization=1.0,
                    random_state=42
                )
            )

        ])

    }

    Results = []

    BestModel = None

    BestModelName = None

    BestMAE = float("inf")

    # Time series cross validation

    NumberOfSplits = min(
        5,
        len(X_Train) // 100
    )

    if NumberOfSplits >= 2:

        TimeSplit = TimeSeriesSplit(
            n_splits=NumberOfSplits
        )

        print("\nTIME SERIES CROSS VALIDATION")

        for ModelName, Model in Models.items():

            Scores = cross_val_score(
                Model,
                X_Train,
                Y_Train,
                cv=TimeSplit,
                scoring="neg_mean_absolute_error",
                n_jobs=1
            )

            CV_MAE = (-Scores).mean()

            print(
                ModelName,
                "Average CV MAE:",
                round(CV_MAE, 4)
            )

    # Model training

    for ModelName, Model in Models.items():

        print("\nTraining:", ModelName)

        Model.fit(
            X_Train,
            Y_Train
        )

        Predictions = Model.predict(
            X_Test
        )

        Predictions = np.maximum(
            Predictions,
            0
        )

        MAE = mean_absolute_error(
            Y_Test,
            Predictions
        )

        RMSE = np.sqrt(
            mean_squared_error(
                Y_Test,
                Predictions
            )
        )

        R2 = r2_score(
            Y_Test,
            Predictions
        )

        print("MAE:", round(MAE, 4))

        print("RMSE:", round(RMSE, 4))

        print("R2 Score:", round(R2, 4))

        Results.append({

            "Model": ModelName,

            "MAE": MAE,

            "RMSE": RMSE,

            "R2": R2

        })

        if MAE < BestMAE:

            BestMAE = MAE

            BestModel = Model

            BestModelName = ModelName

    # Model comparison report

    ResultsData = pd.DataFrame(Results)

    ResultsData = ResultsData.sort_values(
        "MAE"
    )

    ResultsData.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False
    )

    # Save baseline results

    BaselineData = pd.DataFrame([{

        "Model": "Previous Hour Baseline",

        "MAE": BaselineMAE,

        "RMSE": BaselineRMSE,

        "R2": r2_score(
            Y_Test,
            BaselinePredictions
        )

    }])

    BaselineData.to_csv(
        OUTPUT_DIR / "baseline_comparison.csv",
        index=False
    )

    # Prediction comparison

    BestPredictions = np.maximum(
        BestModel.predict(X_Test),
        0
    )

    PredictionData = pd.DataFrame({

        "DateTime": Data.index[SplitIndex:],

        "Actual_kWh": Y_Test.to_numpy(),

        "Predicted_kWh": BestPredictions

    })

    PredictionData.to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False
    )

    # Actual vs predicted graph

    GraphData = PredictionData.iloc[:300]

    plt.figure(figsize=(13, 5))

    plt.plot(
        GraphData["DateTime"],
        GraphData["Actual_kWh"],
        label="Actual"
    )

    plt.plot(
        GraphData["DateTime"],
        GraphData["Predicted_kWh"],
        label="Predicted"
    )

    plt.title(
        f"Actual vs Predicted Electricity Usage - {BestModelName}"
    )

    plt.xlabel("Date")

    plt.ylabel("Energy (kWh)")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        IMAGE_DIR / "actual_vs_predicted.png"
    )

    if SHOW_GRAPHS:
        plt.show()

    plt.close()

    # Save trained model

    joblib.dump({

        "model": BestModel,

        "feature_columns": FeatureColumns,

        "model_name": BestModelName,

        "tariff": TARIFF_PER_UNIT

    }, OUTPUT_DIR / "Power_Usage_Model.pkl")

    print("\nBEST MODEL:", BestModelName)

    print("Best Model MAE:", round(BestMAE, 4))

    print("Baseline MAE:", round(BaselineMAE, 4))

    if BestMAE < BaselineMAE:

        print(
            "ML model performed better than the baseline."
        )

    else:

        print(
            "Baseline performed better. Further model improvement is needed."
        )

    print("Model saved successfully.")

    logging.info(
        "Best model selected: %s",
        BestModelName
    )

    return BestModel


# =====================================================
# STEP 7: NEXT-HOUR PREDICTION
# =====================================================

def PredictNextHour(Data):

    print("\nSTEP 7: NEXT-HOUR PREDICTION")

    ModelPath = (
        OUTPUT_DIR / "Power_Usage_Model.pkl"
    )

    if not ModelPath.exists():

        print("Train the model first.")

        return

    RecentData = Data.tail(168)

    if len(RecentData) < 168:

        print("Not enough historical readings.")

        return

    TimeDifference = (
        RecentData.index.to_series().diff()
    )

    if not (
        TimeDifference.iloc[1:]
        == pd.Timedelta(hours=1)
    ).all():

        print(
            "Recent data contains missing hours. Prediction skipped."
        )

        return

    ModelBundle = joblib.load(
        ModelPath
    )

    Model = ModelBundle["model"]

    FeatureColumns = ModelBundle["feature_columns"]

    NextTime = (
        Data.index[-1] + pd.Timedelta(hours=1)
    )

    RecentUsage = Data["Energy_kWh"]

    InputData = {

        "Hour": NextTime.hour,

        "Day": NextTime.day,

        "Month": NextTime.month,

        "DayOfWeek": NextTime.dayofweek,

        "DayOfYear": NextTime.dayofyear,

        "IsWeekend": int(NextTime.dayofweek >= 5),

        "Hour_Sin": np.sin(
            2 * np.pi * NextTime.hour / 24
        ),

        "Hour_Cos": np.cos(
            2 * np.pi * NextTime.hour / 24
        ),

        "Day_Sin": np.sin(
            2 * np.pi * NextTime.dayofweek / 7
        ),

        "Day_Cos": np.cos(
            2 * np.pi * NextTime.dayofweek / 7
        ),

        "Month_Sin": np.sin(
            2 * np.pi * NextTime.month / 12
        ),

        "Month_Cos": np.cos(
            2 * np.pi * NextTime.month / 12
        ),

        "Lag_1": RecentUsage.iloc[-1],

        "Lag_2": RecentUsage.iloc[-2],

        "Lag_3": RecentUsage.iloc[-3],

        "Lag_24": RecentUsage.iloc[-24],

        "Lag_48": RecentUsage.iloc[-48],

        "Lag_168": RecentUsage.iloc[-168],

        "Rolling_Mean_6": RecentUsage.tail(6).mean(),

        "Rolling_Mean_24": RecentUsage.tail(24).mean(),

        "Rolling_Mean_168": RecentUsage.tail(168).mean(),

        "Rolling_Std_24": RecentUsage.tail(24).std()

    }

    PredictionInput = pd.DataFrame(
        [InputData]
    )

    Prediction = max(

        0,

        float(
            Model.predict(
                PredictionInput[FeatureColumns]
            )[0]
        )

    )

    EstimatedCost = (
        Prediction * TARIFF_PER_UNIT
    )

    print("Prediction Time:", NextTime)

    print(
        "Predicted Electricity Usage:",
        round(Prediction, 3),
        "kWh"
    )

    print(
        "Estimated Electricity Cost: Rs.",
        round(EstimatedCost, 2)
    )

    PredictionResult = pd.DataFrame([{

        "Prediction_Time": NextTime,

        "Predicted_Energy_kWh": Prediction,

        "Estimated_Cost_Rs": EstimatedCost

    }])

    PredictionResult.to_csv(
        OUTPUT_DIR / "next_hour_prediction.csv",
        index=False
    )

    print("Prediction saved successfully.")


# =====================================================
# STEP 8: ANOMALY DETECTION
# =====================================================

def DetectAnomalies(Data):

    print("\nSTEP 8: ANOMALY DETECTION")

    AnomalyColumns = [
        "Energy_kWh"
    ]

    AnomalyData = Data[AnomalyColumns].copy()

    Imputer = SimpleImputer(
        strategy="median"
    )

    CleanData = Imputer.fit_transform(
        AnomalyData
    )

    Model = IsolationForest(
        n_estimators=100,
        contamination=0.02,
        random_state=42
    )

    Labels = Model.fit_predict(
        CleanData
    )

    Results = Data.copy()

    Results["Anomaly"] = np.where(
        Labels == -1,
        "Unusual",
        "Normal"
    )

    Results.to_csv(
        OUTPUT_DIR / "anomaly_detection_results.csv"
    )

    joblib.dump({

        "model": Model,

        "imputer": Imputer,

        "feature_columns": AnomalyColumns

    }, OUTPUT_DIR / "Anomaly_Detection_Model.pkl")

    print(
        "Unusual records detected:",
        int(np.sum(Labels == -1))
    )

    NormalData = Results[
        Results["Anomaly"] == "Normal"
    ]

    UnusualData = Results[
        Results["Anomaly"] == "Unusual"
    ]

    plt.figure(figsize=(12, 5))

    plt.scatter(
        NormalData.index,
        NormalData["Energy_kWh"],
        label="Normal",
        alpha=0.4
    )

    plt.scatter(
        UnusualData.index,
        UnusualData["Energy_kWh"],
        label="Unusual",
        alpha=0.8
    )

    plt.title("Electricity Consumption Anomaly Detection")

    plt.xlabel("Date")

    plt.ylabel("Energy (kWh)")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        IMAGE_DIR / "anomaly_detection.png"
    )

    if SHOW_GRAPHS:
        plt.show()

    plt.close()

    print("Anomaly detection completed.")


# =====================================================
# STEP 9: MONTHLY BILL ESTIMATION
# =====================================================

def EstimateBill(Data):

    print("\nSTEP 9: MONTHLY BILL ESTIMATION")

    MonthlyUsage = (
        Data["Energy_kWh"]
        .resample("MS")
        .sum(min_count=1)
    )

    BillData = MonthlyUsage.to_frame(
        name="Estimated_Units_kWh"
    )

    BillData["Estimated_Bill_Rs"] = (
        BillData["Estimated_Units_kWh"]
        * TARIFF_PER_UNIT
    )

    BillData.to_csv(
        OUTPUT_DIR / "monthly_bill_estimates.csv"
    )

    print("\nMonthly Bill Report:")

    print(
        BillData.tail().round(2)
    )

    print(
        "\nIllustrative tariff: Rs.",
        TARIFF_PER_UNIT,
        "per kWh"
    )

    print(
        "This is a flat-rate estimate, not an official electricity bill."
    )

    # Monthly bill graph

    plt.figure(figsize=(12, 5))

    BillData["Estimated_Bill_Rs"].plot(
        marker="o"
    )

    plt.title("Estimated Monthly Electricity Bill")

    plt.xlabel("Month")

    plt.ylabel("Estimated Bill (Rs.)")

    plt.tight_layout()

    plt.savefig(
        IMAGE_DIR / "monthly_bill_estimation.png"
    )

    if SHOW_GRAPHS:
        plt.show()

    plt.close()

    print("Monthly bill report saved.")


# =====================================================
# STEP 10: ENERGY USAGE INSIGHTS
# =====================================================
def ShowInsights(HourlyData):

    print("\nSTEP 10: ENERGY USAGE INSIGHTS")

    HourlyData = HourlyData.copy()

    # Ensure DateTime index
    if not isinstance(HourlyData.index, pd.DatetimeIndex):
        if "DateTime" in HourlyData.columns:
            HourlyData["DateTime"] = pd.to_datetime(
                HourlyData["DateTime"], errors="coerce"
            )
            HourlyData = HourlyData.set_index("DateTime")
        else:
            raise ValueError("DateTime index or column is missing.")

    # Ensure Hour column
    HourlyData["Hour"] = HourlyData.index.hour

    # Check required column
    if "Energy_kWh" not in HourlyData.columns:
        raise ValueError("Energy_kWh column is missing.")

    Energy = HourlyData["Energy_kWh"].dropna()

    if Energy.empty:
        raise ValueError("No valid energy consumption data available.")

    # Tariff
    Tariff = 8.0

    # Overall statistics
    TotalEnergy = Energy.sum()
    AverageEnergy = Energy.mean()
    MaximumEnergy = Energy.max()
    MinimumEnergy = Energy.min()

    # Hourly analysis
    HourlyUsage = HourlyData.groupby("Hour")["Energy_kWh"].mean()

    PeakHour = int(HourlyUsage.idxmax())
    LowestHour = int(HourlyUsage.idxmin())

    # Daily analysis
    DailyUsage = Energy.resample("D").sum()
    AverageDailyUsage = DailyUsage.mean()

    # Monthly analysis
    MonthlyUsage = Energy.resample("ME").sum()

    HighestMonth = MonthlyUsage.idxmax()
    LowestMonth = MonthlyUsage.idxmin()

    # Bill estimation
    TotalCost = TotalEnergy * Tariff

    # Display results
    print("\nELECTRICITY USAGE SUMMARY")
    print("-" * 45)
    print(f"Total Energy Consumption: {TotalEnergy:.2f} kWh")
    print(f"Average Hourly Consumption: {AverageEnergy:.2f} kWh")
    print(f"Maximum Hourly Consumption: {MaximumEnergy:.2f} kWh")
    print(f"Minimum Hourly Consumption: {MinimumEnergy:.2f} kWh")

    print("\nUSAGE PATTERN")
    print("-" * 45)
    print(f"Peak Usage Hour: {PeakHour}:00")
    print(f"Lowest Usage Hour: {LowestHour}:00")
    print(f"Average Daily Consumption: {AverageDailyUsage:.2f} kWh")

    print("\nMONTHLY ANALYSIS")
    print("-" * 45)
    print(f"Highest Consumption Month: {HighestMonth.strftime('%B %Y')}")
    print(f"Lowest Consumption Month: {LowestMonth.strftime('%B %Y')}")

    print("\nELECTRICITY COST ANALYSIS")
    print("-" * 45)
    print(f"Tariff: Rs. {Tariff:.2f} per kWh")
    print(f"Estimated Total Cost: Rs. {TotalCost:.2f}")

    # Save insights
    Insights = pd.DataFrame({
        "Metric": [
            "Total Energy Consumption (kWh)",
            "Average Hourly Consumption (kWh)",
            "Maximum Hourly Consumption (kWh)",
            "Minimum Hourly Consumption (kWh)",
            "Peak Usage Hour",
            "Lowest Usage Hour",
            "Average Daily Consumption (kWh)",
            "Highest Consumption Month",
            "Lowest Consumption Month",
            "Estimated Total Cost (Rs.)"
        ],
        "Value": [
            round(TotalEnergy, 2),
            round(AverageEnergy, 2),
            round(MaximumEnergy, 2),
            round(MinimumEnergy, 2),
            PeakHour,
            LowestHour,
            round(AverageDailyUsage, 2),
            HighestMonth.strftime("%B %Y"),
            LowestMonth.strftime("%B %Y"),
            round(TotalCost, 2)
        ]
    })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    Insights.to_csv(
        OUTPUT_DIR / "energy_usage_insights.csv",
        index=False
    )

    print("\nEnergy usage insights saved successfully.")
    print("STEP 10 COMPLETED SUCCESSFULLY.")


# =====================================================
# MAIN FUNCTION
# =====================================================

def main():

    try:

        print("=" * 65)

        print(
            "SMART ELECTRICITY MANAGEMENT & ANALYTICS SYSTEM"
        )

        print("=" * 65)

        RawData = LoadDataset()

        DataQualityAnalysis(RawData)

        HourlyData = PrepareData(
            RawData
        )

        FeatureData = CreateFeatures(
            HourlyData
        )

        if len(FeatureData) < 100:

            raise ValueError(
                "Not enough records after feature engineering."
            )

        CreateGraphs(
            HourlyData
        )

        TrainModels(
            FeatureData
        )

        PredictNextHour(
            HourlyData
        )

        DetectAnomalies(
            HourlyData
        )

        EstimateBill(
            HourlyData
        )

        ShowInsights(
            HourlyData
        )

        print("\n" + "=" * 65)

        print(
            "PROJECT COMPLETED SUCCESSFULLY!"
        )

        print("=" * 65)

        print("\nCheck the outputs folder for reports and predictions.")

        print("Check the images folder for generated graphs.")

        logging.info(
            "Project completed successfully"
        )

    except Exception as Error:

        logging.exception(
            "Project failed"
        )

        print("\nPROJECT ERROR:", Error)


if __name__ == "__main__":

    main()