
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from aif360.datasets import BinaryLabelDataset
from aif360.metrics import ClassificationMetric
from aif360.algorithms.preprocessing import Reweighing, DisparateImpactRemover

RANDOM_STATE = 42
TARGET = "target"


# -----------------------------
# Load Data
# -----------------------------
def load_data(path):
    df = pd.read_csv(path)
    df = df.dropna()
    df = df.astype("category")
    return df


# -----------------------------
# Convert to AIF360 format
# -----------------------------
def to_aif360(df, protected_attribute):
    return BinaryLabelDataset(
        favorable_label=1,
        unfavorable_label=0,
        df=df,
        label_names=[TARGET],
        protected_attribute_names=[protected_attribute],
    )


# -----------------------------
# Train Model
# -----------------------------
def train_model(train, test):
    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET].astype(int)

    X_test = test.drop(columns=[TARGET])
    y_test = test[TARGET].astype(int)

    model = RandomForestClassifier(max_depth=5, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')

    return y_pred, acc, f1


# -----------------------------
# Fairness Metrics
# -----------------------------
def compute_fairness(test, predictions, protected_attribute):
    pred_df = test.copy()
    pred_df[TARGET] = predictions

    dataset_true = to_aif360(test, protected_attribute)
    dataset_pred = to_aif360(pred_df, protected_attribute)

    metric = ClassificationMetric(
        dataset_true,
        dataset_pred,
        unprivileged_groups=[{protected_attribute: 0}],
        privileged_groups=[{protected_attribute: 1}],
    )

    return {
        "Statistical Parity Difference": metric.statistical_parity_difference(),
        "Equal Opportunity Difference": metric.equal_opportunity_difference(),
        "Average Odds Difference": metric.average_odds_difference(),
        "Disparate Impact": metric.disparate_impact(),
        "Theil Index": metric.theil_index(),
    }


# -----------------------------
# Bias Mitigation
# -----------------------------
def apply_reweighing(train, protected_attribute):
    dataset = to_aif360(train, protected_attribute)

    RW = Reweighing(
        unprivileged_groups=[{protected_attribute: 0}],
        privileged_groups=[{protected_attribute: 1}],
    )

    transformed = RW.fit_transform(dataset)
    return transformed.convert_to_dataframe()[0]


def apply_disparate_impact(train, protected_attribute):
    dataset = to_aif360(train, protected_attribute)

    di = DisparateImpactRemover(
        repair_level=1.0,
        sensitive_attribute=protected_attribute,
    )

    transformed = di.fit_transform(dataset)
    return transformed.convert_to_dataframe()[0]
