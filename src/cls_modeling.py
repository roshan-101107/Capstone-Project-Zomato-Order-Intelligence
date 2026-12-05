from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.features import build_features
from src.modeling import CATEGORICAL, NUMERIC

TARGET = "cancelled"

APPROACHES = [
    "a_logreg_default",
    "b_logreg_class_weight",
    "c_logreg_smote",
    "d_forest_class_weight",
    "e_xgboost_scale_pos_weight",
]


def make_cls_pipeline(model, freq_counts, linear, sampler=None, numeric=None):
    numeric = numeric if numeric is not None else NUMERIC
    num = SkPipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cat = SkPipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first" if linear else None,
                                 handle_unknown="ignore", sparse_output=False)),
    ])
    prep = ColumnTransformer([("num", num, numeric), ("cat", cat, CATEGORICAL)])
    steps = [
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", prep),
    ]
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(("model", model))
    return Pipeline(steps)


def make_approach(name, freq_counts, y_train):
    spw = float((y_train == 0).sum() / (y_train == 1).sum())
    if name == "a_logreg_default":
        return make_cls_pipeline(LogisticRegression(max_iter=1000), freq_counts, True)
    if name == "b_logreg_class_weight":
        return make_cls_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"), freq_counts, True)
    if name == "c_logreg_smote":
        return make_cls_pipeline(LogisticRegression(max_iter=1000), freq_counts, True,
                                 sampler=SMOTE(random_state=42))
    if name == "d_forest_class_weight":
        return make_cls_pipeline(
            RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced",
                                   n_jobs=-1, random_state=42),
            freq_counts, False)
    if name == "e_xgboost_scale_pos_weight":
        return make_cls_pipeline(
            XGBClassifier(scale_pos_weight=spw, n_estimators=200, max_depth=3, learning_rate=0.05,
                          subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                          random_state=42, n_jobs=-1),
            freq_counts, False)
    raise ValueError(name)