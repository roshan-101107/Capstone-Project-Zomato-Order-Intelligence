import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.modeling import make_pipeline, NUMERIC, CATEGORICAL

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_train = train["delivery_time_min"]
y_test = test["delivery_time_min"]

# ---------- baseline ----------
baseline_value = y_train.mean()
baseline_rmse = float(np.sqrt(np.mean((y_test - baseline_value) ** 2)))
target_rmse = 0.7 * baseline_rmse
print("baseline prediction (training mean):", round(baseline_value, 3))
print("baseline test RMSE:", round(baseline_rmse, 3))
print("target: final test RMSE must be at most", round(target_rmse, 3))

# ---------- linear-family pipeline and rank check ----------
freq_counts = train["restaurant_id"].value_counts().to_dict()
pipe = make_pipeline(LinearRegression(), freq_counts, linear=True)
pipe.fit(train, y_train)

X = pipe[:-1].transform(train)
rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(X)), X]))
print("numeric columns:", len(NUMERIC), "| categorical columns:", len(CATEGORICAL))
print("design matrix columns:", X.shape[1])
print("rank with intercept:", rank, "| columns with intercept:", X.shape[1] + 1)