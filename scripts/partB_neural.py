import copy
import json
import os
import random
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.report import md_table

warnings.filterwarnings("ignore")
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

TARGET = "cancelled"
COST_FN, COST_FP = 120, 15
MLP_PATH = "models/cancel_mlp.pt"

# ---------- data: same split files, same fitted Stage 2 preprocessing ----------
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
X_tr_df, y_all = train.drop(columns=[TARGET]), train[TARGET].to_numpy()
X_te_df, y_te = test.drop(columns=[TARGET]), test[TARGET].to_numpy()

xgb_pipe = joblib.load("models/cancel_pipeline.joblib")
prep = xgb_pipe[:-1]
X_all = np.asarray(prep.transform(X_tr_df), dtype=np.float32)
X_te = np.asarray(prep.transform(X_te_df), dtype=np.float32)
n_in = X_all.shape[1]
print("preprocessed feature count:", n_in)

idx_fit, idx_val = train_test_split(np.arange(len(y_all)), test_size=0.2, stratify=y_all, random_state=42)
X_fit, y_fit = X_all[idx_fit], y_all[idx_fit].astype(np.float32)
X_val, y_val = X_all[idx_val], y_all[idx_val]
print("fit rows:", len(idx_fit), "| validation rows:", len(idx_val),
      "| validation positives:", int(y_val.sum()))


# ---------- task 17: the model ----------
class MLP(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.fc1 = nn.Linear(n_features, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)
        self.act = nn.ReLU()
        for layer in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")  # He initialisation
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = self.act(self.bn1(self.fc1(x)))   # linear -> batch norm -> ReLU
        x = self.act(self.bn2(self.fc2(x)))
        return self.out(x)                    # output layer: no batch norm, no ReLU


model = MLP(n_in)
print(model)

dims = [n_in, 64, 32, 1]
linear_params = sum(dims[i] * dims[i + 1] + dims[i + 1] for i in range(3))
bn_params = 2 * 64 + 2 * 32
formula_total = linear_params + bn_params
torch_total = sum(p.numel() for p in model.parameters())
print("parameters by formula:", linear_params, "(linear) +", bn_params, "(batch norm) =", formula_total)
print("parameters by sum(p.numel()):", torch_total)
assert formula_total == torch_total, "parameter counts differ"

# ---------- task 18: loss and optimiser ----------
pos_weight = float((y_fit == 0).sum() / (y_fit == 1).sum())
criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
print("positive-class weight:", round(pos_weight, 2))

# ---------- task 19 and 20: training loop, scheduler, early stopping ----------
loader = DataLoader(
    TensorDataset(torch.from_numpy(X_fit), torch.from_numpy(y_fit)),
    batch_size=256, shuffle=True, generator=torch.Generator().manual_seed(SEED),
)


def logits_of(m, X):
    m.eval()
    with torch.no_grad():                      # evaluation without gradient tracking
        return m(torch.from_numpy(X)).squeeze(1).numpy()


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


MAX_EPOCHS, PATIENCE = 60, 8
best_pr, best_epoch, wait, best_state = -1.0, 0, 0, None
history = []
stopped_early_at = None
os.makedirs("models", exist_ok=True)

for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    running = 0.0
    for xb, yb in loader:
        optimizer.zero_grad()                  # 1. zero the gradients
        out = model(xb).squeeze(1)             # 2. forward pass
        loss = criterion(out, yb)              # 3. loss
        loss.backward()                        # 4. backward pass
        optimizer.step()                       # 5. optimiser step
        running += loss.item() * len(xb)
    train_loss = running / len(X_fit)

    val_pr = float(average_precision_score(y_val, sigmoid(logits_of(model, X_val))))
    lr_used = optimizer.param_groups[0]["lr"]
    scheduler.step(val_pr)

    improved = val_pr > best_pr + 1e-5
    if improved:
        best_pr, best_epoch, wait = val_pr, epoch, 0
        best_state = copy.deepcopy(model.state_dict())
        torch.save(best_state, MLP_PATH)
    else:
        wait += 1
    history.append({"epoch": epoch, "train_loss": round(train_loss, 4),
                    "val_pr_auc": round(val_pr, 4), "learning_rate": lr_used,
                    "best_so_far": "yes" if improved else ""})
    print(f"epoch {epoch:2d} | loss {train_loss:.4f} | val PR-AUC {val_pr:.4f} | lr {lr_used:.6f}" + (" *" if improved else ""))
    if wait >= PATIENCE:
        stopped_early_at = epoch
        print("early stopping triggered at epoch", epoch, "| best epoch:", best_epoch)
        break

if stopped_early_at is None:
    print("reached the cap of", MAX_EPOCHS, "epochs | best epoch:", best_epoch)

# ---------- save, reload into a fresh model, assert equal logits ----------
model.load_state_dict(best_state)
logits_best = logits_of(model, X_val)
fresh = MLP(n_in)
fresh.load_state_dict(torch.load(MLP_PATH))
logits_fresh = logits_of(fresh, X_val)
max_diff = float(np.abs(logits_best - logits_fresh).max())
assert max_diff < 1e-6, "reloaded checkpoint differs"
print("checkpoint reload: max abs logit difference on validation =", max_diff, "| assertion passed")
print("checkpoint size (MB):", round(os.path.getsize(MLP_PATH) / 1e6, 4))


# ---------- task 21: comparison with the Stage 2 XGBoost at cost-chosen thresholds ----------
def cost_per_1000(y, pred):
    y = np.asarray(y)
    fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    return (COST_FN * fn + COST_FP * fp) / len(y) * 1000


val_proba = sigmoid(logits_best)
grid = np.round(np.arange(0.05, 0.9501, 0.01), 2)
val_costs = [cost_per_1000(y_val, (val_proba >= t).astype(int)) for t in grid]
mlp_t = float(grid[int(np.argmin(val_costs))])
json.dump({"threshold": mlp_t, "chosen_on": "validation split predictions"},
          open("experiments/cancel_mlp_threshold.json", "w"), indent=1)
print("neural network threshold (chosen on validation, never on test):", mlp_t)

xgb_t = json.load(open("models/cancel_threshold.json"))["threshold"]
rows = []
for name, proba, t in [
    ("XGBoost (Stage 2)", xgb_pipe.predict_proba(X_te_df)[:, 1], xgb_t),
    ("Neural network (Stage 3)", sigmoid(logits_of(model, X_te)), mlp_t),
]:
    pred = (proba >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    rows.append({
        "model": name, "threshold": t,
        "pr_auc": round(float(average_precision_score(y_te, proba)), 4),
        "recall": round(tp / (tp + fn), 4),
        "precision": round(tp / (tp + fp), 4) if (tp + fp) else 0.0,
        "TP": tp, "FP": fp, "FN": fn,
        "cost_per_1000": round(cost_per_1000(y_te, pred), 1),
    })
comparison = pd.DataFrame(rows)
print(comparison.to_string(index=False))
print("reference: flagging nothing costs", round(cost_per_1000(y_te, np.zeros(len(y_te), dtype=int)), 1), "per 1000")

# ---------- report ----------
parts = ["# Part B, Stage 3: neural-network challenger\n"]
parts.append("## 1. Architecture and parameter count\n")
parts.append(f"Input layer: {n_in} preprocessed features (the same fitted Stage 2 preprocessing, converted to dense arrays). "
             "Then Linear(64), BatchNorm, ReLU, Linear(32), BatchNorm, ReLU and one output unit (no batch norm, no ReLU). "
             "All linear layers use He (Kaiming) initialisation.\n")
parts.append(f"Parameters by formula: linear layers {linear_params} plus batch-norm scale and shift {bn_params} = {formula_total}. "
             f"By sum(p.numel()): {torch_total}. The two counts are equal (asserted).\n")
parts.append("## 2. Loss, optimiser and training protocol\n")
parts.append(f"Binary cross-entropy on the logits (BCEWithLogitsLoss) with positive-class weight {pos_weight:.2f}; Adam, initial learning rate 0.001; "
             "mini-batches of 256 with shuffling. Each batch: zero gradients, forward pass, loss, backward pass, optimiser step. "
             "Evaluation runs with gradient tracking disabled. 20 percent of the training set (stratified, seed 42) is held out for validation. "
             "ReduceLROnPlateau halves the rate after 3 epochs without a validation PR-AUC gain; early stopping on validation PR-AUC with patience 8 and a cap of 60 epochs.\n")
parts.append("## 3. Training log\n")
parts.append(md_table(pd.DataFrame(history)) + "\n")
parts.append((f"Early stopping triggered at epoch {stopped_early_at}; " if stopped_early_at else "The 60-epoch cap was reached; ")
             + f"the best epoch was {best_epoch} (validation PR-AUC {best_pr:.4f}).\n")
parts.append("## 4. Checkpoint\n")
parts.append(f"Best weights saved with torch.save(model.state_dict(), 'models/cancel_mlp.pt'), reloaded into a freshly constructed model; "
             f"maximum absolute logit difference on the validation set {max_diff:.2e}; assertion (below 1e-6) passed.\n")
parts.append("## 5. Comparison on the same test set\n")
parts.append(f"Each model uses its own threshold chosen by cost without the test set: XGBoost {xgb_t} from training out-of-fold predictions, "
             f"neural network {mlp_t} from validation predictions.\n")
parts.append(md_table(comparison) + "\n")
if os.path.exists("docs/partB_neural_notes.md"):
    with open("docs/partB_neural_notes.md", "r", encoding="utf-8") as f:
        parts.append("## 6. Recommendation (my own words)\n\n" + f.read() + "\n")
with open("reports/partB_neural_challenger.md", "w", encoding="utf-8") as f:
    f.write("\n".join(parts))
print("wrote reports/partB_neural_challenger.md")