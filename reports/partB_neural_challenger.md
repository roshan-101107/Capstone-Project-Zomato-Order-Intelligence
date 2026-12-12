# Part B, Stage 3: neural-network challenger

## 1. Architecture and parameter count

Input layer: 35 preprocessed features (the same fitted Stage 2 preprocessing, converted to dense arrays). Then Linear(64), BatchNorm, ReLU, Linear(32), BatchNorm, ReLU and one output unit (no batch norm, no ReLU). All linear layers use He (Kaiming) initialisation.

Parameters by formula: linear layers 4417 plus batch-norm scale and shift 192 = 4609. By sum(p.numel()): 4609. The two counts are equal (asserted).

## 2. Loss, optimiser and training protocol

Binary cross-entropy on the logits (BCEWithLogitsLoss) with positive-class weight 14.28; Adam, initial learning rate 0.001; mini-batches of 256 with shuffling. Each batch: zero gradients, forward pass, loss, backward pass, optimiser step. Evaluation runs with gradient tracking disabled. 20 percent of the training set (stratified, seed 42) is held out for validation. ReduceLROnPlateau halves the rate after 3 epochs without a validation PR-AUC gain; early stopping on validation PR-AUC with patience 8 and a cap of 60 epochs.

## 3. Training log

| epoch | train_loss | val_pr_auc | learning_rate | best_so_far |
|---|---|---|---|---|
| 1 | 1.2551 | 0.183 | 0.001 | yes |
| 2 | 1.1346 | 0.2244 | 0.001 | yes |
| 3 | 1.081 | 0.2379 | 0.001 | yes |
| 4 | 1.049 | 0.245 | 0.001 | yes |
| 5 | 1.0153 | 0.2482 | 0.001 | yes |
| 6 | 0.999 | 0.2575 | 0.001 | yes |
| 7 | 0.9727 | 0.2543 | 0.001 |  |
| 8 | 0.9507 | 0.2509 | 0.001 |  |
| 9 | 0.9359 | 0.2613 | 0.001 | yes |
| 10 | 0.92 | 0.2606 | 0.001 |  |
| 11 | 0.9079 | 0.2582 | 0.001 |  |
| 12 | 0.8913 | 0.2561 | 0.001 |  |
| 13 | 0.8766 | 0.257 | 0.001 |  |
| 14 | 0.8585 | 0.2539 | 0.0005 |  |
| 15 | 0.8496 | 0.2535 | 0.0005 |  |
| 16 | 0.8445 | 0.2537 | 0.0005 |  |
| 17 | 0.8327 | 0.2533 | 0.0005 |  |

Early stopping triggered at epoch 17; the best epoch was 9 (validation PR-AUC 0.2613).

## 4. Checkpoint

Best weights saved with torch.save(model.state_dict(), 'models/cancel_mlp.pt'), reloaded into a freshly constructed model; maximum absolute logit difference on the validation set 0.00e+00; assertion (below 1e-6) passed.

## 5. Comparison on the same test set

Each model uses its own threshold chosen by cost without the test set: XGBoost 0.58 from training out-of-fold predictions, neural network 0.64 from validation predictions.

| model | threshold | pr_auc | recall | precision | TP | FP | FN | cost_per_1000 |
|---|---|---|---|---|---|---|---|---|
| XGBoost (Stage 2) | 0.58 | 0.3477 | 0.5987 | 0.2122 | 94 | 349 | 63 | 5349.1 |
| Neural network (Stage 3) | 0.64 | 0.2593 | 0.4841 | 0.2331 | 76 | 250 | 81 | 5631.3 |

## 6. Recommendation (my own words)

I recommend serving the XGBoost model. On the same test set it has a higher PR-AUC (0.3477 against 0.2593) and finds more cancellations (recall 0.5987 against 0.4841). It is also cheaper to operate: 5,349.1 INR per 1,000 orders against 5,631.3 for the neural network, whereas flagging nothing would cost 7,876.3. The network has slightly higher precision, but it misses more cancellations, which are the expensive mistakes. XGBoost is easier to explain, since I could show SHAP contributions for individual orders, and it is also lighter to serve, because the network would add PyTorch to the API. I also tried a smaller learning rate with weight decay and cosine annealing, and neither improved validation PR-AUC, so the extra tuning was not worth it.
