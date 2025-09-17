import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, classification_report
import numpy as np
from preprocess import *
from model import *

def get_data(file: str, time_col: str, label_col: str, seq_len: int, batch_size: int):
    df = pd.read_csv(file)

    df_train, df_val, df_test, feature_cols = train_test_split_scale(df, time_col)

    pack_tr = build_sequences_single(df_train, time_col, feature_cols, label_col, seq_len)
    pack_va = build_sequences_single(df_val,   time_col, feature_cols, label_col, seq_len)
    pack_te = build_sequences_single(df_test,  time_col, feature_cols, label_col, seq_len)

    dl_train, dl_val, dl_test = build_dataset(pack_tr, pack_va, pack_te, batch_size)

    return dl_train, dl_val, dl_test, feature_cols

### TRAIN AND VALIDATION ###

@torch.no_grad()
def evaluate(model, dl, criterion, device):
    model.eval()
    total_loss, all_logits, all_y = 0.0, [], []

    for X, mask, y in dl:
        X, mask, y = X.to(device), mask.to(device), y.to(device)
        logits, _ = model(X, mask)
        loss = criterion(logits, y)
        total_loss += loss.item() * X.size(0)
        all_logits.append(logits.sigmoid().cpu()); all_y.append(y.cpu())
    
    y_true = torch.cat(all_y).numpy()
    y_prob = torch.cat(all_logits).numpy()
    ap = average_precision_score(y_true, y_prob)    # PR-AUC
    
    return ap, total_loss / len(dl.dataset)


def train_model(train_data, val_data, epochs: int, learn_rate: float, feature_cols: List):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AttnFirstLSTM(in_dim=len(feature_cols), hidden=128, num_layers=2, dropout=0.3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learn_rate, weight_decay=1e-4)

    # Handle heavy imbalance: pos_weight = Nneg/Npos
    pos_frac = max(1e-6, train_data.dataset.y.mean().item())
    pos_weight = torch.tensor([(1.0 - pos_frac) / pos_frac], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    set_seed(42)

    best_ap = -1.0
    for ep in range(1, epochs+1):
        model.train()
        total_loss = 0.0
        for X, mask, y in train_data:
            X, mask, y = X.to(device), mask.to(device), y.to(device)
            logits, _ = model(X, mask)
            loss = criterion(logits, y)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total_loss += loss.item() * X.size(0)

        val_ap, val_loss = evaluate(model, val_data, criterion, device)
        print(f"Epoch {ep:02d} | train_loss={total_loss/len(train_data):.4f} "
              f"| val_loss={val_loss:.4f} | PR-AUC={val_ap:.4f}")

        if val_ap > best_ap:
            best_ap = val_ap
            torch.save(model.state_dict(), "best_lstm_attn.pt")
    print("Best Val PR-AUC:", best_ap)

    return model

### TEST ###
@torch.no_grad()
def predict_scores(model, dl):
    device = next(model.parameters()).device
    model.eval()
    probs, ys = [], []
    
    for X, mask, y in dl:
        X, mask = X.to(device), mask.to(device)
        logits, _ = model(X, mask)
        probs.append(torch.sigmoid(logits).cpu())
        ys.append(y)
    
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()


if __name__ == "__main__":
    CSV_PATH   = "creditcard.csv"
    TIME_COL   = "Time"
    LABEL_COL  = "Class"
    SEQ_LEN    = 100                    # look-back window
    BATCH_SIZE = 256

    dl_train, dl_val, dl_test, feature_cols = get_data(CSV_PATH, TIME_COL, LABEL_COL, SEQ_LEN, BATCH_SIZE)

    EPOCHS = 20
    LEARN_RATE = 1e-3

    model = train_model(dl_train, dl_val, EPOCHS, LEARN_RATE, feature_cols)

    # load best weights (optional if training already returned the best)
    model.load_state_dict(torch.load("best_lstm_attn.pt", map_location="cpu"))
    scores, y_true = predict_scores(model, dl_test)

    print("Test PR-AUC:", average_precision_score(y_true, scores))

    precision, recall, thresh = precision_recall_curve(y_true, scores)

    f2_scores = [(1 + 2**2) * (p * r) / (2**2 * p + r + 1e-9) for p, r in zip(precision, recall)]
    best_thresh = thresh[np.argmax(f2_scores)] if f2_scores else 0

    y_pred = (scores >= best_thresh).astype(int)       

    TP = np.sum((y_pred == 1) & (y_true == 1))
    FN = np.sum((y_pred == 0) & (y_true == 1))
    FP = np.sum((y_pred == 1) & (y_true == 0))

    precision = TP / (TP + FP + 1e-9)
    recall = TP / (TP + FN + 1e-9)
    f1 = 2 * TP / (2 * TP + FP + FN + 1e-9)
    f2 = (1 + 2**2) * (precision * recall) / (2**2 * precision + recall + 1e-9)

    print(f"TP: {TP}, TN: {np.sum((y_pred == 0) & (y_true == 0))}, FP: {FP}, FN: {FN}, Total Pos: {np.sum(y_true==1)}, Total Neg: {np.sum(y_true==0)}")
    print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}, F2: {f2:.4f}")
