"""
train_bilstm.py — Train the PyTorch BiLSTM with strategy-aware target.

What makes this different from train_bilstm_refined.py:
  1. PyTorch (not TensorFlow) — produces bilstm_best.pt for Phase 4
  2. 30 rich features (not 5 raw OHLCV) — BiLSTM sees RSI, MACD, EMA crosses
  3. Strategy-aware target: predict WHEN the +7.96% entry setup fires
     target = 1 when (EMA8 crosses EMA21) AND (price > EMA200)
     This teaches the BiLSTM to recognize high-quality entry conditions
     Not lookahead bias — uses only current candle data

Run: python train_bilstm.py
Output: models_saved/bilstm_best.pt
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Train BiLSTM with precision-floor calibration and weight scaling.")
    parser.add_argument("--weight-scale", type=float, default=1.0,
                        help="Scale factor for the positive class weight (default 1.0). Use <1.0 to reduce bias toward positives.")
    parser.add_argument("--precision-floor", type=float, default=0.70,
                        help="Target minimum precision for threshold calibration (default 0.70).")
    return parser.parse_args()

args = parse_args()

# Monkeypatch sys for older Python versions (compatibility with torch._dynamo)
if not hasattr(sys, 'get_int_max_str_digits'):
    def get_int_max_str_digits() -> int: return 4300
    sys.get_int_max_str_digits = get_int_max_str_digits
if not hasattr(sys, 'set_int_max_str_digits'):
    def set_int_max_str_digits(maxdigits: int) -> None: pass
    sys.set_int_max_str_digits = set_int_max_str_digits

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from config.settings import SEQUENCE_LENGTH, MODELS_DIR
from src.models.bilstm import (
    BiLSTMFeatureExtractor, SequenceDataset, train_bilstm, save_model
)
from src.data.features_v2 import build_features, BILSTM_FEATURES

import torch
from torch.utils.data import DataLoader

DATA_PATH  = ROOT / 'btc_usdt_1h.csv'
BATCH_SIZE = 64
EPOCHS     = 100
LR         = 1e-4
PATIENCE   = EPOCHS + 1  # Disable early stopping so all epochs run
TRAIN_FRAC = 0.80


print("\n" + "="*55)
print("  STEP 1 — Load data")
print("="*55)
assert DATA_PATH.exists(), f"ERROR: {DATA_PATH} not found"
raw = pd.read_csv(DATA_PATH)
print(f"  {len(raw):,} rows  (~{len(raw)//24} days)")


print("\n" + "="*55)
print("  STEP 2 — Build 30 strategy features (no pandas_ta)")
print("="*55)
df = build_features(raw)
feat_cols = [c for c in BILSTM_FEATURES if c in df.columns]
print(f"  Using {len(feat_cols)} features")
print(f"  Target: strategy entry signal")
print(f"  Positive rate: {df['target'].mean():.2%}  (entries are rare — correct)")


print("\n" + "="*55)
print("  STEP 3 — Train/val split")
print("="*55)
n      = len(df)
split  = int(n * TRAIN_FRAC)
df_tr  = df.iloc[:split].reset_index(drop=True)
df_val = df.iloc[split:].reset_index(drop=True)
print(f"  Train: {len(df_tr):,}   Val: {len(df_val):,}")

X_tr  = df_tr[feat_cols].values.astype(np.float32)
y_tr  = df_tr['target'].values.astype(np.float32)
X_val = df_val[feat_cols].values.astype(np.float32)
y_val = df_val['target'].values.astype(np.float32)
X_tr  = np.nan_to_num(X_tr,  nan=0.0, posinf=1.0, neginf=-1.0)
X_val = np.nan_to_num(X_val, nan=0.0, posinf=1.0, neginf=-1.0)

train_ds = SequenceDataset(X_tr,  y_tr,  SEQUENCE_LENGTH)
val_ds   = SequenceDataset(X_val, y_val, SEQUENCE_LENGTH)
train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_ds,   BATCH_SIZE, shuffle=False, num_workers=0)
print(f"  Train batches: {len(train_loader)}   Val batches: {len(val_loader)}")


print("\n" + "="*55)
print("  STEP 4 — Build BiLSTM model")
print("="*55)
model    = BiLSTMFeatureExtractor(input_size=len(feat_cols), use_attention=True, dropout=0.35)
n_params = sum(p.numel() for p in model.parameters())
print(f"  Input size:  {len(feat_cols)} features")
print(f"  Output size: 64-dim state vector")
print(f"  Parameters:  {n_params:,}")

# Verify shapes
dummy = torch.randn(4, SEQUENCE_LENGTH, len(feat_cols))
with torch.no_grad():
    s = model(dummy, return_state=True)
    p = model(dummy, return_state=False)
print(f"  State shape: {s.shape}  Pred shape: {p.shape}  [OK]")


print("\n" + "="*55)
print("  STEP 5 — Class weights (rare entry = imbalanced classes)")
print("="*55)
# Strategy entries are rare (~2-5% of candles)
# Weight the positive class heavily so BiLSTM learns to find entries
pos_rate = y_tr.mean()
neg_rate = 1 - pos_rate
w_pos = neg_rate / (2 * pos_rate + 1e-8)    # oversample minority
w_neg = pos_rate / (2 * neg_rate + 1e-8)
# Apply user-scaled positive class weight
w_pos = w_pos * args.weight_scale
class_weights = torch.FloatTensor([w_neg, w_pos])
print(f"  Entry rate: {pos_rate:.2%}  Weight pos: {w_pos:.2f} (scaled by {args.weight_scale:.1f})  Weight neg: {w_neg:.2f}")


print("\n" + "="*55)
print(f"  STEP 6 — Train (max {EPOCHS} epochs, patience={PATIENCE})")
print("="*55)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

history = train_bilstm(
    model          = model,
    train_loader   = train_loader,
    val_loader     = val_loader,
    epochs         = EPOCHS,
    learning_rate  = LR,
    patience       = PATIENCE,
    class_weights  = class_weights,
    use_focal_loss = True,     # Focal Loss handles imbalance better than weighted BCE
    focal_gamma    = 2.0,      # Focus on hard examples
    label_smoothing= 0.0,
    use_mixup      = False,
    mixup_alpha    = 0.2,
    weight_scale   = args.weight_scale,
    precision_floor= args.precision_floor,
)

print("\n" + "="*55)
print("  STEP 7 — Verify saved file")
print("="*55)
best_pt = MODELS_DIR / 'bilstm_best.pt'
assert best_pt.exists(), f"ERROR: {best_pt} not created"
import os
print(f"  ✓ models_saved/bilstm_best.pt  ({os.path.getsize(best_pt)//1024} KB)")
print(f"  Best val accuracy: {max(history['val_acc']):.4f}")

# Show calibration results
if 'calibrated_threshold' in history:
    print(f"\n" + "="*55)
    print(f"  CALIBRATION RESULTS")
    print(f"="*55)
    print(f"  Decision threshold : {history['calibrated_threshold']:.4f}")
    print(f"  Precision          : {history['calibrated_precision']:.4f}")
    print(f"  Recall             : {history['calibrated_recall']:.4f}")
    print(f"  Precision floor    : {args.precision_floor:.2f}")
    met = history['calibrated_precision'] >= args.precision_floor
    print(f"  Floor met?         : {'✅ YES' if met else '⚠️  NO'}")

print(f"\n  Done. Now run: python train_v2.py")
print(f"\nTo reduce bias toward positive class (fewer false positives), try:")
print(f"  --weight-scale 0.5   --precision-floor 0.70")
print(f"  --weight-scale 0.25  --precision-floor 0.80")
