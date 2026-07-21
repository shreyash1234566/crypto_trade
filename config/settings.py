"""
Configuration settings for the trading bot.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# =============================================================================
# PATHS
# =============================================================================
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models_saved"

# Create directories if they don't exist
for dir_path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# =============================================================================
# BINANCE API
# =============================================================================
BINANCE_API_KEY = os.getenv("BINANCE_API_KEY", "")
BINANCE_SECRET_KEY = os.getenv("BINANCE_SECRET_KEY", "")
BINANCE_TESTNET = os.getenv("BINANCE_TESTNET", "true").lower() == "true"

# =============================================================================
# TRADING PARAMETERS
# =============================================================================
SYMBOL = "BTC/USDT"
TIMEFRAME_RAW = "1m"       # Raw data timeframe
TIMEFRAME_TRADE = "15m"    # Trading timeframe
LOOKBACK_DAYS = 365        # 1 year of historical data (doubled for better generalization)

# =============================================================================
# MODEL PARAMETERS
# =============================================================================
# Bi-LSTM (Enhanced architecture v2)
SEQUENCE_LENGTH = 60       # 60 candles lookback (15 hours for 15-min)
LSTM_HIDDEN_SIZE = 128     # Hidden units — Bi-LSTM layer 1
LSTM_HIDDEN_SIZE_L2 = 64   # Hidden units — Bi-LSTM layer 2 (decreasing width)
LSTM_NUM_LAYERS = 2        # Number of Bi-LSTM layers
STATE_DIM = 64             # Output state vector dimension
ATTENTION_HEADS = 4        # Multi-head attention heads (+2-4% accuracy)
FOCAL_LOSS_GAMMA = 2.0     # Focal Loss gamma (handles class imbalance)

# =============================================================================
# PPO HYPERPARAMETERS — v2 correct values (ppo_agent_v2.py)
# NOTE: The old Optuna values below were from a FAILED search (best_value=-0.0403)
#       and have been replaced. See ppo_agent_v2.py for full reasoning.
# =============================================================================
PPO_LEARNING_RATE       = 3e-4    # Standard Adam start; decays linearly to 1e-5
PPO_LEARNING_RATE_END   = 1e-5    # Linear decay target
PPO_N_STEPS             = 2048    # Rollout length (was 4096 — too stale)
PPO_BATCH_SIZE          = 64      # Mini-batch (was 128 — too large for 17k dataset)
PPO_N_EPOCHS            = 10      # Gradient passes per rollout (was 3 — threw away 90% of grads)
PPO_GAMMA               = 0.99    # Discount factor (was 0.9795 — close but sub-optimal)
PPO_GAE_LAMBDA          = 0.95    # Standard GAE
PPO_CLIP_RANGE          = 0.2     # Standard PPO clip (was 0.1154 — too tight)
PPO_ENT_COEF            = 0.01    # Entropy bonus start
PPO_VF_COEF             = 0.5     # Value function weight (standard)
PPO_MAX_GRAD_NORM       = 0.5     # Gradient clipping
PPO_NET_ARCH            = "pi=[128,64,32],vf=[128,64,32]"
PPO_ACTIVATION_FN       = "tanh"  # Tanh — better than ReLU for bounded policy logits
PPO_ORTHO_INIT          = True    # Orthogonal init — prevents vanishing gradients

# Entropy schedule: anneal from 0.02 → 0.002 over training
PPO_ENT_COEF_INITIAL    = 0.02
PPO_ENT_COEF_FINAL      = 0.002
PPO_USE_ENT_SCHEDULE    = True
PPO_LR_SCHEDULE         = "linear"

# =============================================================================
# VALIDATION PARAMETERS (Purged Walk-Forward)
# =============================================================================
N_SPLITS = 5               # Number of CV folds
EMBARGO_PCT = 0.01         # 1% purge (~1 hour for 15-min data)
TRAIN_DAYS = 30            # Days per training window
TEST_DAYS = 7              # Days per test window

# =============================================================================
# RISK MANAGEMENT
# =============================================================================
MAX_RISK_PER_TRADE = 0.02  # 2% max risk per trade
MAX_POSITIONS = 1          # Max concurrent positions
VOLATILITY_THRESHOLD = 2.0 # Reject if vol > 2x average
STOP_LOSS_PCT = 0.03       # 3% stop loss

# =============================================================================
# REWARD FUNCTION (Dense Shaping for Better Learning)
# =============================================================================
REWARD_PROFIT = 1.0          # Reward for profitable trade (realized)
REWARD_LOSS = -1.2           # Penalty for losing trade (slight asymmetry)
REWARD_HOLD_WINNING = 0.001  # Small reward for holding winners
REWARD_HOLD_LOSING = -0.005  # Penalty per step holding losing position
REWARD_UNREALIZED_SCALE = 0.1  # Scale for step-by-step unrealized PnL reward
REWARD_FLAT_PENALTY = -1e-4   # Penalty when staying flat (encourages engagement)

# =============================================================================
# FEATURES
# =============================================================================
# Noise handling / feature engineering
PRICE_SMOOTHING_SPAN = 5        # EMA span for denoising raw price series
OUTLIER_Z_THRESHOLD = 4.0       # Rolling z-score clipping threshold
NORMALIZATION_CLIP = 5.0        # Clip normalized features to this range
FEATURE_CORR_THRESHOLD = 0.92   # Drop highly correlated features
RAW_OUTLIER_Z_THRESHOLD = 8.0    # Stronger threshold for raw candle spike filtering
RESAMPLE_SMOOTHING_SPAN = 3      # Lightweight smoothing after resampling
WICK_RATIO_THRESHOLD = 0.12      # Reject candles with excessive wick-to-body noise
NORM_WINDOW = 252                # Rolling z-score normalization window
                                 # 252 candles = ~63 hours of 15-min data
                                 # Prevents look-ahead bias (research recommendation)

FEATURE_COLUMNS = [
    'close', 'volume',
    # Critical tier
    'log_return_norm', 'volatility_norm', 'rsi_norm',
    'macd_hist_norm', 'bb_pct_norm', 'atr_pct_norm',
    'volume_ratio_norm',
    # Multi-scale tier (v3)
    'rsi_7_norm', 'rsi_28_norm', 'roc_5_norm', 'roc_20_norm',
    'vol_regime_norm',
    # High tier
    'obv_roc_norm', 'ema_cross_norm',
    'stoch_k_norm', 'stoch_d_norm',
    'vwap_dev_norm', 'candle_body_norm', 'upper_wick_norm',
    # Existing features
    'price_range_norm', 'volume_change_norm',
    'price_ema_ratio_norm', 'frac_diff_norm',
    # Optional sentiment
    'fear_greed_norm'
]

# =============================================================================
# DEVICE (GPU/CPU)
# =============================================================================
import torch
# Bi-LSTM uses GPU for efficient sequence processing
DEVICE_LSTM = "cuda" if torch.cuda.is_available() else "cpu"
# PPO now prefers GPU when available for faster policy updates
DEVICE_PPO = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device - LSTM: {DEVICE_LSTM}, PPO: {DEVICE_PPO}")

# Legacy compat � required by ppo_agent.py (v1)
PPO_LSTM_HIDDEN_SIZE = 256
PPO_N_LSTM_LAYERS = 1
