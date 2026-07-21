# fine_tune_recent.py
"""Fine‑tune the PPO model on recent market data.

This script loads the existing checkpoint ``ppo_v3_trained.zip`` (the 950 k checkpoint),
wraps it with the ``RecentCryptoTradingEnvV3`` environment that streams the latest
OHLCV data (fetched via ``fetch_recent_data.py``), and runs a short PPO fine‑tuning
run. The resulting model is saved to ``models_saved/ppo_v3_finetuned_recent.zip``.

Usage example::

    python fine_tune_recent.py \
        --steps 200000 \
        --learning-rate 3e-5 \
        --env-symbol BTC/USDT \
        --save-dir D:/crypto_trade-main/models_saved

The script relies on the existing project layout:
- ``src/models/ppo_agent_v2.py`` defines the PPO policy class.
- ``src/environment/recent_trading_env_v3.py`` provides ``RecentCryptoTradingEnvV3``.
- ``src/utils/fetch_recent_data.py`` contains a helper to download the latest
  OHLCV CSV files.

When run, the script:
1. Loads the recent data (or triggers a download if missing).
2. Instantiates the environment.
3. Loads the checkpoint using ``PPO.load``.
4. Optionally adjusts the learning rate / entropy for fine‑tuning.
5. Trains for the requested number of timesteps.
6. Saves the new checkpoint.
"""

import argparse
import os
from pathlib import Path

import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

import sys

# Ensure the repository root is on PYTHONPATH so imports work when the script is
# invoked from any location inside the workspace.
repo_root = Path(__file__).resolve().parents[2]  # D:/crypto_trade-main
if str(repo_root) not in sys.path:
    sys.path.append(str(repo_root))

# Add external utils path (crypto_trade workspace)
external_utils_path = Path(r'd:/Crypto/crypto_trade/src') / 'utils'
if str(external_utils_path) not in sys.path:
    sys.path.append(str(external_utils_path))

# Import the custom environment and data‑fetcher utilities
from src.environment.recent_trading_env_v3 import RecentCryptoTradingEnvV3
from fetch_recent_data import fetch_ohlcv as fetch_and_save_ohlcv


def parse_args():
    parser = argparse.ArgumentParser(description="Fine‑tune PPO on recent market data")
    parser.add_argument(
        "--steps",
        type=int,
        default=200_000,
        help="Number of environment steps for fine‑tuning."
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-5,
        help="Learning rate for the fine‑tune phase (overrides checkpoint lr)."
    )
    parser.add_argument(
        "--env-symbol",
        type=str,
        default="BTC/USDT",
        help="Symbol to fetch recent OHLCV data for (as recognized by ccxt)."
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=str(repo_root / "models_saved"),
        help="Directory where the new checkpoint will be stored."
    )
    parser.add_argument(
        "--no-checkpoint",
        action="store_true",
        help="Skip loading checkpoint and always create a fresh PPO model.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(repo_root / "models_saved" / "ppo_v3_trained.zip"),
        help="Path to the base checkpoint (the 950k model)."
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Skip downloading fresh data; assume CSV already exists."
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # ---------------------------------------------------------------------
    # 1️⃣ Ensure recent market data is present and build features.
    # ---------------------------------------------------------------------
    data_dir = Path("d:/Crypto/crypto_trade/data/recent")
    raw_csv_path = data_dir / f"{args.env_symbol.replace('/', '_')}_recent.csv"
    if not args.no_download:
        print(f"Fetching recent OHLCV for {args.env_symbol} ...")
        fetch_and_save_ohlcv(
            exchange_name="binance",
            symbol=args.env_symbol,
            timeframe="1h",
            limit=500,
            out_dir=data_dir,
        )
        # After download, locate the most recent raw CSV file.
        pattern = f"market_binance_{args.env_symbol.replace('/', '')}_*.csv"
        recent_files = sorted(data_dir.glob(pattern))
        if not recent_files:
            raise FileNotFoundError(f"No market CSV files found in {data_dir} after download.")
        raw_csv_path = recent_files[-1]
    else:
        if not raw_csv_path.is_file():
            raise FileNotFoundError(f"Recent data CSV not found at {raw_csv_path}. Use --no-download only if the file already exists.")

    # Load raw OHLCV data and build the full feature set.
    import pandas as pd
    from src.data.features_v2 import build_features, PPO_STRATEGY_FEATURES
    raw_df = pd.read_csv(raw_csv_path)
    # Build all features, then keep only the ones required for PPO.
    feature_df = build_features(raw_df)
    # Fill missing values (e.g., due to short series) with zeros to keep rows.
    feature_df = feature_df.fillna(0)
    # Ensure the required PPO strategy columns exist.
    missing = [col for col in PPO_STRATEGY_FEATURES if col not in feature_df.columns]
    if missing:
        raise KeyError(f"Missing required PPO strategy features after building: {missing}")
    # Save the processed feature CSV for the environment.
    processed_csv_path = data_dir / f"{args.env_symbol.replace('/', '_')}_recent_features.csv"
    feature_df.to_csv(processed_csv_path, index=False)
    # Use the processed CSV for the environment.
    csv_path = processed_csv_path

    # ---------------------------------------------------------------------
    # 2️⃣ Create the environment.
    # ---------------------------------------------------------------------
    env = DummyVecEnv([
        lambda: RecentCryptoTradingEnvV3(
            data_path=str(csv_path),
            reward_scale=1.0,
            eval_mode=False,
        )
    ])

    # ---------------------------------------------------------------------
    # 3️⃣ Load the existing checkpoint (optional).
    # ---------------------------------------------------------------------
    model = None
    if not args.no_checkpoint:
        try:
            print(f"Loading base checkpoint from {args.checkpoint} …")
            model = PPO.load(
                args.checkpoint,
                env=env,
                device="auto",
                custom_objects={"observation_space": env.observation_space},
            )
            print("Checkpoint loaded successfully.")
        except Exception as e:
            print(f"Warning: Failed to load checkpoint ({e}). Initializing a new PPO model instead.")
    if model is None:
        # Create a fresh PPO model with the correct architecture
        from src.models.ppo_agent_v2 import create_ppo_agent_v2
        model = create_ppo_agent_v2(env, total_timesteps=args.steps, tensorboard_log=args.save_dir)
        # Adjust learning rate for fine‑tuning
        model.learning_rate = args.learning_rate
        if hasattr(model.policy, "entropy_coef"):
            model.policy.entropy_coef = max(0.0, model.policy.entropy_coef * 0.1)

    # ---------------------------------------------------------------------
    # 4️⃣ Adjust hyper‑parameters for fine‑tuning.
    # ---------------------------------------------------------------------
    # The loaded model retains its original optimiser state. Overwrite the LR
    # to a smaller value to avoid destroying the learned policy.
    model.learning_rate = args.learning_rate
    # Optionally reduce entropy to make the policy more deterministic.
    if hasattr(model.policy, "entropy_coef"):
        model.policy.entropy_coef = max(0.0, model.policy.entropy_coef * 0.1)

    # ---------------------------------------------------------------------
    # 5️⃣ Train / fine‑tune.
    # ---------------------------------------------------------------------
    print(f"Starting fine‑tuning for {args.steps:,} steps …")
    model.learn(total_timesteps=args.steps, reset_num_timesteps=False)

    # ---------------------------------------------------------------------
    # 6️⃣ Save the new checkpoint.
    # ---------------------------------------------------------------------
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    new_checkpoint = save_dir / "ppo_v3_finetuned_recent.zip"
    print(f"Saving fine‑tuned model to {new_checkpoint} …")
    model.save(str(new_checkpoint))
    print("Fine‑tuning complete.")


if __name__ == "__main__":
    main()
