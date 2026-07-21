# evaluate_recent.py
"""Run a trained PPO (or BiLSTM) model on the most recent market data and report P/L.

The script:
1. Loads recent OHLCV CSV (same source used by the fine‑tuning script).
2. Instantiates ``RecentCryptoTradingEnvV3`` **in evaluation mode** (no training, deterministic actions).
3. Loads a checkpoint – by default the fine‑tuned model ``ppo_v3_finetuned_recent.zip`` if it exists, otherwise the original ``ppo_v3_trained.zip``.
4. Steps through the entire dataset, accumulating the episode reward which is defined in the environment as the (scaled) profit/loss of each trade.
5. Prints a concise performance summary: total reward, net P/L (in %), number of trades, win‑rate, and a simple equity curve plot (saved as PNG).

Usage example::

    python evaluate_recent.py \
        --env-symbol BTC/USDT \
        --checkpoint D:/crypto_trade-main/models_saved/ppo_v3_finetuned_recent.zip

You can also point it to any other checkpoint with ``--checkpoint``.
"""

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

import sys

# Make repository root importable
repo_root = Path(__file__).resolve().parents[2]  # D:/crypto_trade-main
if str(repo_root) not in sys.path:
    sys.path.append(str(repo_root))

# Add external utils path (crypto_trade workspace)
external_utils_path = Path(r'd:/Crypto/crypto_trade/src') / 'utils'
if str(external_utils_path) not in sys.path:
    sys.path.append(str(external_utils_path))

from src.environment.recent_trading_env_v3 import RecentCryptoTradingEnvV3
from fetch_recent_data import fetch_ohlcv as fetch_and_save_ohlcv



def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a PPO model on recent market data")
    parser.add_argument(
        "--env-symbol",
        type=str,
        default="BTC/USDT",
        help="Symbol to evaluate (used for data fetch).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(repo_root / "models_saved" / "ppo_v3_finetuned_recent.zip"),
        help="Path to the model checkpoint to evaluate.",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Skip data download – assume CSV already exists.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(repo_root / "evaluation"),
        help="Directory where the summary PNG will be saved.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # ------------------------------------------------------------------
    # 1️⃣ Ensure recent OHLCV CSV exists (download if needed)
    # ------------------------------------------------------------------
    data_dir = Path("d:/Crypto/crypto_trade/data/recent")
    csv_path = data_dir / f"{args.env_symbol.replace('/', '_')}_recent.csv"
    print(f"Fetching recent OHLCV for {args.env_symbol} …")
    # Use the fetch_ohlcv utility (aliased as fetch_and_save_ohlcv)
    # We assume Binance as the exchange for simplicity; adjust if needed.
    fetch_and_save_ohlcv(
        exchange_name="binance",
        symbol=args.env_symbol,
        timeframe="1h",
        limit=500,
        out_dir=data_dir,
    )
    # After download, pick the most recent CSV file generated.
    csv_files = list(data_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")
    # Choose the newest file by creation time.
    csv_path = max(csv_files, key=lambda p: p.stat().st_ctime)

    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV not found at {csv_path}. Use --no-download only if file already exists.")

    # ------------------------------------------------------------------
    # 2️⃣ Build the evaluation environment (deterministic actions)
    # ------------------------------------------------------------------
    env = DummyVecEnv(
    [
        lambda: RecentCryptoTradingEnvV3(
            data_path=str(csv_path),
            reward_scale=1.0,
            eval_mode=True,
        )
    ]
)

    # ------------------------------------------------------------------
    # 3️⃣ Load the model checkpoint
    # ------------------------------------------------------------------
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    print(f"Loading model from {checkpoint_path} …")
    model = PPO.load(str(checkpoint_path), env=env, device="auto")

    # ------------------------------------------------------------------
    # 4️⃣ Run the full episode (no training) and collect stats
    # ------------------------------------------------------------------
    obs = env.reset()
    done = False
    total_reward = 0.0
    rewards = []
    trade_profits = []  # many environments return per‑step profit in the info dict; we capture it if present
    step = 0
    while not done:
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)
        total_reward += reward[0]
        rewards.append(total_reward)
        # Many custom trading envs include a 'pnl' field in the info dict – we try to collect it.
        if isinstance(info, dict) and "pnl" in info:
            trade_profits.append(info["pnl"])
        step += 1
        if step % 1000 == 0:
            print(f"Step {step:,}, cumulative reward: {total_reward:.2f}")

    # ------------------------------------------------------------------
    # 5️⃣ Summarise results
    # ------------------------------------------------------------------
    print("\n=== Evaluation Summary ===")
    print(f"Total timesteps evaluated : {step}")
    print(f"Cumulative reward (raw)   : {total_reward:.4f}")

    # Assuming the environment's reward is already scaled to P/L %, we present it directly.
    print(f"Net P/L (approx %)        : {total_reward:.2f}%")

    if trade_profits:
        pnl_array = np.array(trade_profits)
        win_rate = (pnl_array > 0).mean() * 100
        print(f"Number of trades          : {len(pnl_array)}")
        print(f"Win rate                  : {win_rate:.1f}%")
        print(f"Avg. winning trade        : {pnl_array[pnl_array > 0].mean():.2f}")
        print(f"Avg. losing trade         : {pnl_array[pnl_array <= 0].mean():.2f}")

    # ------------------------------------------------------------------
    # 6️⃣ Plot equity curve (cumulative reward over time)
    # ------------------------------------------------------------------
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 4))
    plt.plot(rewards, label="Cumulative Reward")
    plt.title(f"Equity Curve – {args.env_symbol}")
    plt.xlabel("Step")
    plt.ylabel("Cumulative Reward")
    plt.legend()
    plot_path = out_dir / f"equity_{args.env_symbol.replace('/', '_')}.png"
    plt.tight_layout()
    plt.savefig(plot_path)
    print(f"Equity curve saved to {plot_path}")


if __name__ == "__main__":
    main()
