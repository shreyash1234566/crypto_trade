import pandas as pd
import os
from src.environment.trading_env_v3 import CryptoTradingEnvV3
from src.data.features_v2 import PPO_STRATEGY_FEATURES

class RecentCryptoTradingEnvV3(CryptoTradingEnvV3):
    """Environment that loads a fresh market snapshot for paper‑trading.

    Parameters
    ----------
    data_path: str
        Absolute path to a CSV file containing OHLCV data. The CSV must have
        columns: `timestamp`, `open`, `high`, `low`, `close`, `volume`.
    reward_scale: float, default 1.0
        Scaling factor for the environment's reward.
    eval_mode: bool, default False
        If True, the environment runs in deterministic evaluation mode.
    **kwargs: any
        Additional arguments passed to the base ``CryptoTradingEnvV3`` class.
    """
    def __init__(self, data_path: str, reward_scale: float = 1.0, eval_mode: bool = False, **kwargs):
        if not os.path.isfile(data_path):
            raise FileNotFoundError(f"Market data file not found: {data_path}")
        df = pd.read_csv(data_path)
        df = df.sort_values('timestamp').reset_index(drop=True)
        # Store custom attributes
        self.reward_scale = reward_scale
        self.eval_mode = eval_mode
        # Initialise the parent environment with feature columns and any extra kwargs
        super().__init__(df=df, feature_cols=PPO_STRATEGY_FEATURES, **kwargs)

    def reset(self, *args, **kwargs):
        # Reset the base environment and then re‑initialise the internal index
        self.current_index = 0
        return super().reset(*args, **kwargs)

    def load_new_data(self, new_path: str):
        """Replace the existing market data with a newer CSV file.
        Useful for daily automated fine‑tuning.
        """
        if not os.path.isfile(new_path):
            raise FileNotFoundError(f"New market data not found: {new_path}")
        df = pd.read_csv(new_path).sort_values('timestamp').reset_index(drop=True)
        self.market_data = df
        self.current_index = 0
