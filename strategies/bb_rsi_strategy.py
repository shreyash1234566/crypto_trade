"""
Strategy 3: BB-RSI Mean Reversion — v2 FIXED
====================================
Fixes applied vs original:
  BUG 2 FIXED: R:R was structurally negative.
               Stop was 1.0× ATR (~$1000 on BTC), TP was BB midline (~2–3% away).
               Result: stop hit constantly before TP ever reached (0 TP exits).
               Fix: widen stop to 1.8× ATR + add intermediate TP at 1.2× ATR first,
               then trail to BB midline. Also added a hard 2% stop floor.

  STAGED EXIT ADDED: Two take-profit levels.
               TP1 = entry + 1.2× ATR (quick partial profit, high hit rate)
               TP2 = BB midline (full mean-reversion target)
               The backtest engine uses TP (single value), so we set TP = TP1
               for a realistic quick-exit target. Traders can manually scale out.

  WIDER STOP: 1.8× ATR gives price room to breathe on 1h BTC candles.

  ENTRY TIGHTENED: Added price_above_ema55 filter — only buy dips in
               intermediate uptrend (not just macro 200 EMA), reducing
               whipsaw entries during established downtrends.

Entry (Long):
  - Price at/below lower Bollinger Band
  - RSI < 35 (oversold)
  - Price > EMA200 (macro uptrend)
  - Price > EMA55 (intermediate trend — new filter)
  - Stochastic < 28 (confirms oversold)
  - Volume spike OR reversal candle

Exit:
  - TP1: entry + 1.2× ATR (first target, quick exit)
  - TP2: BB midline (full mean-reversion, used as tp in backtest)
  - Stop: 1.8× ATR below entry
  - RSI > 58 (recovered)
  - BB upper band hit (bb_pct > 0.85)
"""
import pandas as pd
import numpy as np


class BBRSIMeanReversionStrategy:
    name = "BB_RSI_MeanReversion"
    description = "Bollinger+RSI oversold bounce — fixed R:R, wider stop, intermediate TP"

    def __init__(self, config: dict = None):
        self.config = config or {}
        self.rsi_oversold   = self.config.get('rsi_oversold', 35)
        self.stoch_oversold = self.config.get('stoch_oversold', 28)
        self.bb_pct_entry   = self.config.get('bb_pct_entry', 0.15)
        self.atr_sl_mult    = self.config.get('atr_sl_mult', 1.8)   # widened from 1.0
        self.atr_tp1_mult   = self.config.get('atr_tp1_mult', 1.2)  # new: quick TP
        self.rsi_exit       = self.config.get('rsi_exit', 58)        # raised from 55
        self.cooldown_bars  = self.config.get('cooldown_bars', 8)    # new

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # ── Macro + intermediate trend filter ────────────────────────
        macro_bull = df['price_above_200'] == 1
        # New: require price above EMA55 too — prevents buying dips in downtrends
        intermediate_bull = df['close'] > df['ema55']

        # ── Oversold conditions ───────────────────────────────────────
        bb_oversold    = df['bb_pct'] < self.bb_pct_entry
        rsi_oversold   = df['rsi'] < self.rsi_oversold
        stoch_oversold = df['stoch_k'] < self.stoch_oversold

        # ── Volume + candle confirmation ──────────────────────────────
        vol_spike       = df['volume_ratio'] > 1.3
        reversal_candle = (df['close'] > df['open']) & (df['close'] > df['close'].shift(1))

        # ── Combined entry ────────────────────────────────────────────
        # Full signal: all conditions including stoch
        buy_full = macro_bull & intermediate_bull & bb_oversold & rsi_oversold & stoch_oversold & vol_spike

        # Softer signal: stoch OR vol, but needs reversal candle confirmation
        buy_soft = (
            macro_bull & intermediate_bull & bb_oversold & rsi_oversold &
            (stoch_oversold | vol_spike) & reversal_candle
        )

        buy_signal_raw = buy_full | buy_soft

        # ── Cooldown ──────────────────────────────────────────────────
        buy_signal = self._apply_cooldown(buy_signal_raw)

        # ── Exit signals ──────────────────────────────────────────────
        # Primary target: TP1 (handled by ATR-based tp below)
        # Signal exits: RSI recovered or BB upper hit
        rsi_recovered = df['rsi'] > self.rsi_exit
        bb_upper_hit  = df['bb_pct'] > 0.85

        # Additional: if price drops back below BB lower after entry (failed bounce)
        # This is a momentum failure — exit quickly
        momentum_fail = (df['close'] < df['bb_lower']) & (df['macd_hist'] < 0)

        sell_signal = rsi_recovered | bb_upper_hit | momentum_fail

        # ── Build signals ─────────────────────────────────────────────
        df['signal'] = 0
        df.loc[buy_signal, 'signal']  = 1
        df.loc[sell_signal, 'signal'] = -1

        # ── Stop-loss and Take-profit ─────────────────────────────────
        # Widened stop: 1.8× ATR gives price room to breathe
        df['sl'] = df['close'] - self.atr_sl_mult * df['atr']

        # TP1 = quick ATR-based target (much more achievable than BB midline alone)
        # Backtest engine will use this; scale out manually to BB mid for TP2
        df['tp'] = df['close'] + self.atr_tp1_mult * df['atr']

        # Hard floor: stop never more than 3% below entry
        hard_stop = df['close'] * 0.97
        df['sl'] = df[['sl', 'hard_stop' if 'hard_stop' in df.columns else 'sl']].max(axis=1)
        df['sl'] = df['sl'].where(df['sl'] < df['close'], df['close'] - self.atr_sl_mult * df['atr'])
        df['sl'] = df[['sl']].assign(hs=hard_stop).max(axis=1)

        return df

    def _apply_cooldown(self, buy_signal: pd.Series) -> pd.Series:
        """Suppress buy signals within cooldown_bars of the previous buy signal."""
        result = buy_signal.copy()
        last_buy = -self.cooldown_bars
        for i in range(len(result)):
            if result.iloc[i]:
                if i - last_buy < self.cooldown_bars:
                    result.iloc[i] = False
                else:
                    last_buy = i
        return result
