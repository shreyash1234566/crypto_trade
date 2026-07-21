"""
Strategy 2: MACD-ADX Trend Momentum — v2 FIXED
=====================================
Fixes applied vs original:
  BUG 3 FIXED: Original used fast=17, slow=21 (gap of only 4 periods).
               This caused the MACD line to oscillate wildly and generated
               62 trades/year (~$556 in fees alone on a $10k account).
               Fix: switched to standard 12/26/9 params. The "research paper"
               params are suitable for daily/weekly TF, not 1h BTC.

  ADX THRESHOLD RAISED: From 20 → 25. ADX 20 is too low — it passes
               through choppy, directionless markets. ADX 25+ confirms
               a real trend on 1h data.

  MACD HISTOGRAM MAGNITUDE FILTER ADDED: Only enter when MACD histogram
               is above a minimum magnitude threshold (0.5× ATR × 0.001).
               This filters out weak crossovers that are just noise.

  CONTINUATION ENTRY REMOVED: The original had a "trend continuation"
               entry that fired whenever ADX was rising + DI+ > DI-.
               This was the main source of overtrading. Removed — only
               fresh MACD crossovers are valid entries now.

  COOLDOWN ADDED: 18-bar minimum between trades (the original had none,
               which is why it racked up 62 trades).

  DI- EXIT TIGHTENED: The original exited on ANY candle where DI- > DI+.
               Now requires DI- to be at least 2 points above DI+ to avoid
               exiting on tiny fluctuations.

Entry (Long):
  - MACD(12,26,9) just crossed above signal line (fresh crossover only)
  - MACD histogram magnitude > minimum threshold (not a weak cross)
  - ADX >= 25 (confirmed trend, raised from 20)
  - DI+ > DI- (directional bias bullish)
  - Price above EMA55 (intermediate trend)
  - RSI < 68 (not overbought)
  - Price above EMA200 (macro trend — new filter)

Exit:
  - MACD crosses back below signal
  - DI- > DI+ by at least 2 points (directional flip confirmed)
  - RSI > 75
  - Stop: 2.0× ATR
  - TP: 4.0× ATR (raised from 3.5 for better R:R at fewer trades)
"""
import pandas as pd
import numpy as np


class MACDADXStrategy:
    name = "MACD_ADX_Trend"
    description = "MACD(12,26,9)+ADX trend momentum — fixed overtrading, proper params"

    def __init__(self, config: dict = None):
        self.config = config or {}
        self.adx_threshold  = self.config.get('adx_threshold', 25)   # raised from 20
        self.atr_sl_mult    = self.config.get('atr_sl_mult', 2.0)
        self.atr_tp_mult    = self.config.get('atr_tp_mult', 4.0)    # raised from 3.5
        self.rsi_cap        = self.config.get('rsi_cap', 68)          # lowered from 70
        self.di_gap_exit    = self.config.get('di_gap_exit', 2.0)    # new: min DI gap to exit
        self.cooldown_bars  = self.config.get('cooldown_bars', 18)   # new

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # ── Use standard MACD (12, 26, 9) — fixed from noisy 17/21/15 ──
        # Note: features.py computes macd (12,26,9) as 'macd' and 'macd_signal'
        # We use those standard columns instead of the noisy macd_opt columns.
        macd_line   = df['macd']
        macd_sig    = df['macd_signal']
        macd_hist   = df['macd_hist']

        # ── ADX trend strength ────────────────────────────────────────
        trend_strong = df['adx'] >= self.adx_threshold
        di_bull      = df['di_plus'] > df['di_minus']

        # ── Price filters ─────────────────────────────────────────────
        price_above_55  = df['close'] > df['ema55']
        macro_bull      = df['price_above_200'] == 1   # new macro filter
        rsi_ok          = df['rsi'] < self.rsi_cap

        # ── MACD just crossed UP (fresh crossover only) ───────────────
        macd_just_crossed = (
            (macd_line > macd_sig) &
            (macd_line.shift(1) <= macd_sig.shift(1))
        )

        # ── MACD histogram magnitude filter ──────────────────────────
        # Only enter when histogram has meaningful size — filters noise crosses
        hist_magnitude_ok = macd_hist.abs() > (df['atr'] * 0.001).clip(lower=0.5)

        # ── Combined entry ────────────────────────────────────────────
        buy_signal_raw = (
            macd_just_crossed &
            hist_magnitude_ok &
            trend_strong &
            di_bull &
            price_above_55 &
            macro_bull &
            rsi_ok
        )

        # ── Cooldown: minimum bars between entries ────────────────────
        buy_signal = self._apply_cooldown(buy_signal_raw)

        # ── Exit conditions ───────────────────────────────────────────
        # MACD crosses down (transition)
        macd_cross_down = (
            (macd_line < macd_sig) &
            (macd_line.shift(1) >= macd_sig.shift(1))
        )

        # DI flip — require DI- to be meaningfully above DI+ (not just 1 tick)
        di_flip = (df['di_minus'] - df['di_plus']) > self.di_gap_exit

        # RSI overbought
        rsi_ob = df['rsi'] > 75

        sell_signal = macd_cross_down | di_flip | rsi_ob

        # ── Signals ───────────────────────────────────────────────────
        df['signal'] = 0
        df.loc[buy_signal, 'signal']  = 1
        df.loc[sell_signal, 'signal'] = -1

        df['sl'] = df['close'] - self.atr_sl_mult * df['atr']
        df['tp'] = df['close'] + self.atr_tp_mult * df['atr']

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
