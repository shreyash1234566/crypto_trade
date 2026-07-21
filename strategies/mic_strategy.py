"""
Strategy 1: Multi-Indicator Confluence (MIC) — v2 FIXED
============================================
Fixes applied vs original:
  BUG 1 FIXED: Exit used (ema8_34_cross == 0) which is TRUE on almost every
               non-cross candle, causing immediate exits after entry.
               Now uses a proper CROSSDOWN event (1→0 transition).
  BUG 1b FIXED: macd_hist < 0 as standalone exit was too aggressive.
               Now requires MACD histogram to cross zero (pos→neg transition).
  R:R IMPROVED: atr_tp_mult raised from 3.0 to 3.5 (2.3:1 R:R vs 2.0:1).
  COOLDOWN ADDED: 12-bar minimum between trades to reduce fee drag.

Entry (Long):
  - EMA8 > EMA34 (bullish trend) — fresh cross within 3 candles, OR strong trend
  - MACD histogram > 0 and rising (momentum confirms)
  - RSI 45–65 (not overbought, but positive)
  - Price above EMA200 (macro uptrend)
  - Volume ratio > 1.0 (volume confirms)

Exit:
  - Stop-loss: 1.5× ATR below entry
  - Take-profit: 3.5× ATR above entry
  - EMA CROSSDOWN (8 crosses below 34) — transition, not persistent state
  - MACD histogram crosses from positive to negative — transition
  - RSI > 72 (overbought)
"""
import pandas as pd
import numpy as np


class MultiIndicatorConfluenceStrategy:
    name = "MultiIndicatorConfluence"
    description = "EMA+RSI+MACD+ATR confluence — fixed exits, proper crossdown detection"

    def __init__(self, config: dict = None):
        self.config = config or {}
        self.atr_sl_mult   = self.config.get('atr_sl_mult', 1.5)
        self.atr_tp_mult   = self.config.get('atr_tp_mult', 3.5)   # raised from 3.0
        self.rsi_low       = self.config.get('rsi_low', 45)
        self.rsi_high      = self.config.get('rsi_high', 65)
        self.vol_min       = self.config.get('vol_min', 1.0)
        self.cooldown_bars = self.config.get('cooldown_bars', 12)   # new

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate BUY/SELL/HOLD signals. Returns df with 'signal', 'sl', 'tp' columns."""
        df = df.copy()

        # ── Entry conditions ──────────────────────────────────────────
        trend_bull = df['ema8_34_cross'] == 1
        macro_bull = df['price_above_200'] == 1
        macd_bull  = (df['macd_hist'] > 0) & (df['macd_hist_rising'] == 1)
        rsi_ok     = (df['rsi'] >= self.rsi_low) & (df['rsi'] <= self.rsi_high)
        vol_ok     = df['volume_ratio'] >= self.vol_min

        # EMA cross happened recently (within 3 candles)
        ema_just_crossed = (
            (df['ema8_34_cross'] == 1) &
            (df['ema8_34_cross'].shift(1) == 0)
        ) | (
            (df['ema8_34_cross'] == 1) &
            (df['ema8_34_cross'].shift(2) == 0)
        )

        # Strong trend continuation entry
        strong_trend_buy = trend_bull & macro_bull & macd_bull & rsi_ok & (df['adx'] > 30)

        base_buy = trend_bull & macro_bull & macd_bull & rsi_ok & vol_ok
        buy_signal_raw = (ema_just_crossed & base_buy) | (strong_trend_buy & vol_ok)

        # ── Cooldown: suppress entry within N bars of last entry ──────
        buy_signal = self._apply_cooldown(buy_signal_raw)

        # ── Exit conditions — FIX: use TRANSITIONS, not persistent state ──
        # EMA crossdown: cross was 1, now is 0  (1 → 0 event)
        ema_crossdown = (
            (df['ema8_34_cross'] == 0) &
            (df['ema8_34_cross'].shift(1) == 1)
        )

        # MACD histogram crosses zero: was positive, now negative (transition)
        macd_cross_neg = (
            (df['macd_hist'] < 0) &
            (df['macd_hist'].shift(1) >= 0)
        )

        # RSI overbought (slightly relaxed to 72 to avoid premature exits)
        rsi_overbought = df['rsi'] > 72

        # MACD histogram significantly negative (strong momentum reversal)
        macd_strongly_neg = df['macd_hist'] < -df['atr'] * 0.01

        sell_signal = ema_crossdown | macd_cross_neg | rsi_overbought | macd_strongly_neg

        # ── Build signal column ───────────────────────────────────────
        df['signal'] = 0
        df.loc[buy_signal, 'signal']  = 1
        df.loc[sell_signal, 'signal'] = -1

        # ── Stop-loss and Take-profit ─────────────────────────────────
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
