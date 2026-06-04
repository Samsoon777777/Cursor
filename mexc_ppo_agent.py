"""
Crypto Reinforcement Learning Trading Agent (MEXC BTC/USDT)
Runs end-to-end on CPU (e.g., Google Colab).
"""

# --- CELL 1: Install Dependencies ---
# !pip install gymnasium==1.3.0 stable-baselines3==2.9.0a2 ccxt ta pandas matplotlib scikit-learn

import ccxt
import pandas as pd
import numpy as np
import ta
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit

# --- CELL 2: Data Acquisition & Feature Engineering ---
def fetch_mexc_data(symbol='BTC/USDT:USDT', timeframe='1h', limit=2000):
    """
    Fetch OHLCV data from MEXC using ccxt.
    Requirement: symbol: BTC/USDT:USDT, timeframe: 1h, limit: 2000
    """
    exchange = ccxt.mexc()
    print(f"Fetching {limit} candles for {symbol} on {timeframe} timeframe...")
    ohlcv = exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
    df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    return df

def engineer_features(df):
    """
    Engineer the required 9 features:
    RSI, MACD, EMA20, EMA50, ATR, volume ratio, 1h return, 4h return, Bollinger %B
    """
    df = df.copy()
    # RSI
    df['rsi'] = ta.momentum.rsi(df['close'], window=14)
    # MACD (using diff as a single feature)
    macd = ta.trend.MACD(df['close'])
    df['macd_diff'] = macd.macd_diff()
    # EMA20 and EMA50
    df['ema20'] = ta.trend.ema_indicator(df['close'], window=20)
    df['ema50'] = ta.trend.ema_indicator(df['close'], window=50)
    # ATR
    df['atr'] = ta.volatility.average_true_range(df['high'], df['low'], df['close'], window=14)
    # Volume Ratio (Current Volume / 20-period Average Volume)
    df['vol_ratio'] = df['volume'] / df['volume'].rolling(window=20).mean()
    # 1h and 4h returns
    df['ret1h'] = df['close'].pct_change(1)
    df['ret4h'] = df['close'].pct_change(4)
    # Bollinger %B
    bb = ta.volatility.BollingerBands(df['close'], window=20, window_dev=2)
    df['bb_pct'] = (df['close'] - bb.bollinger_lband()) / (bb.bollinger_hband() - bb.bollinger_lband())

    # Drop rows with NaN values created by indicators
    return df.dropna().reset_index(drop=True)

# --- CELL 3: Custom Gymnasium Environment ---
class CryptoTradingEnv(gym.Env):
    """
    Custom Gymnasium environment for Crypto Trading.
    Actions: 0=HOLD, 1=LONG, 2=SHORT
    Leverage: 5x, Fee: 0.05%, Training Mode: Random Reset
    """
    def __init__(self, df, leverage=5, fee=0.0005, slippage=0.0001, stop_loss=0.02, training_mode=True):
        super(CryptoTradingEnv, self).__init__()
        self.df = df.reset_index(drop=True)
        self.leverage = leverage
        self.fee = fee
        self.slippage = slippage
        self.stop_loss = stop_loss
        self.training_mode = training_mode

        # Discrete(3): 0: HOLD, 1: LONG, 2: SHORT
        self.action_space = spaces.Discrete(3)
        # Features: RSI, MACD_diff, EMA20_rel, EMA50_rel, ATR_rel, vol_ratio, ret1h, ret4h, bb_pct
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(9,), dtype=np.float32)

        self.reset()

    def _get_observation(self):
        row = self.df.iloc[self.current_step]
        # Normalize and prepare observation vector
        obs = np.array([
            row['rsi'] / 100.0,
            row['macd_diff'] / row['close'],
            (row['ema20'] - row['close']) / row['close'],
            (row['ema50'] - row['close']) / row['close'],
            row['atr'] / row['close'],
            row['vol_ratio'],
            row['ret1h'],
            row['ret4h'],
            row['bb_pct']
        ], dtype=np.float32)
        return obs

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.training_mode:
            self.current_step = np.random.randint(0, int(len(self.df) * 0.8))
        else:
            self.current_step = 0

        self.equity = 1000.0
        self.position = 0 # 0: None, 1: Long, -1: Short
        self.entry_price = 0
        self.done = False
        return self._get_observation(), {}

    def step(self, action):
        if self.done:
            return self._get_observation(), 0, True, False, {}

        prev_equity = self.equity
        current_price = self.df.iloc[self.current_step]['close']

        # 0: HOLD, 1: LONG, 2: SHORT
        target_position = 1 if action == 1 else (-1 if action == 2 else 0)

        # 1. Handle Position Switching and Trading Costs
        if target_position != self.position:
            # Cost of closing previous position
            if self.position != 0:
                self.equity -= self.equity * (self.fee + self.slippage)
            # Cost of opening new position
            if target_position != 0:
                self.equity -= self.equity * (self.fee + self.slippage)

            self.position = target_position
            self.entry_price = current_price

        # 2. Advance to Next Time Step
        self.current_step += 1
        if self.current_step >= len(self.df) - 1:
            self.done = True
            next_price = current_price
        else:
            next_price = self.df.iloc[self.current_step]['close']

        # 3. Apply Market Movement to Equity
        if self.position != 0:
            price_return = (next_price - current_price) / current_price
            step_return = price_return * self.leverage * self.position
            self.equity += self.equity * step_return

            # 4. Enforce Stop Loss
            if self.position == 1 and (next_price / self.entry_price - 1) <= -self.stop_loss:
                self.done = True
            elif self.position == -1 and (1 - next_price / self.entry_price) <= -self.stop_loss:
                self.done = True

        # 5. Reward Calculation: Direct PnL
        reward = self.equity - prev_equity

        # 6. Bankruptcy Check
        if self.equity <= 10.0:
            reward = -prev_equity
            self.equity = 0
            self.done = True

        return self._get_observation(), reward, self.done, False, {'equity': self.equity, 'position': self.position}

# --- CELL 4: Training & Walk-Forward Validation ---
def train_and_evaluate():
    # 1. Fetch and Prepare Data
    raw_df = fetch_mexc_data()
    df = engineer_features(raw_df)

    # Split data: 70% Train, 30% Test
    train_size = int(len(df) * 0.7)
    train_df = df.iloc[:train_size]
    test_df = df.iloc[train_size:]

    print(f"Data Split - Train: {len(train_df)}, Test: {len(test_df)}")

    # 2. Walk-Forward Validation (3 Folds) on Training Data
    print("\n--- Starting 3-Fold Walk-Forward Validation ---")
    tscv = TimeSeriesSplit(n_splits=3)
    fold = 1
    for train_index, val_index in tscv.split(train_df):
        cv_train_df = train_df.iloc[train_index]
        cv_val_df = train_df.iloc[val_index]

        env = CryptoTradingEnv(cv_train_df, training_mode=True)
        model = PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=1024, batch_size=64,
                    n_epochs=10, gamma=0.99, ent_coef=0.01, clip_range=0.2, device="cpu")

        # Short training for each fold
        model.learn(total_timesteps=30000)

        # Evaluate fold
        val_env = CryptoTradingEnv(cv_val_df, training_mode=False)
        obs, _ = val_env.reset()
        done, total_pnl = False, 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, _, info = val_env.step(action)
            total_pnl += reward

        print(f"Fold {fold} Validation PnL: {total_pnl:.2f}")
        fold += 1

    # 3. Final Training on Full Training Set
    print("\n--- Final Training for 300,000 Timesteps ---")
    final_env = CryptoTradingEnv(train_df, training_mode=True)
    final_model = PPO("MlpPolicy", final_env,
                      learning_rate=3e-4, n_steps=1024, batch_size=64, n_epochs=10,
                      gamma=0.99, ent_coef=0.01, clip_range=0.2,
                      verbose=1, device="cpu")

    # Note: In a live Colab run, this might take ~15-30 mins on CPU
    final_model.learn(total_timesteps=300000)
    final_model.save("ppo_crypto_mexc_final")

    return final_model, test_df

# --- CELL 5: Backtesting & Performance Analysis ---
def run_backtest(model, test_df):
    env = CryptoTradingEnv(test_df, training_mode=False)
    obs, _ = env.reset()
    done, equities, actions = False, [env.equity], []

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, info = env.step(action)
        equities.append(info['equity'])
        actions.append(int(action))

    equities = np.array(equities)
    returns = np.diff(equities) / equities[:-1]

    print("\n--- FINAL BACKTEST RESULTS (TEST SET) ---")
    print(f"Total Return: {(equities[-1]/equities[0]-1)*100:.2f}%")
    if len(returns) > 1 and np.std(returns) > 0:
        sharpe = np.mean(returns) / np.std(returns) * np.sqrt(8760) # Annualized Sharpe
    else:
        sharpe = 0
    print(f"Sharpe Ratio: {sharpe:.2f}")

    max_dd = np.max((np.maximum.accumulate(equities) - equities) / np.maximum.accumulate(equities)) * 100
    print(f"Max Drawdown: {max_dd:.2f}%")
    print(f"Win Rate: {(returns > 0).sum() / len(returns) * 100:.2f}%")
    print(f"Action Breakdown: {pd.Series(actions).value_counts().to_dict()}")

    plt.figure(figsize=(12, 6))
    plt.plot(equities, label='Strategy Equity')
    plt.title("PPO Agent Backtest Performance")
    plt.xlabel("Hours")
    plt.ylabel("Equity (USDT)")
    plt.grid(True)
    plt.legend()
    plt.show()

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # Check Gymnasium version as requested
    import gymnasium
    print(f"Using Gymnasium v{gymnasium.__version__}")

    model, test_df = train_and_evaluate()
    run_backtest(model, test_df)
