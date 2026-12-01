"""Train an LSTM to forecast a football player's next-season market value.

Same code as notebooks/LSTM_football_market_value.ipynb, as a plain script.
Run: python src/train_lstm.py
"""

import matplotlib
matplotlib.use("Agg")

display = print


# # Forecasting a football player's next market value with an LSTM
# 
# **Problem.** Clubs, agents and scouts want to know what a player will be worth next season, not just today.
# A player's value moves season by season with age, minutes and output, so this is a sequence problem.
# 
# **Data.** Transfermarkt data collected by David Cariboo (Kaggle: *Football Data from Transfermarkt*,
# https://www.kaggle.com/datasets/davidcariboo/player-scores, code at https://github.com/dcaribou/transfermarkt-datasets).
# We use three tables: `player_valuations`, `appearances` and `players`.
# 
# **Model.** For every player we build one row per season (value at the end of the season, age, minutes, goals, assists...).
# The LSTM reads the last 4 seasons and predicts the market value at the end of the next season.
# We compare it with a naive baseline (next value = current value), a linear model and a plain SimpleRNN.
# 
# Runtime: about 5 to 10 minutes on the free Colab CPU. A GPU is not needed.

import os, random, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.linear_model import Ridge

SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
print("TensorFlow", tf.__version__)


# ## 1. Download the data
# 
# The dataset's author hosts the same CSV files that are on Kaggle on a public bucket, so no Kaggle login is needed.
# If that link ever stops working, use the Kaggle route in the commented lines (needs `kagglehub`, which Colab already has).

BASE = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data"
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

def get_table(name):
    path = f"{DATA_DIR}/{name}.csv.gz"
    if not os.path.exists(path):
        import urllib.request
        urllib.request.urlretrieve(f"{BASE}/{name}.csv.gz", path)
    return path

# Kaggle alternative:
# import kagglehub
# kaggle_dir = kagglehub.dataset_download("davidcariboo/player-scores")
# then read f"{kaggle_dir}/player_valuations.csv" etc.

valuations = pd.read_csv(get_table("player_valuations"), parse_dates=["date"])
players = pd.read_csv(get_table("players"), parse_dates=["date_of_birth"])
appearances = pd.read_csv(
    get_table("appearances"), parse_dates=["date"],
    usecols=["player_id", "game_id", "date", "competition_id", "minutes_played",
             "goals", "assists", "yellow_cards", "red_cards"])

for name, df in [("player_valuations", valuations), ("players", players), ("appearances", appearances)]:
    print(f"{name:18s} {df.shape[0]:>10,} rows  {df.shape[1]:>3} columns")

print(valuations.head())


# ## 2. Quick look at the data
# 
# Market values are very skewed: a few stars are worth 100M+, most players are worth under 1M.
# That is why we model the **log** of the value, not the raw euros.

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].hist(valuations.market_value_in_eur / 1e6, bins=100)
ax[0].set_title("Market value (millions EUR)"); ax[0].set_yscale("log")
ax[1].hist(np.log10(valuations.market_value_in_eur.clip(lower=10_000)), bins=60)
ax[1].set_title("log10 market value")
plt.tight_layout(); plt.close()

example = players.loc[players.name == "Bukayo Saka", "player_id"]
if len(example):
    s = valuations[valuations.player_id == example.iloc[0]].sort_values("date")
    plt.figure(figsize=(10, 3.5))
    plt.step(s.date, s.market_value_in_eur / 1e6, where="post")
    plt.title("Bukayo Saka: market value history (M EUR)"); plt.grid(alpha=.3); plt.close()


# ## 3. Turn raw rows into one row per player per season
# 
# A football season runs from July to June, so a date in March 2024 belongs to season **2023** (2023/24).
# 
# For each player and season we keep:
# 
# | feature | how it's built |
# |---|---|
# | `log_value` | log of the last market value recorded in that season |
# | `log_change` | change in `log_value` from the previous season |
# | `age` | age on 1 January of the season |
# | `minutes`, `apps` | minutes and games played (league + cups covered by the dataset) |
# | `goals_p90`, `assists_p90` | goals and assists per 90 minutes |
# | `cards` | yellow + red cards |
# | `n_val_updates` | how many times Transfermarkt updated the value that season (a sign of attention) |
# | position | one-hot: Goalkeeper, Defender, Midfield, Attack |
# 
# Appearance data starts in July 2012, so we use seasons 2012/13 to 2025/26.

def season_of(d):
    return np.where(d.dt.month >= 7, d.dt.year, d.dt.year - 1)

FIRST_SEASON, LAST_SEASON = 2012, 2025

v = valuations[valuations.market_value_in_eur > 0].copy()
v["season"] = season_of(v.date)
v = v[(v.season >= FIRST_SEASON) & (v.season <= LAST_SEASON)].sort_values(["player_id", "date"])
val_season = (v.groupby(["player_id", "season"])
                .agg(value=("market_value_in_eur", "last"),
                     n_val_updates=("market_value_in_eur", "size"))
                .reset_index())

a = appearances.copy()
a["season"] = season_of(a.date)
a["cards"] = a.yellow_cards + a.red_cards
app_season = (a.groupby(["player_id", "season"])
                .agg(minutes=("minutes_played", "sum"), apps=("game_id", "nunique"),
                     goals=("goals", "sum"), assists=("assists", "sum"), cards=("cards", "sum"))
                .reset_index())

ps = val_season.merge(app_season, on=["player_id", "season"], how="left").fillna(0)
ps = ps.merge(players[["player_id", "name", "date_of_birth", "position"]], on="player_id", how="left")
ps = ps.dropna(subset=["date_of_birth"])
ps = ps[ps.position.isin(["Goalkeeper", "Defender", "Midfield", "Attack"])]

ps["age"] = ps.season + 0.5 - (ps.date_of_birth.dt.year + (ps.date_of_birth.dt.dayofyear / 365.25))
ps["log_value"] = np.log(ps.value)
ps = ps.sort_values(["player_id", "season"])
ps["log_change"] = ps.groupby("player_id").log_value.diff().fillna(0)
p90 = ps.minutes.clip(lower=1) / 90
ps["goals_p90"] = (ps.goals / p90).where(ps.minutes >= 270, 0).clip(upper=2)
ps["assists_p90"] = (ps.assists / p90).where(ps.minutes >= 270, 0).clip(upper=2)
for pos in ["Goalkeeper", "Defender", "Midfield", "Attack"]:
    ps[f"pos_{pos}"] = (ps.position == pos).astype(float)

print(f"{len(ps):,} player-seasons from {ps.player_id.nunique():,} players")
print(ps.head())


# ## 4. Build sequences (sliding window)
# 
# Input: 4 consecutive seasons of features. Target: `log_value` one season later.
# 
# We **split by time**, never randomly, so the model is always tested on seasons it has not seen:
# 
# * train: target seasons 2016/17 to 2021/22
# * validation: target season 2022/23 (used for early stopping)
# * test: target seasons 2023/24 to 2025/26
# 
# The model predicts the *change* in log value from the last known season; we add it back to get the forecast.
# This makes the naive baseline equal to "predict a change of zero", which keeps the comparison honest.

FEATURES = ["log_value", "log_change", "age", "minutes", "apps", "goals_p90", "assists_p90",
            "cards", "n_val_updates", "pos_Goalkeeper", "pos_Defender", "pos_Midfield", "pos_Attack"]
WINDOW = 4

X_list, y_list, meta = [], [], []
for pid, g in ps.groupby("player_id", sort=False):
    seasons = g.season.to_numpy()
    feats = g[FEATURES].to_numpy(dtype="float32")
    logv = g.log_value.to_numpy()
    for i in range(WINDOW, len(g)):
        # need WINDOW consecutive seasons followed by the target season
        if seasons[i] - seasons[i - WINDOW] != WINDOW:
            continue
        X_list.append(feats[i - WINDOW:i])
        y_list.append(logv[i] - logv[i - 1])          # change in log value
        meta.append((pid, g.name.iloc[0], seasons[i], logv[i - 1], logv[i], g.age.iloc[i - 1]))

X = np.stack(X_list)
y = np.array(y_list, dtype="float32")
meta = pd.DataFrame(meta, columns=["player_id", "name", "target_season", "last_log", "true_log", "age"])
print("X shape:", X.shape, "(samples, seasons, features)")

train = (meta.target_season <= 2021).to_numpy()
val = (meta.target_season == 2022).to_numpy()
test = (meta.target_season >= 2023).to_numpy()
print(f"train {train.sum():,}  val {val.sum():,}  test {test.sum():,}")

# Scale features with statistics from the training set only (no peeking at val/test).
mu = X[train].reshape(-1, X.shape[2]).mean(0)
sd = X[train].reshape(-1, X.shape[2]).std(0) + 1e-6
Xs = (X - mu) / sd
y_sd = y[train].std()
ys = y / y_sd


# ## 5. Models
# 
# 1. **Naive baseline**: next season's value = this season's value.
# 2. **Ridge regression** on the flattened 4-season window (a non-sequential model).
# 3. **SimpleRNN**: the basic recurrent cell.
# 4. **LSTM**: two stacked LSTM layers with dropout.
# 
# Loss is Huber, which behaves like MSE for small errors but does not let a handful of huge jumps
# (a teenager going from 1M to 80M) dominate training.

def build(cell="lstm", units=64):
    Rec = layers.LSTM if cell == "lstm" else layers.SimpleRNN
    inp = keras.Input(shape=(WINDOW, X.shape[2]))
    h = Rec(units, return_sequences=True)(inp)
    h = layers.Dropout(0.2)(h)
    h = Rec(units // 2)(h)
    h = layers.Dropout(0.2)(h)
    h = layers.Dense(32, activation="relu")(h)
    out = layers.Dense(1)(h)
    model = keras.Model(inp, out, name=cell)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss=keras.losses.Huber(delta=1.0))
    return model

def fit(model):
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    t0 = time.time()
    hist = model.fit(Xs[train], ys[train], validation_data=(Xs[val], ys[val]),
                     epochs=40, batch_size=256, callbacks=[stop], verbose=0)
    print(f"{model.name}: {len(hist.history['loss'])} epochs, {time.time() - t0:.0f}s, "
          f"best val loss {min(hist.history['val_loss']):.4f}")
    return hist

lstm = build("lstm");      lstm.summary()
h_lstm = fit(lstm)
rnn = build("rnn");        h_rnn = fit(rnn)

ridge = Ridge(alpha=1.0).fit(Xs[train].reshape(train.sum(), -1), ys[train])

fig, ax = plt.subplots(1, 2, figsize=(12, 3.5), sharey=True)
for a_, (h, t) in zip(ax, [(h_lstm, "LSTM"), (h_rnn, "SimpleRNN")]):
    a_.plot(h.history["loss"], label="train"); a_.plot(h.history["val_loss"], label="validation")
    a_.set_title(f"{t} learning curve"); a_.set_xlabel("epoch"); a_.legend(); a_.grid(alpha=.3)
ax[0].set_ylabel("Huber loss"); plt.tight_layout(); plt.close()


# ## 6. Evaluation on the test seasons (2023/24 to 2025/26)
# 
# Metrics, all computed in real euros or on the log scale:
# 
# * **MAE (M EUR)**: average absolute error in millions of euros.
# * **Median APE**: median absolute percentage error, robust to the very cheap players.
# * **RMSE (log)**: error on the log scale, which treats a 1M to 2M miss the same as 50M to 100M.
# * **Direction accuracy**: how often the model gets "value goes up vs down" right (only for players whose value changed).

def predict_log(name):
    if name == "Naive":
        d = np.zeros(test.sum())
    elif name == "Ridge":
        d = ridge.predict(Xs[test].reshape(test.sum(), -1)) * y_sd
    else:
        model = lstm if name == "LSTM" else rnn
        d = model.predict(Xs[test], verbose=0).ravel() * y_sd
    return meta.last_log[test].to_numpy() + d

def metrics(pred_log):
    true_log = meta.true_log[test].to_numpy()
    last_log = meta.last_log[test].to_numpy()
    tv, pv = np.exp(true_log), np.exp(pred_log)
    moved = np.abs(true_log - last_log) > 1e-6
    return {
        "MAE (M EUR)": np.mean(np.abs(tv - pv)) / 1e6,
        "Median APE (%)": np.median(np.abs(tv - pv) / tv) * 100,
        "RMSE (log)": np.sqrt(np.mean((true_log - pred_log) ** 2)),
        # the naive model always predicts "no change", so direction accuracy does not apply to it
        "Direction acc. (%)": (np.nan if np.allclose(pred_log, last_log) else
                               np.mean(np.sign(pred_log - last_log)[moved] == np.sign(true_log - last_log)[moved]) * 100),
    }

preds = {m: predict_log(m) for m in ["Naive", "Ridge", "SimpleRNN", "LSTM"]}
results = pd.DataFrame({m: metrics(p) for m, p in preds.items()}).T
print(results)

# Does the LSTM help more for some groups than others?
t = meta[test].copy()
t["err_naive"] = np.abs(t.true_log - preds["Naive"])
t["err_lstm"] = np.abs(t.true_log - preds["LSTM"])
t["pred_lstm"] = preds["LSTM"]
t["age_group"] = pd.cut(t.age, [0, 21, 25, 29, 50], labels=["<=21", "22-25", "26-29", "30+"])
t["value_band"] = pd.cut(np.exp(t.last_log), [0, 1e6, 5e6, 20e6, 1e9],
                         labels=["<1M", "1-5M", "5-20M", ">20M"])
for col in ["age_group", "value_band"]:
    out = t.groupby(col, observed=True)[["err_naive", "err_lstm"]].mean()
    out["improvement %"] = (1 - out.err_lstm / out.err_naive) * 100
    out["n"] = t.groupby(col, observed=True).size()
    display(out)

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
tv = np.exp(meta.true_log[test]) / 1e6
for a_, m in zip(ax, ["Naive", "LSTM"]):
    a_.scatter(tv, np.exp(preds[m]) / 1e6, s=4, alpha=.3)
    lim = [0.01, 250]
    a_.plot(lim, lim, "r--", lw=1)
    a_.set_xscale("log"); a_.set_yscale("log"); a_.set_xlim(lim); a_.set_ylim(lim)
    a_.set_xlabel("actual value (M EUR)"); a_.set_ylabel("predicted value (M EUR)")
    a_.set_title(f"{m}: predicted vs actual (test set)")
plt.tight_layout(); plt.close()


# ## 7. Look at a few real players

show = ["Bukayo Saka", "Jude Bellingham", "Florian Wirtz", "Jamal Musiala",
        "Kevin De Bruyne", "Robert Lewandowski", "Pedri"]
rows = t[t.name.isin(show)].copy()
rows["season"] = rows.target_season.astype(str) + "/" + (rows.target_season % 100 + 1).astype(str).str.zfill(2)
rows["last value (M)"] = np.exp(rows.last_log) / 1e6
rows["actual (M)"] = np.exp(rows.true_log) / 1e6
rows["LSTM forecast (M)"] = np.exp(rows.pred_lstm) / 1e6
print(rows[["name", "season", "age", "last value (M)", "LSTM forecast (M)", "actual (M)"]].sort_values(["name", "season"]))


# ## 8. Use the model: forecast the 2026/27 value for current players
# 
# The last complete season in the data is 2025/26. We feed each player's latest 4 seasons into the LSTM
# and get a forecast for the end of 2026/27. This is a real forecast; there is no answer to check it against yet.

latest = []
for pid, g in ps.groupby("player_id", sort=False):
    g = g[g.season <= LAST_SEASON]
    if len(g) < WINDOW or g.season.iloc[-1] != LAST_SEASON or g.season.iloc[-1] - g.season.iloc[-WINDOW] != WINDOW - 1:
        continue
    latest.append((pid, g.name.iloc[0], g.age.iloc[-1], g.value.iloc[-1], g[FEATURES].to_numpy("float32")[-WINDOW:]))

lat = pd.DataFrame([r[:4] for r in latest], columns=["player_id", "name", "age", "value_now"])
Xl = (np.stack([r[4] for r in latest]) - mu) / sd
lat["forecast_2026_27"] = lat.value_now * np.exp(lstm.predict(Xl, verbose=0).ravel() * y_sd)
lat["change %"] = (lat.forecast_2026_27 / lat.value_now - 1) * 100
top = lat.sort_values("value_now", ascending=False).head(15).copy()
top[["value_now", "forecast_2026_27"]] = top[["value_now", "forecast_2026_27"]] / 1e6
print(top.rename(columns={"value_now": "value now (M)", "forecast_2026_27": "forecast 2026/27 (M)"}))


# ## 9. Takeaways
# 
# * The naive baseline is strong because most values move slowly. Beating it is the real test.
# * All three learned models beat it clearly: median percentage error drops from about 30% to about 23%,
#   and they call the direction of the move (up or down) right about 70% of the time.
# * The LSTM is the best of the three, but only by a hair over the SimpleRNN and the linear model.
#   With only 4 seasons of history, and features that already include the trend (`log_change`, `age`),
#   there is not much long-range memory for the LSTM gates to exploit. That is an honest result, not a failure.
# * The biggest gain over the naive guess is for players aged 30+, where the model learns that values fall with age.
# * Limits: stats only cover competitions in the dataset; no injuries, contract length, club finances or
#   transfer news; and Transfermarkt values are expert estimates, not prices actually paid. Stars at the very top
#   (e.g. Haaland) can get forecasts above anything seen before, because the model has no idea of a ceiling.
