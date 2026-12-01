# Forecasting Football Player Market Value with an LSTM

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jamestiono19/lstm-global-market-value/blob/main/notebooks/LSTM_football_market_value.ipynb)

An LSTM that reads a player's last four seasons (market value, age, minutes, goals, assists and more) and predicts what they will be worth at the end of the next season. It is trained on real Transfermarkt data covering more than 41,000 players.

| | |
|---|---|
| **Model** | 2-layer LSTM (TensorFlow / Keras), 33k parameters |
| **Data** | Transfermarkt via Kaggle, seasons 2012/13 to 2025/26 |
| **Main result** | Median error down from 30% (naive guess) to 23% on unseen seasons |
| **Runs on** | Google Colab free CPU, about 3 to 5 minutes |

## Contents

1. [Introduction](#1-introduction)
2. [Case Description](#2-case-description)
3. [Data Description](#3-data-description)
4. [Performance Analysis](#4-performance-analysis)
5. [Coding](#5-coding)

---

## 1. Introduction

Recurrent neural networks (RNNs) are built for data that comes in order: text, sound, sensor readings, prices over time. Instead of looking at all inputs at once, an RNN reads them one step at a time and keeps a hidden state that carries information forward from earlier steps.

A plain RNN has one weakness. When it is trained, the error signal has to flow backwards through every time step, and it tends to shrink along the way (the vanishing gradient problem). In practice a plain RNN forgets anything more than a few steps back.

The **Long Short-Term Memory (LSTM)** network fixes this with a separate cell state and three gates:

| Gate | What it does | Football example |
|---|---|---|
| Forget gate | decides what to drop from memory | a breakout season four years ago that no longer matters |
| Input gate | decides what new information to store | a big jump in minutes this season |
| Output gate | decides what part of memory to use now | the recent trend matters most for next year's value |

Because the cell state is updated by adding to it instead of overwriting it, the gradient survives longer and the network can hold on to longer trends.

This project applies an LSTM to a real problem with real data and, just as importantly, checks whether it actually does better than simpler models.

## 2. Case Description

### The problem

Every transfer window, clubs decide whether to buy, keep or sell a player. That decision depends less on what the player is worth today and more on what they will be worth next season. Two players valued at 30M EUR today, one aged 20 and one aged 31, are likely to go in opposite directions.

### Why market value and not transfer fees

The first idea was to predict transfer fees. That does not suit an RNN: a fee is a one-off event that happens a few times in a career (sometimes never), and it depends on the negotiation between two clubs. There is no regular sequence to learn from.

Transfermarkt **market values** are different. They are the reference the football industry uses when talking about fees, and they are updated several times a season for every professional player. Taking one value per season gives every player a proper time series.

### Task definition

> Given a player's last **4 seasons** of data, predict their market value at the end of the **next season**.

* **Input:** a sequence of shape `(4 seasons, 13 features)`
* **Output:** the change in log market value, which is added to the last known value to get the forecast in euros

### Who could use this

* Recruitment teams ranking transfer targets
* Clubs planning when to sell (before a value starts to drop)
* Agents preparing contract negotiations
* Fantasy football and sports analytics

## 3. Data Description

### Source

*Football Data from Transfermarkt* by David Cariboo

* Kaggle: https://www.kaggle.com/datasets/davidcariboo/player-scores
* Source code and public download links: https://github.com/dcaribou/transfermarkt-datasets
* Snapshot used: data up to July 2026

The notebook downloads the CSV files straight from the author's public link, so no Kaggle account is needed. A `kagglehub` alternative is included in the notebook in case the link changes.

### Tables used

| Table | Rows | One row is | Columns used |
|---|---|---|---|
| `player_valuations` | 656,301 | one market value update | `player_id`, `date`, `market_value_in_eur` |
| `appearances` | 1,894,350 | one player in one match | `player_id`, `game_id`, `date`, `minutes_played`, `goals`, `assists`, `yellow_cards`, `red_cards` |
| `players` | 50,149 | one player profile | `player_id`, `name`, `date_of_birth`, `position` |

### What the data looks like

Market values are very skewed. Most players are worth under 1M EUR and only a few are above 100M, so the model works with the log of the value.

![Distribution of market values](figures/value_distribution.png)

Each player has a value history that moves season by season. Here is one example:

![Bukayo Saka market value history](figures/saka_history.png)

### From raw rows to sequences

1. **Season label.** Seasons run July to June, so a value dated March 2024 belongs to 2023/24.
2. **One row per player per season.** The last value recorded in the season is that season's value. Match stats are summed over the season. Result: 270,925 player-seasons from 41,309 players.
3. **Features (13 per season):**

| Feature | Meaning |
|---|---|
| `log_value` | log of the end-of-season market value |
| `log_change` | change in `log_value` from the season before |
| `age` | age in the middle of the season |
| `minutes`, `apps` | minutes played and matches played |
| `goals_p90`, `assists_p90` | goals and assists per 90 minutes (0 if under 270 minutes) |
| `cards` | yellow plus red cards |
| `n_val_updates` | how many times the value was updated that season |
| `pos_Goalkeeper`, `pos_Defender`, `pos_Midfield`, `pos_Attack` | position, one-hot |

4. **Sliding window.** 4 consecutive seasons as input, the next season's value as the target. Players with gaps in their history are skipped for that window. Result: **114,050 sequences**.
5. **Time-based split** (never random, so the model is always tested on the future):

| Set | Target seasons | Sequences |
|---|---|---|
| Train | 2016/17 to 2021/22 | 63,144 |
| Validation | 2022/23 | 14,943 |
| Test | 2023/24 to 2025/26 | 35,963 |

6. **Scaling.** Every feature is standardised using the training set's mean and standard deviation only.

## 4. Performance Analysis

### Models compared

| Model | Description |
|---|---|
| Naive | next value = current value (no change) |
| Ridge regression | linear model on the 4 x 13 inputs flattened into one row |
| SimpleRNN | same layout as the LSTM, plain RNN cells |
| **LSTM** | LSTM(64) → Dropout(0.2) → LSTM(32) → Dropout(0.2) → Dense(32, ReLU) → Dense(1) |

Training: Huber loss, Adam (learning rate 0.001), batch size 256, up to 40 epochs with early stopping (patience 5) on validation loss, seed 42. The LSTM stopped after 18 epochs, about 40 seconds on CPU.

![Learning curves](figures/learning_curves.png)

Both models' validation loss levels off within a few epochs, and early stopping keeps the weights from the best epoch.

### Test results (2023/24 to 2025/26)

| Model | MAE (M EUR) | Median % error | RMSE (log) | Direction accuracy |
|---|---|---|---|---|
| Naive | 1.13 | 30.0% | 0.526 | n/a |
| Ridge regression | 1.00 | 23.6% | 0.473 | 70.1% |
| SimpleRNN | 1.00 | 23.1% | 0.474 | 70.3% |
| **LSTM** | **0.99** | **23.1%** | **0.472** | **70.7%** |

* **MAE**: average error in millions of euros
* **Median % error**: the typical percentage miss, not thrown off by very cheap players
* **RMSE (log)**: error on the log scale, so missing 1M vs 2M counts the same as 50M vs 100M
* **Direction accuracy**: how often the model correctly says the value goes up or down (only players whose value changed; the naive model always predicts no change, so it has none)

![Predicted vs actual](figures/predicted_vs_actual.png)

### Where the LSTM helps most

Average log error, LSTM against the naive guess:

| Age group | Players | Improvement |
|---|---|---|
| 21 and under | 1,912 | 2% |
| 22 to 25 | 12,117 | 1% |
| 26 to 29 | 12,207 | 6% |
| 30 and over | 9,727 | **35%** |

| Value band | Players | Improvement |
|---|---|---|
| under 1M | 21,835 | 10% |
| 1M to 5M | 8,818 | 14% |
| 5M to 20M | 4,102 | 15% |
| over 20M | 1,208 | 14% |

The model has clearly learned that values of players past 30 fall season after season. Young players are the hardest to predict, because a 19-year-old can double in value or stall.

### Real players from the test seasons (M EUR)

| Player | Season | Age | Last value | LSTM forecast | Actual |
|---|---|---|---|---|---|
| Kevin De Bruyne | 2024/25 | 32 | 50 | 27 | 20 |
| Robert Lewandowski | 2024/25 | 35 | 15 | 10 | 12 |
| Bukayo Saka | 2024/25 | 22 | 140 | 162 | 150 |
| Pedri | 2025/26 | 22 | 140 | 152 | 150 |
| Jude Bellingham | 2025/26 | 21 | 180 | 204 | 130 |
| Florian Wirtz | 2025/26 | 21 | 140 | 141 | 100 |

It gets ageing stars and rising young players right. It misses sudden drops that come from things it cannot see, such as injuries, poor form or a tough move to a new club.

### What the numbers say

* All three learned models beat the naive guess clearly.
* The LSTM is the best on every metric, but only by a small margin over the SimpleRNN and the linear model. With a 4-season window and a trend feature (`log_change`) already given as input, there is little long-range memory left for the LSTM gates to add. Checking against simpler models is the only way to find this out.

### Limitations

* No data on injuries, contract length, club finances or transfer rumours.
* Goals and assists say little about defenders and goalkeepers.
* Match stats only cover the competitions in the dataset.
* Transfermarkt values are expert estimates, not prices actually paid.
* For the very top players the forecast can go above anything seen before (about 254M for Erling Haaland in 2026/27), because the model has no sense of a ceiling.

### Next steps

* Add contract expiry, injury days and league strength as features.
* Use variable-length sequences with masking so longer careers give the LSTM more history.
* Try a GRU or a small Transformer, and average several seeds to see how stable the model ranking is.
* Predict a range (for example 10th to 90th percentile) instead of one number.

## 5. Coding

### Repository layout

```
.
├── notebooks/
│   └── LSTM_football_market_value.ipynb   # main notebook, with outputs
├── src/
│   └── train_lstm.py                      # the same pipeline as a plain script
├── figures/                               # charts used in this README
├── requirements.txt
└── README.md
```

### Run in Google Colab (recommended)

1. Click the **Open in Colab** badge at the top, or upload the notebook at [colab.research.google.com](https://colab.research.google.com).
2. **Runtime > Run all.** No GPU or Kaggle login needed.

### Run locally

```bash
git clone https://github.com/jamestiono19/lstm-global-market-value.git
cd lstm-global-market-value
pip install -r requirements.txt
python src/train_lstm.py
```

The script downloads about 57 MB of data into `data/` on the first run.

### Key code

**Building the sliding-window sequences**

```python
FEATURES = ["log_value", "log_change", "age", "minutes", "apps", "goals_p90", "assists_p90",
            "cards", "n_val_updates", "pos_Goalkeeper", "pos_Defender", "pos_Midfield", "pos_Attack"]
WINDOW = 4

for pid, g in ps.groupby("player_id", sort=False):
    seasons = g.season.to_numpy()
    feats = g[FEATURES].to_numpy(dtype="float32")
    logv = g.log_value.to_numpy()
    for i in range(WINDOW, len(g)):
        # need WINDOW consecutive seasons followed by the target season
        if seasons[i] - seasons[i - WINDOW] != WINDOW:
            continue
        X_list.append(feats[i - WINDOW:i])
        y_list.append(logv[i] - logv[i - 1])   # change in log value
```

**The model**

```python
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
```

**Training with early stopping**

```python
stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
model.fit(Xs[train], ys[train], validation_data=(Xs[val], ys[val]),
          epochs=40, batch_size=256, callbacks=[stop])
```

### Reproducibility

Seeds are fixed (`SEED = 42`) for Python, NumPy and TensorFlow. Results can still differ slightly between machines because of floating point differences, but the ranking of the models stays the same.

## Data credit

Data from [Transfermarkt](https://www.transfermarkt.co.uk/), collected and published by David Cariboo under the CC0 licence on [Kaggle](https://www.kaggle.com/datasets/davidcariboo/player-scores). This project is for learning purposes only.
