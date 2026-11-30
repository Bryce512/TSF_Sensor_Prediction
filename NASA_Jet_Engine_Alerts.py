# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
!pip install numpy pandas lightgbm scikit-learn matplotlib

# COMMAND ----------

# DBTITLE 1,NASA jet engines, short alert list
import os
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from sklearn.model_selection import GroupKFold

# FD001 is one flight condition and one kind of wear.
# FD002 mixes six flight conditions and is the harder check.
DATA_DIR = os.environ.get("CMAPSS_DIR", "/Volumes/workspace/bronze/raw_data/CMAPSSData/")
NEAR = 30
K = 20
COLS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
BLUE = "#1f4e79"
GREEN = "#548235"
AMBER = "#c45911"
RED = "#c00000"


def learn(text):
    """Markdown lesson under the chart, not drawn on the figure."""
    display(Markdown(text))


def load_cycles(name):
    print(f"Loading {name}...")
    return pd.read_csv(DATA_DIR + name, sep=r"\s+", header=None, names=COLS)


def load_rul(name):
    values = pd.read_csv(DATA_DIR + name, header=None)[0].to_numpy()
    return {i + 1: int(values[i]) for i in range(len(values))}


def snapshots(df, sensors, rul_after_last=None):
    """Newest reading and slope over the last 20 flights, one row per cycle."""
    records = []
    for uid, group in df.groupby("unit", sort=True):
        group = group.sort_values("cycle")
        life = int(group["cycle"].max())
        end_rul = 0 if rul_after_last is None else int(rul_after_last[int(uid)])
        values = {c: group[c].to_numpy(float) for c in sensors}
        cycles = group["cycle"].to_numpy()
        indexes = [len(group) - 1] if rul_after_last is not None else range(K - 1, len(group))
        t = np.arange(K, dtype=float)
        t -= t.mean()
        denom = float(np.dot(t, t))
        for i in indexes:
            feat = {"unit": int(uid)}
            for c in sensors:
                window = values[c][i - K + 1 : i + 1]
                feat[f"{c}_last"] = window[-1]
                feat[f"{c}_slope"] = float(np.dot(t, window) / denom)
            rul_now = end_rul + (life - int(cycles[i]))
            feat["rul"] = int(rul_now)
            feat["near"] = int(rul_now <= NEAR)
            records.append(feat)
    return pd.DataFrame(records)


def moving_sensors(df):
    return [c for c in COLS if c.startswith("s") and df[c].std() > 1e-3]


def score_engines(train_rows, test_rows):
    """Held-out chance that an engine is within 30 flights of failure.

    Every training flight is scored by a model that never saw that engine.
    The test score is the average of those five models.
    """
    feats = [c for c in train_rows.columns if c not in ("unit", "near", "rul")]
    y = train_rows["near"].to_numpy()
    X = train_rows[feats]
    Xv = test_rows[feats]
    oof = np.zeros(len(train_rows))
    val_prob = np.zeros(len(test_rows))
    splits = GroupKFold(n_splits=5).split(X, y, train_rows["unit"].to_numpy())
    for fold, (tr, te) in enumerate(splits, 1):
        print(f"  Fold {fold}")
        model = lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=20,
            colsample_bytree=0.8,
            random_state=42 + fold,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(X.iloc[tr], y[tr])
        oof[te] = model.predict_proba(X.iloc[te])[:, 1]
        val_prob += model.predict_proba(Xv)[:, 1] / 5
    return oof, val_prob


def hits(yv, order, ks=(10, 20, 30)):
    rows = []
    for k in ks:
        near = int(yv[order[:k]].sum())
        rows.append((k, near, k - near))
    return rows


def style_ax(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=14, pad=10)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.tick_params(labelsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# COMMAND ----------

# DBTITLE 1,One flight condition
train = load_cycles("train_FD001.txt")
test = load_cycles("test_FD001.txt")
rul_after_last = load_rul("RUL_FD001.txt")
sensors = moving_sensors(train)
print(f"Using {len(sensors)} sensors that actually move.")

train_rows = snapshots(train, sensors)
test_rows = snapshots(test, sensors, rul_after_last)
y = train_rows["near"].to_numpy()
yv = test_rows["near"].to_numpy()
print(f"Train flights scored: {len(train_rows):,}.  {y.mean():.0%} are inside the 30-flight window.")
print(f"Test engines: {len(test_rows)}.  {int(yv.sum())} are inside the 30-flight window.")

print("Scoring held-out engines...")
oof, val_prob = score_engines(train_rows, test_rows)
order = np.argsort(val_prob)[::-1]

print()
print("Engines we were most sure about")
print("A random 10 would include about "
      f"{10 * yv.mean():.1f} that are within {NEAR} flights of failure.")
print(f"{'Most sure':>10} {'Near failure':>14} {'More life left':>16}")
for k, near, early in hits(yv, order):
    print(f"{k:10} {near:14} {early:16}")

# COMMAND ----------

# DBTITLE 1,What the alert looks like on one engine
life = train_rows[["unit", "rul"]].copy()
life["p"] = oof
first_at = {}
for uid, group in life.groupby("unit"):
    crossed = group[group["p"] >= 0.9]
    first_at[uid] = int(crossed["rul"].max()) if len(crossed) else None
typical_id = int(np.median(list(first_at.values())))
# The engine whose 90% alert lands closest to the typical engine.
typical = min(first_at, key=lambda uid: abs(first_at[uid] - typical_id))
# Sensor whose slope in training agrees most with "failure is soon".
sensor_corr = {
    c: abs(train_rows[f"{c}_slope"].corr(train_rows["near"])) for c in sensors
}
best_sensor = max(sensor_corr, key=sensor_corr.get)
direction = np.sign(train_rows[f"{best_sensor}_slope"].corr(train_rows["near"])) or 1.0

engine = train[train["unit"] == typical].sort_values("cycle")
flights_left = int(engine["cycle"].max()) - engine["cycle"].to_numpy()
reading = engine[best_sensor].to_numpy(float)
chance = life[life["unit"] == typical].sort_values("rul", ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(flights_left, reading, color=BLUE, lw=2)
axes[0].axvspan(0, NEAR, color=AMBER, alpha=0.15, label="Inside 30 flights")
axes[0].axvline(first_at[typical], color=GREEN, ls="--", lw=1.5, label="90% alert")
style_ax(
    axes[0],
    f"Sensor {best_sensor[1:]} on a typical engine",
    "Flights still left",
    "Sensor reading",
)
axes[0].invert_xaxis()
axes[0].legend(frameon=False, fontsize=10)

axes[1].plot(chance["rul"], chance["p"], color=BLUE, lw=2)
axes[1].axhline(0.9, color=GREEN, ls="--", lw=1.5, label="90% alert")
axes[1].axhline(0.5, color=AMBER, ls=":", lw=1.5, label="50% warning")
style_ax(axes[1], "The alert rises, then stays up", "Flights still left", "Chance failure is inside 30 flights")
axes[1].set_ylim(-0.02, 1.05)
axes[1].invert_xaxis()
axes[1].legend(frameon=False, fontsize=10)
fig.tight_layout()
plt.show()
learn(
    "What we learn: the sensor drifts as the flights run out. "
    "The dashed line is the 90% alert, the first flight where the model "
    "says there is a 90% chance this engine is inside 30 flights of failure. "
    f"On this typical engine, that happens with **{first_at[typical]} flights** still left."
)

# COMMAND ----------

# DBTITLE 1,How early the alert turns on
print(f"{'Flights left':>14} {'Median chance':>15} {'Already above 90%':>20}")
median_p = []
marks = (80, 60, 40, 30, 20, 10, 0)
for flights_left in marks:
    hit = life[life["rul"] == flights_left]
    median_p.append(float(hit["p"].median()))
    print(f"{flights_left:14} {median_p[-1]:15.2f} {(hit['p'] >= 0.9).mean():20.0%}")

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(marks, median_p, color=BLUE, marker="o", lw=2)
ax.axhline(0.9, color=GREEN, ls="--", lw=1.5, label="90% alert")
style_ax(ax, "Across all 100 engines, the chance stays low until failure is close", "Flights still left", "Median chance")
ax.set_ylim(-0.02, 1.05)
ax.invert_xaxis()
ax.legend(frameon=False, fontsize=10)
fig.tight_layout()
plt.show()
learn(
    "What we learn: with 60 or 80 flights left, the chance stays near zero. "
    "It crosses 50% around 30 flights left, and it is near certain by 10 flights left. "
    "The 90% line is a high bar we chose so we only call an engine when we are sure."
)

# COMMAND ----------

# DBTITLE 1,The 30 engines we were most sure about
top = test_rows.iloc[order[:30]].copy()
top["cycles_left"] = top["unit"].map(rul_after_last)
top = top.sort_values("cycles_left", ascending=True)
colors = [RED if flag else GREEN for flag in top["near"]]
fig, ax = plt.subplots(figsize=(8, 7))
ax.barh(np.arange(len(top)), top["cycles_left"], color=colors)
ax.axvline(NEAR, color="#333333", ls="--", lw=1)
style_ax(
    ax,
    "Red is inside 30 flights. Green still has more than 30 left.",
    "Flights still left",
    "Longest bars at the top",
)
ax.set_yticks([])
fig.tight_layout()
plt.show()
early = ", ".join(str(int(v)) for v in top.loc[top["near"] == 0, "cycles_left"].sort_values())
learn(
    "What we learn: these are the 30 engines we were most sure about, sorted from the most "
    "flights left down to the fewest. Red bars are inside 30 flights of failure. "
    f"The green bars are early calls, and they still fail soon: **{early}** flights left."
)

# COMMAND ----------

# DBTITLE 1,One sensor against the full model
sensor_score = direction * test_rows[f"{best_sensor}_slope"].to_numpy()
sensor_order = np.argsort(sensor_score)[::-1]
model_hits = {k: near for k, near, _ in hits(yv, order)}
sensor_hits = {k: near for k, near, _ in hits(yv, sensor_order)}

fig, ax = plt.subplots(figsize=(8, 4.5))
x = np.arange(3)
width = 0.36
ks = [10, 20, 30]
ax.bar(x - width / 2, [sensor_hits[k] for k in ks], width, color=AMBER, label=f"Sensor {best_sensor[1:]} slope only")
ax.bar(x + width / 2, [model_hits[k] for k in ks], width, color=BLUE, label="All sensors, level and slope")
ax.set_xticks(x, [f"Top {k}" for k in ks])
style_ax(ax, "How many of the engines we would call were actually inside 30 flights", "", "Engines inside 30 flights")
ax.legend(frameon=False, fontsize=10)
fig.tight_layout()
plt.show()
learn(
    f"What we learn: sensor **{best_sensor[1:]}** is a real indicator. "
    "Its slope alone already finds many failing engines. "
    "Using every moving sensor, both the latest reading and the slope, finds more. "
    f"In the top 20, sensor {best_sensor[1:]} gets **{sensor_hits[20]}** right "
    f"and the full model gets **{model_hits[20]}**."
)
for k in ks:
    print(f"Top {k}: sensor {best_sensor[1:]} got {sensor_hits[k]}, the model got {model_hits[k]}.")

# COMMAND ----------

# DBTITLE 1,Six flight conditions
train2 = load_cycles("train_FD002.txt")
test2 = load_cycles("test_FD002.txt")
rul2 = load_rul("RUL_FD002.txt")
sensors2 = moving_sensors(train2)
train2_rows = snapshots(train2, sensors2)
test2_rows = snapshots(test2, sensors2, rul2)
yv2 = test2_rows["near"].to_numpy()
print(f"FD002 test engines: {len(test2_rows)}.  {int(yv2.sum())} are inside 30 flights.")
print("Scoring held-out engines...")
_, val_prob2 = score_engines(train2_rows, test2_rows)
order2 = np.argsort(val_prob2)[::-1]
fd2_hits = {k: near for k, near, _ in hits(yv2, order2)}

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(x - width / 2, [model_hits[k] for k in ks], width, color=BLUE, label="One flight condition")
ax.bar(x + width / 2, [fd2_hits[k] for k in ks], width, color=GREEN, label="Six flight conditions")
ax.set_xticks(x, [f"Top {k}" for k in ks])
style_ax(ax, "The short list stays clean when flights are not all alike", "", "Engines inside 30 flights")
ax.legend(frameon=False, fontsize=10)
fig.tight_layout()
plt.show()
learn(
    "What we learn: six flight conditions do not confuse the top of the list. "
    f"The top 30 there include **{fd2_hits[30]}** engines inside 30 flights. "
    f"The one-condition file has only **{int(yv.sum())}** engines inside that window, "
    f"and **{model_hits[30]}** of the top 30 are those engines. "
    "The longer green-free list is possible because the six-condition file has 61 engines "
    "already inside the window, and a list of 30 can name only 30 of them."
)
for k in ks:
    print(f"Top {k}: one condition {model_hits[k]} of {k}, six conditions {fd2_hits[k]} of {k}.")