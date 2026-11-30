# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
!pip install numpy pandas lightgbm scikit-learn matplotlib

# COMMAND ----------

# DBTITLE 1,A bad gauge versus a real tank problem
import os
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt
from IPython.display import Markdown, display

# Simulated three-tank plant. One row is one second.
# The true tank levels are in the file, and we do not use them.
# A real gauge only shows the measured level.
DATA_DIR = os.environ.get("TANK_DIR", "/Volumes/workspace/bronze/raw_data/ThreeTank/")
W = 20
BLUE = "#1f4e79"
GREEN = "#548235"
AMBER = "#c45911"
RED = "#c00000"
TANKS = ["h1_meas", "h2_meas", "h3_meas"]
TANK_NAME = {"h1_meas": "Tank 1", "h2_meas": "Tank 2", "h3_meas": "Tank 3"}

# Six faults are held out entirely. The model never sees those seconds.
# The other eight faults, plus the quiet stretches, are the training data.
TEST_EVENTS = {0, 2, 5, 9, 11, 13}
PLAIN = {
    "proc_leak2": "Leak in tank 2",
    "proc_k2_restrict": "Clogged outlet",
    "act_q1_loss": "Weak pump",
    "sens_stuck": "Frozen gauge",
    "sens_bias": "Biased gauge",
    "sens_noise_burst": "Noisy gauge",
    "normal": "Normal running",
}


def learn(text):
    """Markdown lesson under the chart, not drawn on the figure."""
    display(Markdown(text))


def style_ax(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=14, pad=10)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.tick_params(labelsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


raw = pd.read_csv(os.path.join(DATA_DIR, "TTS_multifault_short_events.csv"))
print(f"Loaded {len(raw):,} seconds from a simulated three-tank plant.")
print("Faults in the file:", ", ".join(sorted(set(raw.fault_type) - {"normal"})))

# COMMAND ----------

# DBTITLE 1,Does one gauge disagree with the other two?
levels = raw[TANKS].to_numpy(float)
kind = raw.fault_type.to_numpy()
event = raw.fault_id.to_numpy()
clock = raw.t.to_numpy(float)

rows = []
for i in range(W, len(raw)):
    window = levels[i - W + 1 : i + 1]
    spread = window.std(axis=0)
    typical = float(np.median(spread)) or 1e-9
    this_kind = kind[i]
    rows.append(
        {
            "time": float(clock[i]),
            "kind": this_kind,
            "event": int(event[i]) if this_kind != "normal" else -1,
            "quiet": float(spread.min() / typical),
            "loud": float(spread.max() / typical),
            "quiet_tank": TANKS[int(spread.argmin())],
            "loud_tank": TANKS[int(spread.argmax())],
        }
    )
data = pd.DataFrame(rows)

# 0 = not one bad gauge, 1 = frozen gauge, 2 = noisy gauge.
# A leak, a clog, a weak pump, a small bias, and normal running are all class 0.
# Those are real changes, or too small to see, and we do not want to blame one gauge.
data["y"] = np.where(
    data.kind.eq("sens_stuck"),
    1,
    np.where(data.kind.eq("sens_noise_burst"), 2, 0),
)

test_mask = data.event.isin(TEST_EVENTS) | (
    data.kind.eq("normal")
    & (data.time.between(460, 540) | data.time.between(3180, 3290))
)
# A training second whose window reaches into a held-out second would leak the answer.
near_test = np.zeros(len(data), dtype=bool)
times = data.time.to_numpy()
for held in data.loc[test_mask, "time"].to_numpy():
    near_test |= (times >= held - W) & (times <= held)
train_mask = ~near_test

counts = data.loc[train_mask, "y"].value_counts()
weights = data.loc[train_mask, "y"].map(lambda label: len(data[train_mask]) / (3 * counts[label]))
model = lgb.LGBMClassifier(
    objective="multiclass",
    num_class=3,
    n_estimators=80,
    learning_rate=0.1,
    num_leaves=4,
    min_child_samples=15,
    random_state=42,
    verbose=-1,
)
model.fit(data.loc[train_mask, ["quiet", "loud"]], data.loc[train_mask, "y"], sample_weight=weights)
data.loc[test_mask, "call"] = model.predict(data.loc[test_mask, ["quiet", "loud"]])
print(
    "Trained on the other faults only. "
    f"{int(train_mask.sum()):,} training seconds, {int(test_mask.sum()):,} held-out seconds."
)

# COMMAND ----------

# DBTITLE 1,A gauge that freezes
stuck = raw[raw.fault_id.eq(2)]
start, end = float(stuck.t.min()), float(stuck.t.max())
view = raw[(raw.t >= start - 40) & (raw.t <= end + 40)]
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.axvspan(start, end, color=RED, alpha=0.12)
for column, color in zip(TANKS, (BLUE, RED, GREEN)):
    ax.plot(view.t, view[column], color=color, lw=2, label=TANK_NAME[column])
style_ax(ax, "Tank 2's gauge goes flat. The other two keep moving.", "Seconds", "Measured level")
ax.legend(frameon=False, fontsize=10)
fig.tight_layout()
plt.show()
held_stuck = data[data.event.eq(2)]
frozen_share = (held_stuck.call == 1).mean()
named_tank = held_stuck.quiet_tank.map(TANK_NAME).value_counts().idxmax()
learn(
    "What we learn: a frozen gauge is the one that stops moving while the other tanks "
    f"keep changing. On this held-out freeze, the still gauge is **{named_tank}**. "
    f"The model calls **{frozen_share:.0%}** of those seconds a frozen gauge, "
    "and it never calls them a noisy gauge. The first seconds stay quiet in the call "
    "because the 20-second window still contains the moving readings from just before."
)

# COMMAND ----------

# DBTITLE 1,A gauge that gets noisy
noisy = raw[raw.fault_id.eq(13)]
start, end = float(noisy.t.min()), float(noisy.t.max())
view = raw[(raw.t >= start - 40) & (raw.t <= end + 40)]
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.axvspan(start, end, color=AMBER, alpha=0.15)
for column, color in zip(TANKS, (BLUE, AMBER, GREEN)):
    ax.plot(view.t, view[column], color=color, lw=1.5, label=TANK_NAME[column])
style_ax(ax, "Tank 2's gauge starts jittering. The other two stay smooth.", "Seconds", "Measured level")
ax.legend(frameon=False, fontsize=10)
fig.tight_layout()
plt.show()
held_noise = data[data.event.eq(13)]
noise_share = (held_noise.call == 2).mean()
loud_tank = held_noise.loud_tank.map(TANK_NAME).value_counts().idxmax()
learn(
    "What we learn: a noisy gauge is the one that jitters while the other two stay calm. "
    f"On this held-out burst, the jittery gauge is **{loud_tank}**. "
    f"The model calls **{noise_share:.0%}** of those seconds a noisy gauge. "
    "This plant is simulated. The picture is here so a leak, which moves all three tanks "
    "together, is not mistaken for one broken gauge."
)

# COMMAND ----------

# DBTITLE 1,A leak moves every tank
leak = raw[raw.fault_id.eq(0)]
start, end = float(leak.t.min()), float(leak.t.max())
view = raw[(raw.t >= start - 40) & (raw.t <= end + 40)]
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.axvspan(start, end, color=BLUE, alpha=0.12)
for column, color in zip(TANKS, (BLUE, AMBER, GREEN)):
    ax.plot(view.t, view[column], color=color, lw=2, label=TANK_NAME[column])
style_ax(ax, "A leak pulls all three levels down together.", "Seconds", "Measured level")
ax.legend(frameon=False, fontsize=10)
fig.tight_layout()
plt.show()
held_leak = data[data.event.eq(0)]
leak_blamed = (held_leak.call > 0).mean()
learn(
    "What we learn: a real leak does not single out one gauge. "
    "All three measured levels fall together. "
    f"On this held-out leak we blame a gauge on **{leak_blamed:.0%}** of the seconds. "
    "The same is true of a clog and a weak pump: the tanks move as a group, "
    "so the call stays on the plant, not on one sensor."
)

# COMMAND ----------

# DBTITLE 1,One gauge against the other two
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, event_id, column, color, title, ylabel in (
    (axes[0], 2, "quiet", RED, "The stillest gauge goes quiet", "How quiet the stillest gauge is"),
    (axes[1], 13, "loud", AMBER, "The noisiest gauge stands out", "How loud the noisiest gauge is"),
):
    block = raw[raw.fault_id.eq(event_id)]
    start, end = float(block.t.min()), float(block.t.max())
    window = data[(data.time >= start - 40) & (data.time <= end + 40)]
    ax.axvspan(start, end, color=color, alpha=0.12)
    ax.plot(window.time, window[column], color=color, lw=2)
    style_ax(ax, title, "Seconds", ylabel)
fig.tight_layout()
plt.show()
learn(
    "What we learn: the model is comparing the three gauges with each other. "
    "A frozen gauge is much quieter than the other two, so the left line drops. "
    "A noisy gauge is much louder than the other two, so the right line jumps. "
    "A leak moves all three by similar amounts, so neither line stands out, "
    "and we do not call it a broken gauge."
)

# COMMAND ----------

# DBTITLE 1,Held-out faults the model never saw
pieces = []
for event_id, group in data[data.event.isin(TEST_EVENTS)].groupby("event"):
    pieces.append(
        {
            "name": PLAIN[group.kind.iloc[0]],
            "blamed": float((group.call > 0).mean()),
        }
    )
for label, block in (
    ("Normal stretch", data[data.kind.eq("normal") & data.time.between(460, 540)]),
    ("Another normal stretch", data[data.kind.eq("normal") & data.time.between(3180, 3290)]),
):
    pieces.append({"name": label, "blamed": float((block.call > 0).mean())})
summary = pd.DataFrame(pieces).sort_values("blamed", ascending=True)

fig, ax = plt.subplots(figsize=(8, 5.5))
colors = [RED if share >= 0.5 else GREEN for share in summary.blamed]
ax.barh(np.arange(len(summary)), summary.blamed, color=colors)
ax.set_yticks(np.arange(len(summary)), summary.name)
ax.set_xlim(0, 1)
style_ax(
    ax,
    "Red means we blamed one gauge. Green means we did not.",
    "Share of seconds",
    "Longest bars at the top",
)
fig.tight_layout()
plt.show()

by_name = dict(zip(summary.name, summary.blamed))
learn(
    "What we learn: the long red bars are the frozen gauge and the noisy gauge, "
    "and both were held out of training. "
    f"We blame a gauge on **{by_name['Frozen gauge']:.0%}** of the frozen seconds and "
    f"**{by_name['Noisy gauge']:.0%}** of the noisy seconds. "
    "The leak, the clog, and the weak pump move the tanks together, so they stay green: "
    "we do not call a real process problem a broken gauge. "
    f"The small bias stays green too (**{by_name['Biased gauge']:.0%}** of its seconds get blamed). "
    "On this simulated plant that offset sits inside normal drift, so this file does not "
    "prove we can see a tiny bias. Real car data, with the repair date next to the reading, "
    "is what it would take to learn that."
)
print("Share of held-out seconds where we blamed one gauge")
for name, share in summary.sort_values("blamed", ascending=False).itertuples(index=False):
    print(f"{name:24} {share:5.0%}")