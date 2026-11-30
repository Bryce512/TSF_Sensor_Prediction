# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
!pip install numpy pandas lightgbm scikit-learn matplotlib

# COMMAND ----------

# DBTITLE 1,A bad sensor versus a bad motor
import os
import glob
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from sklearn.model_selection import StratifiedKFold

# Public processed flights from RflyMAD. Each file is one flight.
# The fault is named in the filename. These flights are simulated.
# A consumer car is not in this folder.
DATA_DIR = os.environ.get("RFLY_DIR", "/Volumes/workspace/bronze/raw_data/RflyMAD/")
BLUE = "#1f4e79"
GREEN = "#548235"
AMBER = "#c45911"
RED = "#c00000"
LABEL = {"00": "healthy", "01": "motor", "10": "sensor"}
SENSORS = {
    "gyro_x": "_sensor_combined_0_gyro_rad[0]",
    "gyro_y": "_sensor_combined_0_gyro_rad[1]",
    "gyro_z": "_sensor_combined_0_gyro_rad[2]",
    "accel_x": "_sensor_combined_0_accelerometer_m_s2[0]",
    "accel_y": "_sensor_combined_0_accelerometer_m_s2[1]",
    "accel_z": "_sensor_combined_0_accelerometer_m_s2[2]",
    "baro_alt": "_vehicle_air_data_0_baro_alt_meter",
    "baro_temp": "_vehicle_air_data_0_baro_temp_celcius",
    "baro_p": "_vehicle_air_data_0_baro_pressure_pa",
    "mag_x": "_vehicle_magnetometer_0_magnetometer_ga[0]",
    "mag_y": "_vehicle_magnetometer_0_magnetometer_ga[1]",
    "mag_z": "_vehicle_magnetometer_0_magnetometer_ga[2]",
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


def flight_features(path):
    """Level, slope, and jitter of the onboard sensors. Motor speed is left out."""
    frame = pd.read_csv(path, usecols=list(SENSORS.values()))
    name = os.path.basename(path)
    digits = name.replace("Case_", "").replace(".csv", "")
    feat = {"case": name, "label": LABEL[digits[2:4]]}
    for short, column in SENSORS.items():
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(float)
        values = np.nan_to_num(values)
        clock = np.arange(len(values), dtype=float)
        clock -= clock.mean()
        denom = float(np.dot(clock, clock)) or 1.0
        feat[f"{short}_std"] = float(values.std())
        feat[f"{short}_slope"] = float(np.dot(clock, values) / denom)
        feat[f"{short}_jitter"] = float(np.diff(values).std()) if len(values) > 1 else 0.0
    return feat


paths = sorted(glob.glob(os.path.join(DATA_DIR, "Case_*.csv")))
flights = pd.DataFrame([flight_features(path) for path in paths])
print(f"Loaded {len(flights)} flights.")
print(flights.label.value_counts().to_dict())

# COMMAND ----------

# DBTITLE 1,Score every flight with a model that never saw it
names = ["healthy", "motor", "sensor"]
code = {name: i for i, name in enumerate(names)}
y = flights.label.map(code).to_numpy()
features = [c for c in flights.columns if c not in ("case", "label")]
held_out = np.zeros((len(flights), 3))
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for fold, (train_idx, test_idx) in enumerate(folds.split(flights, y)):
    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=4,
        colsample_bytree=0.8,
        random_state=42 + fold,
        verbose=-1,
    )
    model.fit(flights.iloc[train_idx][features], y[train_idx])
    held_out[test_idx] = model.predict_proba(flights.iloc[test_idx][features])

called = held_out.argmax(1)
print("Each flight was scored by a model that did not train on that flight.")
print(f"{'We said':>12} {'Right':>8} {'Called':>8}")
for i, name in enumerate(names):
    spoke = called == i
    right = int((y[spoke] == i).sum())
    print(f"{name:>12} {right:8} {int(spoke.sum()):8}")

# COMMAND ----------

# DBTITLE 1,One flight of each kind
ACCEL = "_sensor_combined_0_accelerometer_m_s2[2]"


def typical_flight(label_code):
    """A middling flight the model got right, not the easiest one."""
    correct = np.flatnonzero((y == label_code) & (called == label_code))
    scores = held_out[correct, label_code]
    return flights.iloc[correct[int(np.argsort(scores)[len(scores) // 2])]].case


examples = [typical_flight(i) for i in range(3)]
fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=False)
panel_color = {"healthy": GREEN, "motor": AMBER, "sensor": RED}
for ax, case, truth in zip(axes, examples, names):
    frame = pd.read_csv(os.path.join(DATA_DIR, case), usecols=[ACCEL])
    series = pd.to_numeric(frame[ACCEL], errors="coerce").to_numpy(float)
    ax.plot(series, color=panel_color[truth], lw=1)
    style_ax(ax, f"A {truth} flight the model called correctly", "Reading number", "Vertical acceleration")
fig.tight_layout()
plt.show()
learn(
    "What we learn: one wiggle on a single chart is not the call. "
    "Each flight is a whole recording from the gyro, the accelerometer, the barometer, "
    "and the magnetometer. The model reads how much each one wanders and which way it drifts. "
    "These three flights are ones it got right: a healthy flight, a motor fault, and a sensor fault. "
    "Motor speed is not in the chart and not in the model, so a motor fault has to show up "
    "in the other sensors."
)

# COMMAND ----------

# DBTITLE 1,What the call actually was
fig, ax = plt.subplots(figsize=(8, 4.8))
x = np.arange(3)
width = 0.24
colors = {"healthy": GREEN, "motor": AMBER, "sensor": RED}
for j, truth in enumerate(names):
    heights = [int(((called == i) & (y == j)).sum()) for i in range(3)]
    ax.bar(x + (j - 1) * width, heights, width, color=colors[truth], label=f"Actually {truth}")
ax.set_xticks(x, [f"We said {name}" for name in names])
style_ax(ax, "Held-out flights: a sensor call is usually a sensor", "", "Flights")
ax.legend(frameon=False, fontsize=10)
fig.tight_layout()
plt.show()

sensor_calls = int((called == 2).sum())
sensor_right = int(((called == 2) & (y == 2)).sum())
motor_calls = int((called == 1).sum())
motor_right = int(((called == 1) & (y == 1)).sum())
healthy_calls = int((called == 0).sum())
healthy_right = int(((called == 0) & (y == 0)).sum())
sensor_caught = int(((y == 2) & (called == 2)).sum())
motor_caught = int(((y == 1) & (called == 1)).sum())
learn(
    "What we learn: when the model says a **sensor** is at fault, "
    f"**{sensor_right} of {sensor_calls}** flights really are a sensor fault. "
    f"It catches **{sensor_caught} of 48** sensor flights. "
    f"When it says the **motor**, **{motor_right} of {motor_calls}** are a motor fault, "
    f"and it catches **{motor_caught} of 48**. "
    f"A healthy call is right **{healthy_right} of {healthy_calls}** times. "
    "The misses on the motor call are mostly healthy flights, so a motor warning "
    "still needs a person to look. "
    "These are simulated multicopter flights, not consumer cars. "
    "Motor speed was left out of the features, because that reading would give away a motor fault. "
    "The same check on a car needs the sensor log saved next to the repair date. "
    "That paired data is what the funding would collect."
)

# COMMAND ----------

# DBTITLE 1,The short list, sensor against motor
sensor_order = np.argsort(held_out[:, 2])[::-1]
motor_order = np.argsort(held_out[:, 1])[::-1]
ks = [10, 20, 30]
sensor_hits = [int((y[sensor_order[:k]] == 2).sum()) for k in ks]
motor_hits = [int((y[motor_order[:k]] == 1).sum()) for k in ks]

fig, ax = plt.subplots(figsize=(8, 4.5))
x = np.arange(3)
width = 0.36
ax.bar(x - width / 2, sensor_hits, width, color=RED, label="Flights we were most sure had a sensor fault")
ax.bar(x + width / 2, motor_hits, width, color=AMBER, label="Flights we were most sure had a motor fault")
ax.set_xticks(x, [f"Top {k}" for k in ks])
style_ax(ax, "A sensor warning stays cleaner than a motor warning", "", "Flights that really had that fault")
ax.legend(frameon=False, fontsize=10)
fig.tight_layout()
plt.show()
learn(
    "What we learn: the flights we are most sure about are the right place to look. "
    f"The top 10 sensor calls are **{sensor_hits[0]} of 10** real sensor faults, "
    f"and the top 20 are **{sensor_hits[1]} of 20**. "
    f"The top 10 motor calls are **{motor_hits[0]} of 10** real motor faults. "
    "A sensor fault changes the gauge itself, so the short list is almost pure. "
    "A motor fault has to be inferred from the other sensors, so a few healthy flights "
    "still sit near the top of that list."
)
for k, sensor_hit, motor_hit in zip(ks, sensor_hits, motor_hits):
    print(f"Top {k}: sensor list {sensor_hit} real, motor list {motor_hit} real.")

# COMMAND ----------

# DBTITLE 1,The 30 flights we were most sure had a sensor fault
top = flights.iloc[sensor_order[:30]].copy()
top["score"] = held_out[sensor_order[:30], 2]
top["is_sensor"] = y[sensor_order[:30]] == 2
top = top.sort_values("score", ascending=True)
colors = [RED if flag else GREEN for flag in top.is_sensor]
fig, ax = plt.subplots(figsize=(8, 7))
ax.barh(np.arange(len(top)), top.score, color=colors)
style_ax(
    ax,
    "Red is a real sensor fault. Green is not.",
    "How sure the model was",
    "Most sure at the top",
)
ax.set_yticks([])
ax.set_xlim(0, 1)
fig.tight_layout()
plt.show()
misses = int((~top.is_sensor).sum())
learn(
    "What we learn: these are the 30 flights the model was most sure had a bad sensor, "
    "sorted from the most sure at the top. "
    f"**{int(top.is_sensor.sum())} of 30** are really a sensor fault. "
    f"The green bars, **{misses}** of them, are flights that were something else. "
    "A random 10 of these 144 flights would include only about 3 sensor faults."
)

# COMMAND ----------

# DBTITLE 1,The 30 flights we were most sure had a motor fault
top_motor = flights.iloc[motor_order[:30]].copy()
top_motor["score"] = held_out[motor_order[:30], 1]
top_motor["is_motor"] = y[motor_order[:30]] == 1
top_motor = top_motor.sort_values("score", ascending=True)
colors = [RED if flag else GREEN for flag in top_motor.is_motor]
fig, ax = plt.subplots(figsize=(8, 7))
ax.barh(np.arange(len(top_motor)), top_motor.score, color=colors)
style_ax(
    ax,
    "Red is a real motor fault. Green is not.",
    "How sure the model was",
    "Most sure at the top",
)
ax.set_yticks([])
ax.set_xlim(0, 1)
fig.tight_layout()
plt.show()
motor_misses = int((~top_motor.is_motor).sum())
learn(
    "What we learn: the motor list is the less pure of the two. "
    f"**{int(top_motor.is_motor.sum())} of these 30** are really a motor fault. "
    f"The other **{motor_misses}** are green: the model was sure, and it was wrong, "
    "almost always on a healthy flight. "
    "That is why a motor warning is a reason to look, not a reason to replace the part. "
    "These flights are simulated. Real consumer cars, with the reading saved next to the "
    "repair date, are the data this check still needs."
)