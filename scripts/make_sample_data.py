"""
Make a fully synthetic reverse osmosis (RO) plant dataset for the demo.

No values come from any real plant. The shapes follow a typical RO plant:
a daily cycle, short flushes every few hours, slow membrane fouling, and a
cleaning stop that brings performance back. Noise is kept low on purpose so
the data reads as synthetic.
"""
import sys
import numpy as np
import pandas as pd

rng = np.random.default_rng(20241216)
start = pd.Timestamp("2024-06-01 00:00:00")
t = pd.date_range(start, start + pd.Timedelta(days=30), freq="1min", inclusive="left")
n = len(t)
minutes = np.arange(n)
day_of_month = minutes / 1440

# Operating state. Produce most of the time, a 10-minute flush every 6 hours,
# and one 8-hour cleaning stop (offline) on day 15.
state = np.full(n, "produce", dtype=object)
mode = np.full(n, 101)
produce_codes = [101, 102, 103, 104, 105, 106]
flush_codes = [201, 202, 203, 204, 205, 206]
for k, block_start in enumerate(range(0, n, 6 * 60)):
    mode[block_start:block_start + 6 * 60] = produce_codes[k % len(produce_codes)]
for k, flush_start in enumerate(range(6 * 60, n, 6 * 60)):
    mode[flush_start:flush_start + 10] = flush_codes[k % len(flush_codes)]
    state[flush_start:flush_start + 10] = "flush"
clean = slice(15 * 1440 + 8 * 60, 15 * 1440 + 16 * 60)
mode[clean] = 0
state[clean] = "offline"

# Slow fouling: rises from 0 to 1 over each half of the month, reset by cleaning.
clean_end = clean.stop
fouling = np.where(
    minutes < clean.start,
    minutes / clean.start,
    np.clip((minutes - clean_end) / (n - clean_end), 0, None),
)
day = np.sin(2 * np.pi * (minutes / 1440 - 0.25))   # low at night, high mid-afternoon
week = np.sin(2 * np.pi * day_of_month / 7)         # gentle weekly swing in feed water

def noise(scale):
    return rng.normal(0, scale, n)

feed_cond = 5000 + 150 * day + 80 * week + noise(10)
feed_flow = 56 + 1.2 * day + noise(0.25)
recovery = 0.45 - 0.04 * fouling + noise(0.002)
perm_flow = feed_flow * recovery
rejection = 0.982 - 0.006 * fouling + noise(0.0003)
perm_cond = feed_cond * (1 - rejection)
conc_cond = feed_cond * (1 - (1 - rejection) * recovery) / (1 - recovery)
ph = 7.4 + 0.08 * day + noise(0.01)

flush = state == "flush"
feed_flow[flush] = 5.0 + noise(0.2)[flush]
perm_flow[flush] = 0.0
perm_cond[flush] = 400 + noise(5)[flush]
conc_cond[flush] = feed_cond[flush] * 1.1

off = state == "offline"
feed_flow[off] = 0.0
perm_flow[off] = 0.0
perm_cond[off] = 180 + noise(3)[off]
conc_cond[off] = feed_cond[off] * 1.02

# Two short sensor spikes, useful for anomaly questions.
for spike_day in (6, 23):
    s = spike_day * 1440 + 13 * 60
    perm_cond[s:s + 5] *= 3

df = pd.DataFrame({
    "time_stamp": t.strftime("%Y-%m-%d %H:%M:%S"),
    "mode": mode,
    "feed_flow_rate": feed_flow.round(2),
    "perm_flow": np.clip(perm_flow, 0, None).round(2),
    "feed_conductivity": feed_cond.round(1),
    "perm_conductivity": perm_cond.round(1),
    "conc_conductivity": conc_cond.round(1),
    "raw_pH": ph.round(2),
})
df.to_csv(sys.argv[1], index=False)
print(len(df), "rows")
print(df.describe().T.to_string())
