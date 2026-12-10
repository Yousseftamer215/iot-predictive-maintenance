"""
Synthetic IoT Predictive-Maintenance dataset generator.

Simulates a fleet of industrial machines sending hourly sensor readings.
Each machine:
  * has static attributes (type, manufacturer, site, age, maintenance policy)
  * receives scheduled preventive maintenance (resets wear)
  * fails according to a hazard that grows with age and time since maintenance
  * shows a failure-type-specific degradation signature 24-96 h before failing
    (overheating -> temperature, bearing wear -> vibration/rpm,
     pressure leak -> pressure, electrical -> voltage/current)

Target: failure_within_24h = 1 if the machine fails within the next 24 hours.

Data quality issues are injected on purpose (missing values, sensor dropouts,
outliers / spikes, a few duplicated rows) so the EDA and cleaning steps have
real work to do.

Output: data/raw/part-XXXXX.parquet, one file per chunk of machines, written
incrementally so memory stays flat. Generation stops when the dataset on disk
reaches --target-gb.

Usage:
    python generate_data.py                  # default 3.3 GB
    python generate_data.py --target-gb 0.2  # quick small run
"""
import argparse
import os
import shutil
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# --------------------------------------------------------------------------
# Fleet configuration
# --------------------------------------------------------------------------
MACHINE_TYPES = {
    #            share  base_hazard  temp  vib   pres   rpm    current
    "pump":       (0.35, 1 / 1900, 62.0, 2.2, 110.0, 1750, 18.0),
    "compressor": (0.25, 1 / 1500, 75.0, 3.0, 145.0, 2950, 32.0),
    "turbine":    (0.15, 1 / 1300, 88.0, 3.8, 175.0, 3600, 55.0),
    "motor":      (0.25, 1 / 2300, 55.0, 1.6,  95.0, 1450, 12.0),
}
MANUFACTURERS = ["Siemens-like", "ABB-like", "GE-like", "Bosch-like", "Generic"]
MANUF_FACTOR = np.array([0.90, 0.95, 1.00, 0.92, 1.25])   # hazard multiplier
SITES = ["Cairo", "Alexandria", "Giza", "Suez", "Aswan"]
SITE_AMBIENT = np.array([24.0, 21.0, 24.5, 25.0, 29.0])    # mean ambient degC
SITE_HUMIDITY = np.array([45.0, 65.0, 47.0, 55.0, 30.0])   # mean humidity %
FAILURE_TYPES = ["overheating", "bearing_wear", "pressure_leak", "electrical"]

START = np.datetime64("2024-01-01T00:00:00")
HOURS = 24 * 365 * 2          # 2 years of hourly data per machine
MACHINES_PER_CHUNK = 100      # 100 x 17,520 = 1.75 M rows per file
LABEL_HORIZON = 24            # predict failure within the next 24 h


def simulate_chunk(rng: np.random.Generator, first_id: int, n: int) -> pd.DataFrame:
    T = HOURS
    type_names = list(MACHINE_TYPES)
    shares = np.array([MACHINE_TYPES[t][0] for t in type_names])

    # ---------------- static attributes ----------------
    mtype = rng.choice(len(type_names), size=n, p=shares)
    manuf = rng.choice(len(MANUFACTURERS), size=n, p=[0.2, 0.2, 0.2, 0.2, 0.2])
    site = rng.integers(0, len(SITES), size=n)
    age0 = rng.gamma(shape=2.5, scale=3.0, size=n).clip(0.2, 30)       # years at start
    pm_interval = rng.choice([500, 720, 1000, 1500, 2200], size=n,     # hours between PM
                             p=[0.15, 0.30, 0.25, 0.20, 0.10])
    base_h = np.array([MACHINE_TYPES[type_names[t]][1] for t in mtype])
    base_h = base_h * MANUF_FACTOR[manuf] * (0.6 + 0.06 * age0)

    # ---------------- event simulation (hour by hour, vectorised over machines) ----
    hsm = rng.integers(0, pm_interval)          # hours since maintenance at t=0
    next_pm = pm_interval - hsm + rng.integers(-48, 48, size=n)
    cooldown = np.zeros(n, dtype=np.int32)       # no new failure right after one
    hsm_mat = np.empty((n, T), dtype=np.int32)
    maint_mat = np.zeros((n, T), dtype=np.int8)  # 1 = maintenance performed this hour
    fail_mat = np.zeros((n, T), dtype=np.int8)
    unif = rng.random((n, T), dtype=np.float32)

    for t in range(T):
        hsm_mat[:, t] = hsm
        h = base_h * (1.0 + (hsm / 900.0) ** 2)
        fails = (unif[:, t] < h) & (cooldown == 0)
        pm = (next_pm <= 0) & ~fails
        fail_mat[fails, t] = 1
        maint_mat[pm | fails, t] = 1             # failures trigger corrective maintenance
        hsm = np.where(pm | fails, 0, hsm + 1)
        next_pm = np.where(pm | fails, pm_interval + rng.integers(-48, 48, size=n), next_pm - 1)
        cooldown = np.where(fails, 120, np.maximum(cooldown - 1, 0))

    # ---------------- degradation signatures & labels ----------------
    deg = np.zeros((4, n, T), dtype=np.float32)   # one layer per failure type
    label = np.zeros((n, T), dtype=np.int8)
    ftype_mat = np.full((n, T), -1, dtype=np.int8)
    mi, ti = np.nonzero(fail_mat)
    for m, t in zip(mi, ti):
        ft = rng.choice(4, p=[0.30, 0.35, 0.20, 0.15])
        ftype_mat[m, t] = ft
        w = int(rng.integers(24, 97))            # degradation window length (h)
        s = max(0, t - w)
        ramp = np.linspace(0, 1, t - s + 1, dtype=np.float32) ** 2
        deg[ft, m, s:t + 1] = np.maximum(deg[ft, m, s:t + 1], ramp)
        # weak cross-effects: any failure makes the machine run a little rough
        for other in range(4):
            if other != ft:
                deg[other, m, s:t + 1] = np.maximum(deg[other, m, s:t + 1], 0.15 * ramp)
        label[m, max(0, t - LABEL_HORIZON + 1):t + 1] = 1

    # ---------------- sensor generation ----------------
    hours = np.arange(T, dtype=np.float32)
    day_cycle = np.sin(2 * np.pi * (hours % 24) / 24 - np.pi / 2)        # (T,)
    year_cycle = np.sin(2 * np.pi * hours / (24 * 365) - np.pi / 2)      # (T,)
    params = np.array([MACHINE_TYPES[type_names[t]][2:] for t in mtype], dtype=np.float32)
    b_temp, b_vib, b_pres, b_rpm, b_cur = (params[:, i:i + 1] for i in range(5))
    age = (age0[:, None] + hours[None, :] / (24 * 365)).astype(np.float32)
    wear = (hsm_mat / 1000.0).astype(np.float32)
    d_heat, d_bear, d_leak, d_elec = deg

    ambient = (SITE_AMBIENT[site][:, None] + 7 * year_cycle[None, :] + 4 * day_cycle[None, :]
               + rng.normal(0, 1.0, (n, T))).astype(np.float32)
    humidity = (SITE_HUMIDITY[site][:, None] - 8 * year_cycle[None, :] - 6 * day_cycle[None, :]
                + rng.normal(0, 4.0, (n, T))).clip(5, 100).astype(np.float32)
    # operating load: shift pattern (busier 08:00-20:00), weekly dip
    weekday = ((hours // 24) % 7)[None, :]
    load = (65 + 15 * (np.abs((hours % 24) - 14) < 6)[None, :] - 10 * (weekday >= 5)
            + rng.normal(0, 7, (n, T))).clip(5, 100).astype(np.float32)

    temperature = (b_temp + 0.25 * (ambient - 25) + 0.12 * (load - 65) + 3.0 * wear
                   + 0.15 * age + 18 * d_heat + 4 * d_bear + rng.normal(0, 1.8, (n, T)))
    vibration = (b_vib * (1 + 0.02 * age) + 0.6 * wear + 0.01 * (load - 65)
                 + 4.0 * d_bear + 0.5 * d_leak
                 + rng.lognormal(-1.6, 0.5, (n, T)) * (1 + 3 * d_bear))
    pressure = (b_pres + 0.15 * (load - 65) - 2.0 * wear - 25 * d_leak
                + rng.normal(0, 3.0, (n, T)) * (1 + 2 * d_leak))
    rpm = (b_rpm * (0.85 + 0.003 * load) - 0.06 * b_rpm * d_bear
           + rng.normal(0, 0.008, (n, T)) * b_rpm * (1 + 4 * d_bear))
    voltage = (400 + rng.normal(0, 3.0, (n, T)) * (1 + 5 * d_elec) - 12 * d_elec)
    current = (b_cur * (0.6 + 0.006 * load) * (1 + 0.25 * d_elec + 0.1 * d_heat)
               + rng.normal(0, 0.6, (n, T)))
    lubricant = (100 - 35 * np.minimum(wear / 2.0, 1.0) - 10 * d_bear - 8 * d_heat
                 + rng.normal(0, 1.5, (n, T))).clip(0, 100)
    err_lambda = 0.05 + 0.35 * (d_heat + d_bear + d_leak + d_elec)
    error_count = rng.poisson(err_lambda).astype(np.int16)

    sensors = {
        "temperature": temperature, "vibration": vibration, "pressure": pressure,
        "rpm": rpm, "voltage": voltage, "current": current,
        "lubricant_level": lubricant, "ambient_temp": ambient, "humidity": humidity,
        "operating_load": load,
    }
    sensors = {k: v.astype(np.float64) for k, v in sensors.items()}

    # ---------------- data-quality issues ----------------
    for k, v in sensors.items():
        # random missing values (~1-3 % depending on sensor)
        v[rng.random((n, T)) < rng.uniform(0.01, 0.03)] = np.nan
        # outliers / spikes (~0.1 %)
        spikes = rng.random((n, T)) < 0.001
        v[spikes] = v[spikes] * rng.choice([-1.0, 3.0, 5.0, 0.0], size=spikes.sum())
    # sensor dropouts: a few machines lose temperature+vibration for hours at a time
    for m in rng.choice(n, size=max(1, n // 20), replace=False):
        s = int(rng.integers(0, T - 200))
        L = int(rng.integers(6, 200))
        sensors["temperature"][m, s:s + L] = np.nan
        sensors["vibration"][m, s:s + L] = np.nan
    # sensors are stored at full float64 precision, as delivered by the devices

    # ---------------- assemble long-format DataFrame ----------------
    ids = np.array([f"M{first_id + i:05d}" for i in range(n)])
    ts = START + np.arange(T).astype("timedelta64[h]")
    df = pd.DataFrame({
        "machine_id": np.repeat(ids, T),
        "timestamp": np.tile(ts, n).astype("datetime64[us]"),
        "machine_type": np.repeat(np.array(type_names)[mtype], T),
        "manufacturer": np.repeat(np.array(MANUFACTURERS)[manuf], T),
        "site": np.repeat(np.array(SITES)[site], T),
        "machine_age_years": np.round(age.ravel(), 3),
        "pm_interval_hours": np.repeat(pm_interval, T).astype(np.int32),
        **{k: v.ravel() for k, v in sensors.items()},
        "error_count": error_count.ravel(),
        "hours_since_maintenance": hsm_mat.ravel(),
        "maintenance_count": np.cumsum(maint_mat, axis=1, dtype=np.int32).ravel(),
        "maintenance_event": maint_mat.ravel(),
        "failure_count_to_date": (np.cumsum(fail_mat, axis=1, dtype=np.int32) - fail_mat).ravel(),
        "failure": fail_mat.ravel(),
        "failure_type": pd.Categorical.from_codes(ftype_mat.ravel(), FAILURE_TYPES).astype(object),
        "failure_within_24h": label.ravel(),
    })
    # ~0.05 % duplicated rows (e.g. message re-sent by the gateway)
    dup = df.sample(frac=0.0005, random_state=int(rng.integers(1e9)))
    df = pd.concat([df, dup], ignore_index=True)
    return df


def dir_size_gb(path: str) -> float:
    return sum(e.stat().st_size for e in os.scandir(path) if e.is_file()) / 1024 ** 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-gb", type=float, default=3.3)
    ap.add_argument("--out", default=os.path.join("data", "raw"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if os.path.exists(args.out):
        shutil.rmtree(args.out)
    os.makedirs(args.out)
    rng = np.random.default_rng(args.seed)

    t0, chunk, rows, pos = time.time(), 0, 0, 0
    while dir_size_gb(args.out) < args.target_gb:
        tc = time.time()
        df = simulate_chunk(rng, first_id=chunk * MACHINES_PER_CHUNK, n=MACHINES_PER_CHUNK)
        table = pa.Table.from_pandas(df, preserve_index=False)
        pq.write_table(table, os.path.join(args.out, f"part-{chunk:05d}.parquet"),
                       compression="snappy", row_group_size=500_000)
        rows += len(df)
        pos += int(df["failure_within_24h"].sum())
        chunk += 1
        print(f"chunk {chunk:3d}: {len(df):,} rows, {time.time() - tc:5.1f}s | "
              f"total {rows:,} rows, {dir_size_gb(args.out):.2f} GB", flush=True)
        del df, table

    print("\n=== DONE ===")
    print(f"files            : {chunk}")
    print(f"machines         : {chunk * MACHINES_PER_CHUNK:,}")
    print(f"rows             : {rows:,}")
    print(f"positive rate    : {pos / rows:.3%} (failure_within_24h)")
    print(f"size on disk     : {dir_size_gb(args.out):.2f} GB  ({args.out})")
    print(f"elapsed          : {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
