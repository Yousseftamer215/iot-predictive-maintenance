"""The streaming features must equal the batch features that the Phase 1 model was trained on."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "spark"))
from features import NUM_FEATURES, add_features, empty_state, pack_state, unpack_state  # noqa: E402

RAW, FEATURES = ROOT / "data" / "raw" / "part-00000.parquet", ROOT / "data" / "features_sampled"
pytestmark = pytest.mark.skipif(not RAW.exists() or not FEATURES.exists(),
                                reason="needs the Phase 1 data (generate_data.py + phase1.ipynb)")


def test_streaming_features_match_phase1():
    medians = json.load(open(ROOT / "models" / "phase2_metadata.json"))["medians"]
    raw = pd.read_parquet(RAW)
    machines = sorted(raw["machine_id"].unique())[:4]
    rng = np.random.default_rng(0)
    parts = []
    for machine in machines:
        rows = raw[raw["machine_id"] == machine].sort_values("timestamp", kind="stable").reset_index(drop=True)
        state, start = empty_state(), 0
        while start < len(rows):                         # feed micro-batches of random size
            size = int(rng.integers(1, 400))
            out, state = add_features(rows.iloc[start:start + size], state, medians)
            state = unpack_state(pack_state(state))      # as Spark does between triggers
            parts.append(out)
            start += size
    streamed = pd.concat(parts).set_index(["machine_id", "timestamp"])
    assert streamed.index.is_unique                      # duplicated messages were removed

    batch = pd.read_parquet(FEATURES, filters=[("machine_id", "in", machines)])
    batch["timestamp"] = pd.to_datetime(batch["timestamp"], utc=True).dt.tz_localize(None)
    batch = batch.set_index(["machine_id", "timestamp"])
    assert len(batch) > 3000
    both = streamed.loc[batch.index, NUM_FEATURES]
    for c in NUM_FEATURES:
        np.testing.assert_allclose(both[c], batch[c].astype("float64"), rtol=1e-6, atol=1e-6, err_msg=c)
