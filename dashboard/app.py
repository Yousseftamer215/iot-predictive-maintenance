"""Real-time maintenance dashboard. Reads MongoDB and refreshes itself every 2 seconds."""
import json
import os
from datetime import timedelta

import altair as alt
import pandas as pd
import streamlit as st
from pymongo import DESCENDING, MongoClient

REFRESH = "2s"
META = json.load(open(os.environ.get("PHASE2_METADATA", "/app/phase2_metadata.json")))
BLUE, RED, INK, INK2, GRID, AXIS = "#257de0", "#dc3c3d", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
HIGH_RISK = 0.5
MODE = {"overheating": "Overheating", "bearing_wear": "Bearing wear",
        "pressure_leak": "Pressure leak", "electrical": "Electrical fault"}
PRIORITY = {"P1": "🔴 P1", "P2": "🟠 P2", "P3": "🟡 P3"}
UNITS = {"temperature": "°C", "vibration": "mm/s", "pressure": "bar", "rpm": "rpm", "voltage": "V",
         "current": "A", "lubricant_level": "%"}
PREVENTION = {
    "overheating": "Add cooling-circuit cleaning to every scheduled service and check fans before summer.",
    "bearing_wear": "Keep spare bearings in stock and shorten the lubrication interval.",
    "pressure_leak": "Keep seal kits in stock and add a pressure test to every scheduled service.",
    "electrical": "Plan a thermographic check of terminals and monitor the supply voltage.",
}

st.set_page_config(page_title="Predictive maintenance", page_icon="🛠️", layout="wide")
# keep the page steady: by default Streamlit fades everything while it refreshes
st.html("<style>[data-stale='true'] {opacity: 1 !important; transition: none !important}"
        ".block-container {padding-top: 2.5rem} h1 {font-size: 2rem !important} h3 {font-size: 1.25rem !important}"
        "[data-testid='stMetricValue'] {font-size: 1.6rem}"
        "[data-testid='stMetric'] * {white-space: normal !important; text-overflow: clip !important}</style>")


@st.cache_resource
def database():
    uri = os.environ.get("MONGO_URI", "mongodb://mongodb:27017")
    return MongoClient(uri, serverSelectionTimeoutMS=3000)["maintenance"]


db = database()


# ---------------------------------------------------------------- charts
def style(chart, height):
    return (chart.properties(height=height).configure_view(strokeWidth=0)
            .configure_axis(gridColor=GRID, domainColor=AXIS, tickColor=AXIS, labelColor=INK2,
                            titleColor=INK2, titleFontWeight="normal"))


def line(df, y, title, height=220, rule=None, domain=None, fmt=".1f", time="%d %b %H:%M", axis_title=True, ticks=5):
    x = alt.X("timestamp:T", title=None, axis=alt.Axis(format=time, grid=False, tickCount=ticks, labelOverlap=True))
    scale = alt.Scale(domain=domain) if domain else alt.Scale(zero=False)
    base = alt.Chart(df).encode(x=x, y=alt.Y(f"{y}:Q", title=title if axis_title else None, scale=scale, axis=alt.Axis(tickCount=4)))
    near = alt.selection_point(nearest=True, on="pointerover", fields=["timestamp"], empty=False)
    layers = [base.mark_line(color=BLUE, strokeWidth=2, strokeCap="round", strokeJoin="round"),
              base.mark_point(size=80, filled=True, color=BLUE, stroke="white", strokeWidth=2).encode(
                  opacity=alt.condition(near, alt.value(1), alt.value(0)),
                  tooltip=[alt.Tooltip("timestamp:T", title="Time", format=time),
                           alt.Tooltip(f"{y}:Q", title=title, format=fmt)]).add_params(near)]
    if rule is not None:
        at = pd.DataFrame({"y": [rule], "text": ["alert threshold"]})
        layers += [alt.Chart(at).mark_rule(color=RED, strokeWidth=1).encode(y="y:Q"),
                   alt.Chart(at).mark_text(align="left", baseline="bottom", dy=-3, color=INK2)
                   .encode(y="y:Q", x=alt.value(4), text="text:N")]
    return style(alt.layer(*layers), height)


def bars(df, x, y, x_title, fmt=".0f", height=None):
    base = alt.Chart(df).encode(
        y=alt.Y(f"{y}:N", sort=None, title=None, axis=alt.Axis(labelLimit=180, ticks=False)),
        x=alt.X(f"{x}:Q", title=x_title, axis=alt.Axis(tickCount=4),
                scale=alt.Scale(domain=[0, max(float(df[x].max()) * 1.15, 1e-9)])),
        tooltip=[alt.Tooltip(f"{y}:N", title="Group"), alt.Tooltip(f"{x}:Q", title=x_title, format=fmt)])
    chart = (base.mark_bar(color=BLUE, size=16, cornerRadiusEnd=4) +
             base.mark_text(align="left", dx=5, color=INK).encode(text=alt.Text(f"{x}:Q", format=fmt)))
    return style(chart, height or 34 * len(df) + 45)


# ---------------------------------------------------------------- data
def frame(coll, query=None, projection=None, sort=None, limit=0) -> pd.DataFrame:
    cursor = db[coll].find(query or {}, projection)
    if sort:
        cursor = cursor.sort(sort, DESCENDING)
    return pd.DataFrame(list(cursor.limit(limit)))


def scope(site, mtype) -> dict:
    return ({"site": site} if site != "All sites" else {}) | ({"machine_type": mtype} if mtype != "All types" else {})


@st.cache_data(ttl=10, show_spinner=False)
def risk_by(group, query):
    """Share of machine-hours spent above the alert threshold."""
    rows = db.readings.aggregate([
        {"$match": query},
        {"$group": {"_id": f"${group}", "n": {"$sum": 1},
                    "high": {"$sum": {"$cond": [{"$gte": ["$risk", HIGH_RISK]}, 1, 0]}}}}])
    df = pd.DataFrame(list(rows))
    df["share"] = 100 * df["high"] / df["n"]
    return df.rename(columns={"_id": "group"}).sort_values("share", ascending=False)


# ---------------------------------------------------------------- page
st.title("Predictive maintenance: live fleet")
c1, c2, _ = st.columns([1, 1, 2])
site = c1.selectbox("Site", ["All sites", "Alexandria", "Aswan", "Cairo", "Giza", "Suez"])
mtype = c2.selectbox("Machine type", ["All types", "compressor", "motor", "pump", "turbine"])
query = scope(site, mtype)


@st.fragment(run_every=REFRESH)
def headline():
    machines = frame("machines", query, {"risk": 1, "timestamp": 1})
    if machines.empty:
        st.info("Waiting for the first scored readings. Spark needs about a minute to start. "
                "If this stays, choose another site or type, or check `docker compose logs spark`.")
        return
    alerts = frame("alerts", query | {"status": "open"}, {"priority": 1})
    failures = frame("failures", query, {"caught": 1, "lead_hours": 1})
    batch = db.batches.find_one(sort=[("_id", -1)]) or {}
    p1 = int((alerts["priority"] == "P1").sum()) if len(alerts) else 0
    k = st.columns(5)
    k[0].metric("Machines reporting", f"{len(machines)}")
    k[1].metric("Open alerts", f"{len(alerts)}", f"{p1} need action now (P1)", delta_color="off", delta_arrow="off")
    if len(failures):
        caught = int(failures["caught"].sum())
        k[2].metric("Failures predicted in advance", f"{caught} of {len(failures)}")
        k[3].metric("Median warning time", f"{failures['lead_hours'].median():.0f} h" if caught else "–")
    else:
        k[2].metric("Failures predicted in advance", "no failure yet")
        k[3].metric("Median warning time", "–")
    latency = batch.get("latency_s")
    k[4].metric("Sensor-to-dashboard delay", f"{latency:.1f} s" if latency is not None else "–")
    st.caption(f"Simulated time: {machines['timestamp'].max():%d %b %Y, %H:%M} · refreshes every 2 seconds")


headline()
# only the selected view is drawn, so each refresh stays fast
view = st.segmented_control("View", ["Live risk", "Corrective actions", "Insights", "Model and pipeline"],
                            default="Live risk", required=True, label_visibility="collapsed")


@st.fragment(run_every=REFRESH)
def live():
    machines = frame("machines", query)
    if machines.empty:
        return
    now = machines["timestamp"].max()
    left, right = st.columns(2)
    with left:
        st.subheader("Highest failure risk now")
        top = machines.sort_values("risk", ascending=False).head(10)
        top["name"] = top["_id"] + " · " + top["machine_type"] + " · " + top["site"]
        st.altair_chart(bars(top, "risk", "name", "Failure risk score (0 to 1)", ".2f"), width="stretch")
    with right:
        st.subheader("Machines above the alert threshold, last 72 h")
        rows = db.readings.aggregate([
            {"$match": query | {"timestamp": {"$gt": now - timedelta(hours=72)}}},
            {"$group": {"_id": "$timestamp", "high": {"$sum": {"$cond": [{"$gte": ["$risk", HIGH_RISK]}, 1, 0]}}}},
            {"$sort": {"_id": 1}}])
        trend = pd.DataFrame(list(rows)).rename(columns={"_id": "timestamp"})
        st.altair_chart(line(trend, "high", "Machines", 385, fmt=".0f",
                             domain=[0, max(int(trend["high"].max()) + 1, 4)]), width="stretch")

    st.subheader("Machine details")
    ranked = machines.sort_values("risk", ascending=False)["_id"].tolist()
    if st.session_state.get("machine") not in ranked:
        st.session_state["machine"] = ranked[0]
    chosen = st.selectbox("Machine", sorted(ranked), key="machine")
    m = machines.set_index("_id").loc[chosen]
    history = frame("readings", {"machine_id": chosen, "timestamp": {"$gt": now - timedelta(hours=120)}}, sort="timestamp")
    st.markdown(f"**{chosen}** · {m['manufacturer']} {m['machine_type']} in {m['site']} · "
                f"{m['machine_age_years']:.1f} years old · {m['hours_since_maintenance']:.0f} h since the last service "
                f"({m['wear_ratio']:.0%} of its service interval)")
    if m["risk"] >= HIGH_RISK:
        why = ", ".join(d["sensor"].replace("_", " ") for d in m["drivers"])
        st.warning(f"Risk {m['risk']:.2f}. Likely fault: **{MODE[m['failure_mode']]}**. Main reasons: {why}.", icon="⚠️")
    st.altair_chart(line(history, "risk", "Failure risk", 200, rule=HIGH_RISK, domain=[0, 1], fmt=".2f"), width="stretch")
    cols = st.columns(3)
    for i, s in enumerate(["temperature", "vibration", "pressure", "voltage", "current", "rpm"]):
        title = f"{'Speed' if s == 'rpm' else s.capitalize()} ({UNITS[s]})"
        with cols[i % 3]:
            st.markdown(f"**{title}**")
            st.altair_chart(line(history, s, title, 150, time="%d %b", axis_title=False, ticks=4), width="stretch")


@st.fragment(run_every=REFRESH)
def actions():
    st.subheader("What to do now")
    df = frame("alerts", query | {"status": "open"})
    if df.empty:
        st.success("No open alerts. Nothing to do.", icon="✅")
    else:
        df = df.sort_values(["priority", "risk"], ascending=[True, False])
        st.dataframe(pd.DataFrame({
            "Priority": df["priority"].map(PRIORITY), "Machine": df["machine_id"], "Type": df["machine_type"],
            "Site": df["site"], "Likely fault": df["failure_mode"].map(MODE), "Corrective action": df["action"],
            "Deadline": df["deadline"], "Risk now": df["risk"],
            "Main reasons": df["drivers"].map(lambda d: ", ".join(x["sensor"].replace("_", " ") for x in d)),
            "Open since": df["opened_at"]}),
            hide_index=True, width="stretch", row_height=70, column_config={
                "Corrective action": st.column_config.TextColumn(width="large"),
                "Risk now": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                "Open since": st.column_config.DatetimeColumn(format="D MMM HH:mm")})

    left, right = st.columns(2)
    with left:
        st.subheader("Service due soon")
        due = frame("machines", query | {"wear_ratio": {"$gte": 0.9}},
                    {"machine_type": 1, "site": 1, "wear_ratio": 1, "hours_since_maintenance": 1})
        if due.empty:
            st.write("No machine has used 90% of its service interval.")
        else:
            due = due.sort_values("wear_ratio", ascending=False)
            st.dataframe(pd.DataFrame({
                "Machine": due["_id"], "Type": due["machine_type"], "Site": due["site"],
                "Hours since service": due["hours_since_maintenance"].astype(int),
                "Service interval used": 100 * due["wear_ratio"]}), hide_index=True, width="stretch",
                column_config={"Service interval used": st.column_config.NumberColumn(format="%.0f%%")})
    with right:
        st.subheader("Latest failures")
        f = frame("failures", query, sort="timestamp", limit=12)
        if f.empty:
            st.write("No machine has failed yet.")
        else:
            st.dataframe(pd.DataFrame({
                "Time": f["timestamp"], "Machine": f["machine_id"], "Actual fault": f["failure_type"].map(MODE),
                "Predicted fault": f["predicted_mode"].map(MODE).fillna("–"),
                "Predicted": f["caught"].map({True: "✅ yes", False: "❌ missed"}), "Warning (h)": f["lead_hours"]}),
                hide_index=True, width="stretch", column_config={
                    "Time": st.column_config.DatetimeColumn(format="D MMM HH:mm"),
                    "Warning (h)": st.column_config.NumberColumn(format="%.0f")})


@st.fragment(run_every="10s")
def insights():
    machines, failures = frame("machines", query), frame("failures", query)
    if machines.empty:
        return
    st.subheader("Findings and corrective actions")
    found = []
    if len(failures):
        modes = failures["failure_type"].value_counts()
        found.append((f"{MODE[modes.index[0]]} causes the most failures: {modes.iloc[0]} of {len(failures)}.",
                      PREVENTION[modes.index[0]]))
        missed = int((~failures["caught"]).sum())
        found.append((f"{len(failures) - missed} of {len(failures)} failures were predicted at least 1 h in advance.",
                      "Use the warning time to repair before the breakdown." if not missed else
                      f"Review the {missed} missed failure(s) in the Corrective actions tab."))
        repeat = failures["machine_id"].value_counts()
        if repeat.iloc[0] >= 3:
            found.append((f"{repeat.index[0]} failed {repeat.iloc[0]} times, more than any other machine.",
                          "Do a root-cause analysis and compare the repair cost with a replacement."))
    for group, label, fix in [
            ("machine_type", "machine type", "Inspect this type more often than the others."),
            ("site", "site", "Give this site priority for technicians and spare parts.")]:
        if group in query:
            continue
        g = risk_by(group, query)
        if len(g) > 1 and g["share"].iloc[0] > 0:
            found.append((f"Highest-risk {label}: {g['group'].iloc[0]}, above the threshold "
                          f"{g['share'].iloc[0]:.1f}% of the time (lowest: {g['group'].iloc[-1]}, "
                          f"{g['share'].iloc[-1]:.1f}%).", fix))
    due = int((machines["wear_ratio"] >= 0.9).sum())
    if due:
        found.append((f"{due} of {len(machines)} machines have used 90% or more of their service interval.",
                      "Book their service now, starting with the ones that also have an open alert."))
    st.dataframe(pd.DataFrame(found, columns=["Finding", "Corrective action"]), hide_index=True, width="stretch")

    cols = st.columns(3)
    with cols[0]:
        st.markdown("**Failures by fault type**")
        if len(failures):
            d = failures["failure_type"].map(MODE).value_counts().rename_axis("mode").reset_index(name="n")
            st.altair_chart(bars(d, "n", "mode", "Failures"), width="stretch")
        else:
            st.write("No machine has failed yet.")
    for col, group, label in [(cols[1], "machine_type", "machine type"), (cols[2], "site", "site")]:
        with col:
            st.markdown(f"**Time at high risk by {label}**")
            st.altair_chart(bars(risk_by(group, query), "share", "group", "% of machine-hours", ".1f"), width="stretch")


@st.fragment(run_every=REFRESH)
def pipeline():
    left, right = st.columns(2)
    with left:
        st.subheader("How reliable is the risk score?")
        st.write("Share of readings followed by a failure within 24 h, per risk band (Phase 1 test set).")
        b = pd.DataFrame(META["risk_bands"])
        b["band"] = b.apply(lambda r: f"{r['from']:.1f} to {r['to']:.1f}", axis=1)
        b["rate"] = 100 * b["observed_failure_rate"]
        st.altair_chart(bars(b, "rate", "band", "% that failed within 24 h", ".1f"), width="stretch")
        closed = frame("alerts", query | {"status": {"$ne": "open"}}, {"status": 1})
        if len(closed):
            false = int((closed["status"] == "cleared").sum())
            st.write(f"Live result: {len(closed)} alerts closed, {false} of them without a failure (false alerts).")
        st.caption(f"The fault-type model was right for {META['mode_accuracy']:.1%} of the test readings.")
    with right:
        st.subheader("Spark micro-batches")
        batches = frame("batches", sort="_id", limit=60)
        if len(batches):
            batches = batches.rename(columns={"finished_at": "timestamp"})
            st.write(f"{db.readings.estimated_document_count():,} readings stored in MongoDB. "
                     f"Last batch: {batches['rows'].iloc[0]} readings in {batches['seconds'].iloc[0]:.1f} s.")
            st.caption("Times in UTC")
            chart = line(batches, "seconds", "Seconds per batch", 240,
                         domain=[0, float(batches["seconds"].max()) * 1.1], time="%H:%M:%S")
            st.altair_chart(chart, width="stretch")


{"Live risk": live, "Corrective actions": actions, "Insights": insights, "Model and pipeline": pipeline}[view]()
