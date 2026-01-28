import json
from pathlib import Path
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from src.phishing.features import extract_url_features
from src.phishing.rules import rule_reasons
from src.bruteforce.feature_engineering import build_ip_windows, FEATURES as BF_FEATURES
from src.bruteforce.rules import bruteforce_rule_reasons

APP_TITLE = "Security Detection Tools"
APP_SUBTITLE = "Phishing URL and Brute Force Detector"
MODELS_DIR = Path("models")


# ----------------------------
# Utilities
# ----------------------------
def load_json(p: Path):
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_resource
def load_models():
    ph_meta = load_json(MODELS_DIR / "phishing_meta.json")
    bf_meta = load_json(MODELS_DIR / "bruteforce_meta.json")

    ph_lr_path = MODELS_DIR / "phishing_lr.joblib"
    ph_xgb_path = MODELS_DIR / "phishing_xgb.joblib"
    bf_xgb_path = MODELS_DIR / "bruteforce_xgb.joblib"

    lr = joblib.load(ph_lr_path) if ph_lr_path.exists() else None
    xgb = joblib.load(ph_xgb_path) if ph_xgb_path.exists() else None
    bf = joblib.load(bf_xgb_path) if bf_xgb_path.exists() else None

    return ph_meta, lr, xgb, bf_meta, bf


def clamp_score(x: float) -> float:
    return max(0.0, min(100.0, float(x)))


def verdict_from_score(score: float, low_thr: float, high_thr: float) -> str:
    if score >= high_thr:
        return "HIGH"
    if score >= low_thr:
        return "MEDIUM"
    return "LOW"


def verdict_badge(verdict: str) -> str:
    if verdict == "HIGH":
        return "🔴 HIGH"
    if verdict == "MEDIUM":
        return "🟠 MEDIUM"
    return "🟢 LOW"


def risk_bar(score: float, title: str):
    df = pd.DataFrame({"metric": [title], "score": [score]})
    fig = px.bar(df, x="score", y="metric", orientation="h", range_x=[0, 100])
    fig.update_layout(height=120, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)


def ensure_session_state():
    if "url_history" not in st.session_state:
        st.session_state.url_history = []


# ----------------------------
# Phishing Tool
# ----------------------------
def phishing_predict_and_explain(url: str, ph_meta, lr_model, xgb_model):
    """
    Returns:
      score (0-100),
      feats dict,
      rules list[str],
      explanation_df DataFrame (feature, contribution),
      explanation_note str
    """
    feats = extract_url_features(url)
    rules = rule_reasons(url, feats)

    feat_order = (ph_meta or {}).get("features") or list(feats.keys())
    X = pd.DataFrame([feats])[feat_order]

    # Hidden auto selection (never shown)
    chosen = (ph_meta or {}).get("chosen", "xgb")
    model = xgb_model if chosen == "xgb" else lr_model

    if model is None:
        raise RuntimeError("Phishing model not found. Train first: python train_all.py")

    proba = float(model.predict_proba(X)[:, 1][0])
    score = clamp_score(proba * 100.0)

    # --- SHAP local explanation (per URL) ---
    explanation_df = None
    explanation_note = None

    try:
        import shap

        # If Logistic Regression is wrapped in a sklearn Pipeline
        if hasattr(model, "named_steps"):
            scaler = model.named_steps["scaler"]
            clf = model.named_steps["clf"]

            # SHAP expects the same representation used by the model
            x_scaled = scaler.transform(X)

            # Small background baseline (demo-friendly). For production,
            # save a real background sample during training.
            background = np.zeros((1, x_scaled.shape[1]))

            explainer = shap.LinearExplainer(clf, background)
            shap_vals = explainer.shap_values(x_scaled)

            # For some versions, shap_values can be list
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[0]

            contribs = shap_vals[0]  # first (and only) row

            df_exp = pd.DataFrame({"feature": feat_order, "contribution": contribs})
            df_exp["abs"] = df_exp["contribution"].abs()
            explanation_df = df_exp.sort_values("abs", ascending=False).head(10)
            explanation_note = "Local SHAP explanation: per-URL feature contributions."

        else:
            # Tree model (XGBoost)
            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(X)

            if isinstance(shap_vals, list):
                shap_vals = shap_vals[0]

            contribs = shap_vals[0]  # first row
            df_exp = pd.DataFrame({"feature": feat_order, "contribution": contribs})
            df_exp["abs"] = df_exp["contribution"].abs()
            explanation_df = df_exp.sort_values("abs", ascending=False).head(10)
            explanation_note = "Local SHAP explanation: per-URL feature contributions."

    except Exception as e:
        explanation_df = None
        explanation_note = f"SHAP explanation unavailable: {e}"

    return score, feats, rules, explanation_df, explanation_note


def phishing_panel(ph_meta, lr_model, xgb_model, low_thr: float, high_thr: float):
    st.markdown("## Phishing URL Detector")
    st.caption("Analyst view: hybrid engine (rules + ML). Model details are intentionally hidden.")

    colL, colR = st.columns([2, 1])

    with colL:
        url = st.text_input("Paste URL to analyze", placeholder="https://example.com/login?session=...")

    with colR:
        st.markdown("**Verdict thresholds**")
        st.write(f"🟠 MEDIUM: ≥ {low_thr:.0f}")
        st.write(f"🔴 HIGH: ≥ {high_thr:.0f}")

    if not url:
        st.info("Paste a URL above to start analysis.")
        return

    try:
        score, feats, rules, exp_df, exp_note = phishing_predict_and_explain(
            url=url, ph_meta=ph_meta, lr_model=lr_model, xgb_model=xgb_model
        )
    except Exception as e:
        st.error(str(e))
        return

    verdict = verdict_from_score(score, low_thr=low_thr, high_thr=high_thr)

    c1, c2, c3 = st.columns([1, 1, 2])
    c1.metric("Risk score", f"{score:.2f}/100")
    c2.metric("Verdict", verdict_badge(verdict))
    c3.caption("Detection Engine: Hybrid (Rules + ML)")

    risk_bar(score, "Phishing risk")

    ensure_session_state()
    st.session_state.url_history.insert(
        0,
        {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "url": url,
            "score": round(score, 2),
            "verdict": verdict,
            "rules_triggered": len(rules),
        },
    )
    st.session_state.url_history = st.session_state.url_history[:50]

    st.markdown("### Explanations")
    a, b = st.columns([1, 1])

    with a:
        st.markdown("**Rule-based reasons (deterministic):**")
        if rules:
            for r in rules:
                st.write(f"• {r}")
        else:
            st.write("• No high-signal rules triggered. (Doesn't mean it's safe.)")

        with st.expander("Show extracted feature snapshot"):
            st.dataframe(
                pd.DataFrame([feats]).T.rename(columns={0: "value"}),
                use_container_width=True,
            )

    with b:
        st.markdown("**Model-based reasons (SHAP, per-URL):**")
        if exp_df is not None and len(exp_df) > 0:
            fig = px.bar(exp_df.iloc[::-1], x="contribution", y="feature", orientation="h")
            st.plotly_chart(fig, use_container_width=True)
            st.caption(exp_note or "")
        else:
            st.warning(exp_note or "SHAP explanation unavailable. Prediction still works.")

    st.markdown("### Analyst notes")
    if verdict == "HIGH":
        st.warning("Treat as suspicious. Don’t open directly. Use a sandbox / URL scanner.")
    elif verdict == "MEDIUM":
        st.info("Some indicators present. Validate domain ownership + landing page behavior.")
    else:
        st.success("Low risk by this engine. Still verify context if from an untrusted source.")

    st.markdown("### Recent URL analyses")
    hist = pd.DataFrame(st.session_state.url_history)
    st.dataframe(hist, use_container_width=True)


# ----------------------------
# Brute Force Tool
# ----------------------------
def bruteforce_panel(bf_meta, bf_model, low_thr: float, high_thr: float):
    st.markdown("## Brute Force Detector")
    st.caption("Upload auth logs → detect brute force windows per IP. Hybrid scoring (rules + ML).")

    st.markdown("**Expected columns:** `timestamp, username, ip, status` (status: success/fail).")

    colA, colB, colC = st.columns([1, 1, 2])
    with colA:
        window_min = st.slider("Window size (minutes)", 1, 15, 5)
    with colB:
        top_n = st.slider("Show top IPs", 3, 15, 10)
    with colC:
        st.markdown("**Verdict thresholds**")
        st.write(f"🟠 MEDIUM: ≥ {low_thr:.0f}")
        st.write(f"🔴 HIGH: ≥ {high_thr:.0f}")

    uploaded = st.file_uploader("Upload auth log CSV", type=["csv"])
    demo_btn = st.button("Use bundled demo dataset (datasets/auth_logs.csv)", use_container_width=True)

    df = None
    if uploaded is not None:
        df = pd.read_csv(uploaded)
    elif demo_btn:
        p = Path("datasets/auth_logs.csv")
        if p.exists():
            df = pd.read_csv(p)
        else:
            st.error("No demo dataset found at datasets/auth_logs.csv")
            return
    else:
        st.info("Upload a CSV to start.")
        return

    windows = build_ip_windows(df, window_minutes=window_min)

    # ML score if model exists
    if bf_model is not None:
        try:
            prob = bf_model.predict_proba(windows[BF_FEATURES])[:, 1]
            windows["ml_score"] = prob
        except Exception:
            windows["ml_score"] = np.nan
    else:
        windows["ml_score"] = np.nan

    def rule_score(row):
        score = 0
        score += 35 if row.get("failed_attempts", 0) >= 10 else 0
        score += 25 if (row.get("fail_ratio", 0) >= 0.9 and row.get("total_attempts", 0) >= 8) else 0
        score += 25 if (row.get("unique_usernames", 0) >= 3 and row.get("fails_per_min", 0) >= 2.5) else 0
        score += 15 if (row.get("successes", 0) >= 1 and row.get("failed_attempts", 0) >= 6) else 0
        return min(score, 100)

    windows["rule_score"] = windows.apply(rule_score, axis=1)

    # Final risk blend
    if bf_model is not None and windows["ml_score"].notna().any():
        windows["risk"] = (windows["ml_score"] * 100 * 0.65) + (windows["rule_score"] * 0.35)
    else:
        windows["risk"] = windows["rule_score"]

    windows["risk"] = windows["risk"].apply(clamp_score)
    windows["verdict"] = windows["risk"].apply(lambda s: verdict_from_score(s, low_thr, high_thr))

    st.markdown("### Alerts (IP + window)")
    alerts = windows[windows["verdict"].isin(["HIGH", "MEDIUM"])].copy()
    alerts = alerts.sort_values(["risk", "failed_attempts"], ascending=False)

    if alerts.empty:
        st.success("No brute-force windows detected at current thresholds/window size.")
    else:
        reasons = []
        for _, r in alerts.iterrows():
            reasons.append("; ".join(bruteforce_rule_reasons(r.to_dict())) or "Flagged pattern (hybrid engine).")
        alerts["reasons"] = reasons

        show_cols = [
            "ip",
            "window_start",
            "total_attempts",
            "failed_attempts",
            "successes",
            "unique_usernames",
            "fail_ratio",
            "risk",
            "verdict",
            "reasons",
        ]
        st.dataframe(alerts[show_cols], use_container_width=True)

        st.download_button(
            "Download alerts CSV",
            data=alerts.to_csv(index=False).encode("utf-8"),
            file_name="bruteforce_alerts.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.markdown("### Visuals")

    ip_rank = windows.groupby("ip", as_index=False).agg(
        max_risk=("risk", "max"),
        total_fails=("failed_attempts", "sum"),
    )
    ip_rank = ip_rank.sort_values("max_risk", ascending=False).head(top_n)
    fig1 = px.bar(ip_rank, x="max_risk", y="ip", orientation="h", title="Top IPs by max risk")
    st.plotly_chart(fig1, use_container_width=True)

    ts = df.copy()
    ts["timestamp"] = pd.to_datetime(ts.get("timestamp"), errors="coerce")
    ts = ts.dropna(subset=["timestamp"])
    ts["ip"] = ts.get("ip").astype(str)
    ts["status"] = ts.get("status").astype(str)
    ts["is_fail"] = (ts["status"].str.lower().str.strip() != "success").astype(int)
    ts["minute"] = ts["timestamp"].dt.floor("1min")

    top_ips = ts.groupby("ip")["is_fail"].sum().sort_values(ascending=False).head(5).index.tolist()
    series = ts[ts["ip"].isin(top_ips)].groupby(["minute", "ip"], as_index=False)["is_fail"].sum()

    fig2 = px.line(series, x="minute", y="is_fail", color="ip", title="Failed attempts per minute (top 5 IPs)")
    st.plotly_chart(fig2, use_container_width=True)


# ----------------------------
# App Shell
# ----------------------------
def main():
    st.set_page_config(
        page_title=f"{APP_TITLE} — {APP_SUBTITLE}",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    st.markdown(f"# {APP_TITLE}")
    st.caption(APP_SUBTITLE)

    ph_meta, ph_lr, ph_xgb, bf_meta, bf_model = load_models()

    # Fixed thresholds (sidebar removed)
    low_thr = 40
    high_thr = 75

    tab1, tab2 = st.tabs(["Phishing URL Detector", "Brute Force Detector"])

    with tab1:
        phishing_panel(ph_meta, ph_lr, ph_xgb, low_thr=float(low_thr), high_thr=float(high_thr))

    with tab2:
        bruteforce_panel(bf_meta, bf_model, low_thr=float(low_thr), high_thr=float(high_thr))


if __name__ == "__main__":
    main()

