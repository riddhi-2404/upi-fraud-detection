"""UPI Fraud Detection demo (Streamlit).

Run from the project root, with the venv active:
    streamlit run app.py
Needs models/xgb_basic.json and models/xgb_balance.json (made by the last cell of 04_models.ipynb).
"""
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

ROOT = Path(__file__).parent
LOG_PATH = ROOT / "data" / "prediction_log.csv"

# Feature order must match the notebook exactly.
BASIC = ["type_transfer", "amount", "log_amount", "hour", "is_night"]
BALANCE = BASIC + ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest",
                   "newbalanceDest", "emptied_account", "errorBalanceOrig",
                   "errorBalanceDest"]

MODELS = {
    "Model A: type, amount and time": dict(file="xgb_basic.json", features=BASIC, balances=False, threshold=0.90),
    "Model B: also uses account balances": dict(file="xgb_balance.json", features=BALANCE, balances=True, threshold=0.50),
}

LABELS = {
    "type_transfer": "Transaction is a TRANSFER",
    "amount": "Amount",
    "log_amount": "Amount (log scale)",
    "hour": "Hour of day",
    "is_night": "Night-time transaction",
    "oldbalanceOrg": "Sender balance before",
    "newbalanceOrig": "Sender balance after",
    "oldbalanceDest": "Receiver balance before",
    "newbalanceDest": "Receiver balance after",
    "emptied_account": "Sender's whole balance was sent",
    "errorBalanceOrig": "Sender balance mismatch",
    "errorBalanceDest": "Receiver balance mismatch",
}

PRESETS = {
    "Enter my own": dict(type="TRANSFER", amount=25000.0, old_o=60000.0, new_o=35000.0,
                         old_d=10000.0, new_d=35000.0, hour=14),
    "Example: looks risky": dict(type="TRANSFER", amount=181000.0, old_o=181000.0, new_o=0.0,
                                 old_d=0.0, new_d=0.0, hour=3),
    "Example: looks normal": dict(type="CASH_OUT", amount=4500.0, old_o=82000.0, new_o=77500.0,
                                  old_d=20000.0, new_d=24500.0, hour=15),
}

st.set_page_config(page_title="UPI Fraud Check", page_icon="🔍", layout="wide")


@st.cache_resource
def load_model(filename):
    path = ROOT / "models" / filename
    if not path.exists():
        return None
    model = xgb.XGBClassifier()
    model.load_model(str(path))
    return model


def build_row(txn_type, amount, hour, old_o, new_o, old_d, new_d):
    return {
        "type_transfer": int(txn_type == "TRANSFER"),
        "amount": amount,
        "log_amount": float(np.log1p(amount)),
        "hour": hour,
        "is_night": int(hour <= 8),
        "oldbalanceOrg": old_o,
        "newbalanceOrig": new_o,
        "oldbalanceDest": old_d,
        "newbalanceDest": new_d,
        "emptied_account": int(amount == old_o),
        "errorBalanceOrig": new_o + amount - old_o,
        "errorBalanceDest": old_d + amount - new_d,
    }


def explain(model, X):
    """Push of each feature towards fraud (positive) or genuine (negative)."""
    contribs = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[0][:-1]
    s = pd.Series(contribs, index=list(X.columns))
    s = s.reindex(s.abs().sort_values(ascending=False).index).head(6)
    s.index = [LABELS[i] for i in s.index]
    return s[::-1]


def save_log(entry):
    LOG_PATH.parent.mkdir(exist_ok=True)
    pd.DataFrame([entry]).to_csv(LOG_PATH, mode="a", header=not LOG_PATH.exists(), index=False)


st.title("UPI Fraud Check")
st.write("Enter a transaction and the model estimates how likely it is to be fraud, "
         "and shows what pushed it that way.")

check_tab, history_tab, about_tab = st.tabs(["Check a transaction", "History", "About"])

with check_tab:
    model_name = st.radio("Model", list(MODELS), horizontal=True)
    cfg = MODELS[model_name]
    model = load_model(cfg["file"])
    if model is None:
        st.error(f"Model file models/{cfg['file']} not found. Run the last cell of "
                 "04_models.ipynb, then reload this page.")
        st.stop()
    if cfg["balances"]:
        st.caption("In this dataset the balance details almost give the answer away, so "
                   "Model B looks near-perfect. Model A is the more realistic one.")

    preset_name = st.selectbox("Start from", list(PRESETS))
    p = PRESETS[preset_name]
    k = preset_name  # new keys when the preset changes, so the inputs refresh

    left, right = st.columns(2)
    with left:
        txn_type = st.radio("Transaction type", ["TRANSFER", "CASH_OUT"], horizontal=True,
                            index=0 if p["type"] == "TRANSFER" else 1, key=f"t_{k}")
        amount = st.number_input("Amount", min_value=0.0, value=p["amount"], step=500.0, key=f"a_{k}")
        hour = st.slider("Hour of day (0-23)", 0, 23, p["hour"], key=f"h_{k}")
    old_o, new_o, old_d, new_d = p["old_o"], p["new_o"], p["old_d"], p["new_d"]
    if cfg["balances"]:
        with right:
            old_o = st.number_input("Sender balance before", min_value=0.0, value=p["old_o"], step=500.0, key=f"oo_{k}")
            new_o = st.number_input("Sender balance after", min_value=0.0, value=p["new_o"], step=500.0, key=f"no_{k}")
            old_d = st.number_input("Receiver balance before", min_value=0.0, value=p["old_d"], step=500.0, key=f"od_{k}")
            new_d = st.number_input("Receiver balance after", min_value=0.0, value=p["new_d"], step=500.0, key=f"nd_{k}")

    threshold = st.slider("Fraud threshold", 0.05, 0.99, cfg["threshold"], 0.01,
                          key=f"thr_{model_name}",
                          help="Flag as fraud when the probability is at or above this. "
                               "Lower catches more fraud but raises false alarms.")

    if st.button("Check transaction", type="primary"):
        row = build_row(txn_type, amount, hour, old_o, new_o, old_d, new_d)
        X = pd.DataFrame([row])[cfg["features"]]
        prob = float(model.predict_proba(X)[0, 1])
        is_fraud = prob >= threshold

        if is_fraud:
            st.error(f"Likely fraud. Fraud probability: {prob:.1%}")
        else:
            st.success(f"Looks genuine. Fraud probability: {prob:.1%}")

        st.subheader("Why the model said this")
        st.caption("Bars to the right push towards fraud, bars to the left push towards genuine.")
        st.bar_chart(explain(model, X), horizontal=True)

        save_log({
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model": model_name[:7], "type": txn_type, "amount": amount, "hour": hour,
            "fraud_probability": round(prob, 4), "threshold": threshold,
            "result": "Fraud" if is_fraud else "Genuine",
        })

with history_tab:
    if LOG_PATH.exists():
        log = pd.read_csv(LOG_PATH)
        c1, c2, c3 = st.columns(3)
        c1.metric("Transactions checked", len(log))
        c2.metric("Flagged as fraud", int((log["result"] == "Fraud").sum()))
        c3.metric("Average fraud probability", f"{log['fraud_probability'].mean():.1%}")
        st.dataframe(log.iloc[::-1], use_container_width=True, hide_index=True)
    else:
        st.info("Nothing here yet. Check a transaction and it will show up in this list.")

with about_tab:
    st.write(
        "Both models are XGBoost classifiers trained on the PaySim synthetic dataset "
        "(TRANSFER and CASH_OUT transactions only), using the first 600 hours for training. "
        "Fraud is about 0.13% of the full data, so the models use class weights and are "
        "judged on precision, recall and PR-AUC rather than accuracy."
    )
    st.write(
        "Model A uses transaction type, amount and time. Model B adds sender and receiver "
        "balances, which leak the answer in this dataset."
    )
    st.warning("PaySim is synthetic, so real UPI fraud will be harder to detect than this "
               "demo suggests. Use this as a project demo, not a real fraud filter.")