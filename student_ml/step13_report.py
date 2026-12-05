import pandas as pd
import streamlit as st
from .step04_algorithms import MODEL_NOTES


def show(report):
    package = report["package"]
    settings = package["settings"]
    metric = settings["metric"]
    test = package["metrics"]
    profile = report["eda"]

    st.subheader("Final test results")
    st.write(f"**{package['name']}** · {package['stage']}")
    columns = st.columns(3)
    columns[0].metric(f"Test {metric.upper()}", f"{test[metric]:.3f}")
    columns[1].metric("Target score", f"{settings['goal']:.3f}")
    columns[2].metric("Baseline on test", f"{report['baseline'][metric]:.3f}")
    st.caption("Test scores were calculated after model selection. "
               + ("Tuning and ensembles ran." if report["tuning_ran"] else "The validation score met the tuning target."))
    confusion = pd.DataFrame([[test["tn"], test["fp"]], [test["fn"], test["tp"]]],
                             index=["Actual No", "Actual Yes"], columns=["Predicted No", "Predicted Yes"])
    st.dataframe(confusion)
    st.dataframe(pd.DataFrame([
        {"Model": name, **{key: value for key, value in metrics.items() if key not in {"tn", "fp", "fn", "tp"}}}
        for name, metrics in ((package["name"], test), ("Majority baseline", report["baseline"]))
    ]).round(4), hide_index=True)

    st.subheader("Validation leaderboard")
    table = pd.DataFrame(report["validation"])
    if "params" in table:
        table["params"] = table["params"].map(lambda value: str(value) if isinstance(value, dict) else "")
    st.dataframe(table.round(4), hide_index=True)
    st.caption("CV folds use training rows only. A large positive train–validation gap can indicate overfitting.")
    st.download_button("Download validation results", table.to_csv(index=False), "validation_results.csv", "text/csv")

    with st.expander("Data cleaning and splits"):
        st.dataframe(pd.Series(report["cleaning"], name="Count").to_frame())
        st.dataframe(pd.DataFrame(report["splits"]), hide_index=True)
    with st.expander("Exploratory data analysis"):
        rows, cols = profile["shape"]
        st.write(f"{rows:,} uploaded rows · {cols} columns · {profile['duplicates']} exact duplicates")
        st.bar_chart(profile["balance"].rename("Rows"))
        st.dataframe(profile["columns"])
        st.dataframe(profile["summary"].round(3))
        st.dataframe(profile["correlation"].round(3))
        st.dataframe(profile["class_means"].round(3))
    with st.expander("Why these models?"):
        for name, description in MODEL_NOTES.items():
            st.write(f"**{name}** — {description}")
