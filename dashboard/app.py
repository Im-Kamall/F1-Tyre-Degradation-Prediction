from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

st.set_page_config(
    page_title="F1 Tyre Degradation Analytics",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# 2. F1-INSPIRED DARK THEME
# ============================================================

px.defaults.template = "plotly_dark"

st.markdown(
    """
    <style>
    .stApp {
        background-color: #101216;
        color: #F1F1F1;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1500px;
    }

    [data-testid="stSidebar"] {
        background-color: #181B22;
        border-right: 1px solid #30343D;
    }

    h1, h2, h3 {
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }

    h1 {
        border-bottom: 3px solid #E10600;
        padding-bottom: 12px;
    }

    [data-testid="stMetric"] {
        background-color: #1B1F27;
        border: 1px solid #343A46;
        border-left: 4px solid #E10600;
        border-radius: 10px;
        padding: 18px;
    }

    [data-testid="stMetricLabel"] {
        color: #B9C0CC !important;
    }

    [data-testid="stMetricValue"] {
        color: #FFFFFF !important;
        font-weight: 700;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #343A46;
        border-radius: 8px;
    }

    [data-baseweb="select"] {
        background-color: #1B1F27;
    }

    .stButton > button {
        background-color: #E10600;
        color: white;
        border: none;
        border-radius: 6px;
        font-weight: 600;
    }

    .stButton > button:hover {
        background-color: #B80000;
        color: white;
        border: none;
    }

    hr {
        border-color: #343A46;
    }

    [data-testid="stCaptionContainer"] {
        color: #A5ACB8;
    }

    a {
        color: #FF4545 !important;
    }

    [data-testid="stAlert"] {
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. DATA LOADING
# ============================================================

@st.cache_data
def load_csv(path):
    if not path.exists():
        return pd.DataFrame()

    return pd.read_csv(path)


@st.cache_data
def load_all_data():
    return {
        "prediction_data": load_csv(
            DATA_DIR / "2024_multi_race_timestamp_calibration.csv"
        ),
        "model_summary": load_csv(
            REPORT_DIR / "timestamp_loro_model_summary.csv"
        ),
        "fold_metrics": load_csv(
            REPORT_DIR / "timestamp_loro_fold_metrics.csv"
        ),
        "event_metrics": load_csv(
            REPORT_DIR / "timestamp_loro_event_metrics.csv"
        ),
        "predictions": load_csv(
            REPORT_DIR / "timestamp_loro_predictions.csv"
        ),
        "calibration_summary": load_csv(
            REPORT_DIR / "timestamp_calibration_summary.csv"
        ),
        "validation": load_csv(
            REPORT_DIR / "final_dataset_validation.csv"
        ),
        "baseline_drift": load_csv(
            REPORT_DIR / "all_race_baseline_drift.csv"
        ),
        "event_audit": load_csv(
            REPORT_DIR / "event_timestamp_overlap_audit.csv"
        ),
    }


data = load_all_data()

required_files = [
    "prediction_data",
    "model_summary",
    "fold_metrics",
    "event_metrics",
    "predictions",
]

missing_files = [
    name for name in required_files
    if data[name].empty
]

if missing_files:
    st.error(
        "Required project files are missing or empty: "
        + ", ".join(missing_files)
    )
    st.info("Check your data/processed and reports folders.")
    st.stop()


df = data["prediction_data"].copy()
model_summary = data["model_summary"].copy()
fold_metrics = data["fold_metrics"].copy()
event_metrics = data["event_metrics"].copy()
predictions = data["predictions"].copy()


# ============================================================
# 4. DATA PREPARATION
# ============================================================

for frame in [df, predictions, fold_metrics, event_metrics]:

    if "race_name" in frame.columns:
        frame["race_name"] = frame["race_name"].fillna("Unknown")

    if "compound" in frame.columns:
        frame["compound"] = frame["compound"].fillna("UNKNOWN")

    if "event_exposure" in frame.columns:
        frame["event_exposure"] = (
            frame["event_exposure"].fillna("UNKNOWN")
        )

numeric_columns = [
    "tyre_age",
    "lap_time_delta",
    "lap_number",
    "lap_duration",
    "baseline_lap_time",
]

for column in numeric_columns:
    if column in df.columns:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

if "pace_shift" in data["baseline_drift"].columns:
    data["baseline_drift"]["pace_shift"] = pd.to_numeric(
        data["baseline_drift"]["pace_shift"],
        errors="coerce",
    )


# ============================================================
# 5. HELPER FUNCTIONS
# ============================================================

def metric_card(label, value, help_text=None):
    st.metric(label, value, help=help_text)


def format_seconds(value):
    if pd.isna(value):
        return "N/A"
    return f"{value:.3f} s"


def show_empty_message(message):
    st.info(message)


def add_zero_line(fig):
    fig.add_hline(
        y=0,
        line_dash="dash",
        line_color="#A5ACB8",
    )
    return fig


# ============================================================
# 6. SIDEBAR AND FILTERS
# ============================================================

st.sidebar.title("🏎️ F1 ANALYTICS")
st.sidebar.caption("2024 Multi-Race Tyre Degradation Study")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Tyre Analysis",
        "Model Evaluation",
        "Event Impact",
        "Data Quality",
        "Downloads",
    ],
)

st.sidebar.divider()
st.sidebar.markdown("### DATA FILTERS")

races = sorted(df["race_name"].dropna().unique().tolist())
compounds = sorted(df["compound"].dropna().unique().tolist())
exposures = sorted(
    df["event_exposure"].dropna().unique().tolist()
)

selected_races = st.sidebar.multiselect(
    "Select races",
    races,
    default=races,
)

selected_compounds = st.sidebar.multiselect(
    "Select tyre compounds",
    compounds,
    default=compounds,
)

selected_exposures = st.sidebar.multiselect(
    "Select event exposure",
    exposures,
    default=exposures,
)

filtered = df[
    df["race_name"].isin(selected_races)
    & df["compound"].isin(selected_compounds)
    & df["event_exposure"].isin(selected_exposures)
].copy()

st.sidebar.divider()
st.sidebar.markdown("### PROJECT INFORMATION")
st.sidebar.caption("Data source: OpenF1")
st.sidebar.caption("Season: 2024")
st.sidebar.caption("Evaluation: Leave-One-Race-Out")
st.sidebar.caption("Models: Dummy, Ridge, Random Forest")


# ============================================================
# 7. MAIN HEADER
# ============================================================

st.title("🏎️ FORMULA 1 TYRE DEGRADATION ANALYTICS")

st.markdown(
    """
    **Multi-race analysis of F1 tyre-stint pace, calibration-based
    lap-time changes, and cross-race model generalisation.**

    <span style="color:#A5ACB8;">
    BAHRAIN &nbsp; | &nbsp; SAUDI ARABIA &nbsp; | &nbsp;
    AUSTRALIA &nbsp; | &nbsp; JAPAN &nbsp; | &nbsp; MIAMI
    </span>
    """,
    unsafe_allow_html=True,
)

st.divider()


# ============================================================
# PAGE 1: OVERVIEW
# ============================================================

if page == "Overview":

    st.header("PROJECT OVERVIEW")

    total_records = len(df)
    total_races = df["race_name"].nunique()
    total_drivers = df["driver_number"].nunique()

    total_stints = df[
        ["race_name", "driver_number", "stint_number"]
    ].drop_duplicates().shape[0]

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card("PREDICTION LAPS", f"{total_records:,}")

    with col2:
        metric_card("RACE WEEKENDS", total_races)

    with col3:
        metric_card("DRIVERS", total_drivers)

    with col4:
        metric_card("CALIBRATED STINTS", total_stints)

    st.subheader("Race coverage")

    race_counts = (
        df.groupby("race_name")
        .size()
        .reset_index(name="Prediction laps")
        .sort_values("Prediction laps", ascending=False)
    )

    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(
            race_counts,
            x="race_name",
            y="Prediction laps",
            color="race_name",
            title="Prediction records by race",
            labels={
                "race_name": "Race",
                "Prediction laps": "Number of laps",
            },
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        compound_counts = (
            df["compound"]
            .value_counts()
            .rename_axis("Compound")
            .reset_index(name="Records")
        )

        fig = px.pie(
            compound_counts,
            names="Compound",
            values="Records",
            title="Tyre compound distribution",
            hole=0.5,
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Model performance snapshot")

    best_model = model_summary.sort_values("MAE").iloc[0]

    col1, col2, col3 = st.columns(3)

    with col1:
        metric_card(
            "LOWEST POOLED MAE",
            format_seconds(best_model["MAE"]),
        )

    with col2:
        metric_card(
            "BEST MAE MODEL",
            best_model["model"],
        )

    with col3:
        metric_card(
            "BEST MODEL R²",
            f'{best_model["R2"]:.3f}',
        )

    st.warning(
        """
        **Key finding:** The median Dummy baseline currently
        outperforms Ridge and Random Forest on pooled MAE.
        All three models have negative pooled R² in the
        leave-one-race-out evaluation. The current feature set
        does not demonstrate reliable cross-race predictive
        generalisation.
        """
    )

    st.subheader("Research methodology")

    st.markdown(
        """
        1. Five 2024 Grand Prix race sessions.
        2. Seven clean, event-free laps used for stint calibration.
        3. Stint baseline calculated using the median calibration lap time.
        4. Target: observed lap time minus calibration baseline.
        5. Event-exposed laps retained in the prediction dataset.
        6. Five-fold Leave-One-Race-Out evaluation.
        7. Driver, stint and direct target fields excluded from predictors.
        """
    )

    st.caption(
        "The target is a calibration-relative lap-time proxy, "
        "not a direct measurement of physical tyre wear."
    )


# ============================================================
# PAGE 2: TYRE ANALYSIS
# ============================================================

elif page == "Tyre Analysis":

    st.header("TYRE DEGRADATION ANALYSIS")

    st.markdown(
        """
        The target is a **calibration-relative lap-time proxy**.

        Negative values indicate a lap faster than the stint
        calibration median. Positive values indicate a slower lap.
        """
    )

    if filtered.empty:
        show_empty_message(
            "No records match the selected filters."
        )

    else:

        col1, col2, col3 = st.columns(3)

        with col1:
            metric_card(
                "FILTERED LAPS",
                f"{len(filtered):,}",
            )

        with col2:
            metric_card(
                "MEAN LAP-TIME DELTA",
                format_seconds(filtered["lap_time_delta"].mean()),
            )

        with col3:
            metric_card(
                "MEDIAN TYRE AGE",
                f'{filtered["tyre_age"].median():.0f} laps',
            )

        st.subheader("Lap-time delta versus tyre age")

        fig = px.scatter(
            filtered,
            x="tyre_age",
            y="lap_time_delta",
            color="compound",
            facet_col="race_name",
            facet_col_wrap=2,
            opacity=0.55,
            hover_data=[
                "driver_number",
                "stint_number",
                "lap_number",
                "event_exposure",
            ],
            labels={
                "tyre_age": "Tyre age (laps)",
                "lap_time_delta": "Lap-time delta (seconds)",
                "race_name": "Race",
                "compound": "Compound",
            },
            title="Calibration-relative lap-time change",
        )

        add_zero_line(fig)

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

        st.subheader("Median lap-time delta by tyre age")

        age_data = filtered.dropna(
            subset=["tyre_age", "lap_time_delta"]
        ).copy()

        if not age_data.empty:

            age_data["tyre_age_group"] = (
                age_data["tyre_age"] // 5 * 5
            ).astype(int)

            age_summary = (
                age_data.groupby(
                    ["compound", "tyre_age_group"]
                )
                .agg(
                    mean_delta=("lap_time_delta", "mean"),
                    median_delta=("lap_time_delta", "median"),
                    lap_count=("lap_time_delta", "size"),
                )
                .reset_index()
            )

            fig = px.line(
                age_summary,
                x="tyre_age_group",
                y="median_delta",
                color="compound",
                markers=True,
                hover_data=[
                    "lap_count",
                    "mean_delta",
                ],
                labels={
                    "tyre_age_group": "Tyre age group",
                    "median_delta": "Median lap-time delta (s)",
                },
                title="Median lap-time delta by tyre age group",
            )

            add_zero_line(fig)

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        st.subheader("Compound statistics")

        compound_summary = (
            filtered.groupby("compound")
            .agg(
                laps=("lap_time_delta", "size"),
                mean_delta=("lap_time_delta", "mean"),
                median_delta=("lap_time_delta", "median"),
                mean_tyre_age=("tyre_age", "mean"),
            )
            .reset_index()
        )

        st.dataframe(
            compound_summary.round(3),
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "Compound and tyre-age patterns are observational. "
            "They should not be interpreted as isolated causal "
            "tyre degradation effects."
        )


# ============================================================
# PAGE 3: MODEL EVALUATION
# ============================================================

elif page == "Model Evaluation":

    st.header("CROSS-RACE MODEL EVALUATION")

    st.markdown(
        """
        Leave-One-Race-Out evaluation trains on four races
        and tests on the fifth. Each race is held out once.
        """
    )

    summary_columns = [
        "model",
        "records",
        "MAE",
        "RMSE",
        "R2",
        "within_0_5s_pct",
        "within_1s_pct",
        "mean_race_MAE",
        "positive_r2_races",
    ]

    summary_display = model_summary[
        summary_columns
    ].sort_values("MAE")

    st.subheader("Pooled out-of-fold comparison")

    st.dataframe(
        summary_display.round(4),
        use_container_width=True,
        hide_index=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(
            model_summary.sort_values("MAE"),
            x="model",
            y="MAE",
            color="model",
            title="Mean Absolute Error",
            labels={
                "model": "Model",
                "MAE": "MAE (seconds)",
            },
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.bar(
            model_summary,
            x="model",
            y="R2",
            color="model",
            title="Pooled R²",
            labels={
                "model": "Model",
                "R2": "R²",
            },
        )
        fig.add_hline(
            y=0,
            line_dash="dash",
            line_color="#A5ACB8",
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Performance by held-out race")

    selected_model = st.selectbox(
        "Choose model",
        sorted(fold_metrics["model"].unique()),
    )

    race_model = fold_metrics[
        fold_metrics["model"] == selected_model
    ].sort_values("race_name")

    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(
            race_model,
            x="race_name",
            y="MAE",
            title=f"{selected_model}: MAE by held-out race",
            labels={
                "race_name": "Held-out race",
                "MAE": "MAE (seconds)",
            },
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.bar(
            race_model,
            x="race_name",
            y="R2",
            title=f"{selected_model}: R² by held-out race",
            labels={
                "race_name": "Held-out race",
                "R2": "R²",
            },
        )
        fig.add_hline(
            y=0,
            line_dash="dash",
            line_color="#A5ACB8",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        race_model.round(4),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Actual versus predicted lap-time delta")

    available_models = sorted(
        predictions["model"].dropna().unique()
    )

    prediction_model = st.selectbox(
        "Prediction model",
        available_models,
        key="prediction_model",
    )

    prediction_plot_data = predictions[
        predictions["model"] == prediction_model
    ].copy()

    if not prediction_plot_data.empty:

        fig = px.scatter(
            prediction_plot_data,
            x="lap_time_delta",
            y="prediction",
            color="race_name",
            opacity=0.5,
            hover_data=[
                "driver_number",
                "lap_number",
                "compound",
            ],
            labels={
                "lap_time_delta": "Actual lap-time delta (s)",
                "prediction": "Predicted lap-time delta (s)",
            },
            title=f"{prediction_model}: Actual vs predicted",
        )

        minimum = min(
            prediction_plot_data["lap_time_delta"].min(),
            prediction_plot_data["prediction"].min(),
        )

        maximum = max(
            prediction_plot_data["lap_time_delta"].max(),
            prediction_plot_data["prediction"].max(),
        )

        fig.add_trace(
            go.Scatter(
                x=[minimum, maximum],
                y=[minimum, maximum],
                mode="lines",
                name="Ideal prediction",
                line=dict(
                    dash="dash",
                    color="#E10600",
                ),
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    st.caption(
        "Negative R² indicates performance worse than predicting "
        "the held-out target mean under the standard R² definition."
    )


# ============================================================
# PAGE 4: EVENT IMPACT
# ============================================================

elif page == "Event Impact":

    st.header("SAFETY CAR AND VSC EXPOSURE ANALYSIS")

    st.markdown(
        """
        Event exposure is calculated from timestamp overlap between
        lap intervals and race-control neutralisation intervals.

        - **NO_EVENT:** no measured overlap.
        - **PARTIAL_EVENT:** overlap below 50% of the lap interval.
        - **MAJORITY_EVENT:** overlap of at least 50%.
        """
    )

    if not event_metrics.empty:

        st.subheader("Model error by event exposure")

        selected_event_model = st.selectbox(
            "Select model",
            sorted(event_metrics["model"].unique()),
        )

        event_model_data = event_metrics[
            event_metrics["model"] == selected_event_model
        ].copy()

        col1, col2 = st.columns(2)

        with col1:
            fig = px.bar(
                event_model_data,
                x="event_exposure",
                y="MAE",
                color="event_exposure",
                title="MAE by event exposure",
                labels={
                    "event_exposure": "Event exposure",
                    "MAE": "MAE (seconds)",
                },
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        with col2:
            fig = px.bar(
                event_model_data,
                x="event_exposure",
                y="records",
                color="event_exposure",
                title="Number of evaluated laps",
                labels={
                    "event_exposure": "Event exposure",
                    "records": "Laps",
                },
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        st.dataframe(
            event_model_data.round(4),
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Event exposure in prediction dataset")

    exposure_counts = (
        df["event_exposure"]
        .value_counts()
        .rename_axis("Exposure")
        .reset_index(name="Laps")
    )

    col1, col2 = st.columns(2)

    with col1:
        fig = px.pie(
            exposure_counts,
            names="Exposure",
            values="Laps",
            title="Prediction laps by event exposure",
            hole=0.5,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.bar(
            exposure_counts,
            x="Exposure",
            y="Laps",
            color="Exposure",
            title="Event exposure record counts",
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Race-control timestamp audit")

    audit = data["event_audit"]

    if not audit.empty:

        event_race_summary = (
            audit.groupby(
                ["race_name", "event_exposure"]
            )
            .size()
            .reset_index(name="Lap records")
        )

        fig = px.bar(
            event_race_summary,
            x="race_name",
            y="Lap records",
            color="event_exposure",
            barmode="stack",
            title="Lap records by race and event exposure",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

        st.dataframe(
            event_race_summary,
            use_container_width=True,
            hide_index=True,
        )

    st.warning(
        """
        Event-exposed samples are small compared with normal laps.
        Their larger errors show an association in this dataset,
        not proof that neutralisation alone caused the errors.
        """
    )


# ============================================================
# PAGE 5: DATA QUALITY
# ============================================================

elif page == "Data Quality":

    st.header("DATA QUALITY AND VALIDATION")

    validation = data["validation"]

    if not validation.empty:

        passed = (
            validation["status"].astype(str).str.upper() == "PASS"
        ).sum()

        failed = (
            validation["status"].astype(str).str.upper() == "FAIL"
        ).sum()

        col1, col2, col3 = st.columns(3)

        with col1:
            metric_card(
                "VALIDATION CHECKS",
                len(validation),
            )

        with col2:
            metric_card(
                "PASSED",
                int(passed),
            )

        with col3:
            metric_card(
                "FAILED",
                int(failed),
            )

        st.subheader("Final dataset validation checks")

        st.dataframe(
            validation,
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Calibration and stint eligibility")

    calibration = data["calibration_summary"]

    if not calibration.empty:

        status_counts = (
            calibration["status"]
            .value_counts()
            .rename_axis("Status")
            .reset_index(name="Stints")
        )

        col1, col2 = st.columns(2)

        with col1:
            fig = px.pie(
                status_counts,
                names="Status",
                values="Stints",
                title="Stint calibration status",
                hole=0.5,
            )
            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        with col2:
            fig = px.bar(
                status_counts,
                x="Status",
                y="Stints",
                color="Status",
                title="Stints by calibration status",
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        st.dataframe(
            status_counts,
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Baseline pace shift")

    drift = data["baseline_drift"]

    if not drift.empty:

        race_drift = (
            drift.groupby("race_name")
            .agg(
                median_pace_shift=("pace_shift", "median"),
                mean_pace_shift=("pace_shift", "mean"),
                stints=("pace_shift", "count"),
            )
            .reset_index()
        )

        fig = px.bar(
            race_drift,
            x="race_name",
            y="median_pace_shift",
            color="median_pace_shift",
            color_continuous_scale="RdYlGn_r",
            title="Median prediction-period pace shift by race",
            labels={
                "race_name": "Race",
                "median_pace_shift": "Pace shift (seconds)",
            },
        )

        fig.add_hline(
            y=0,
            line_dash="dash",
            line_color="#A5ACB8",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

        st.dataframe(
            race_drift.round(3),
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "Negative pace shift means the median prediction-period "
            "lap time was faster than the calibration-period median. "
            "This shift is not necessarily caused by tyre condition."
        )

    st.subheader("Prediction dataset preview")

    st.dataframe(
        df.head(100),
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# PAGE 6: DOWNLOADS
# ============================================================

elif page == "Downloads":

    st.header("DOWNLOAD PROJECT DATA")
    st.markdown(
        "Download the filtered dataset, model evaluation summary, "
        "and out-of-fold prediction results."
    )

    st.divider()

    # --------------------------------------------------------
    # 1. FILTERED TYRE DATASET
    # --------------------------------------------------------

    st.subheader("1. Filtered Tyre Dataset")
    st.write(f"Records available: **{len(filtered):,}**")
    st.caption(
        "This is the processed prediction dataset after applying "
        "the race, compound, and event-exposure sidebar filters."
    )

    st.download_button(
        label="Download Filtered Dataset (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="f1_filtered_tyre_dataset.csv",
        mime="text/csv",
        disabled=filtered.empty,
        key="download_filtered_dataset",
    )

    st.divider()

    # --------------------------------------------------------
    # 2. OVERALL MODEL PERFORMANCE
    # --------------------------------------------------------

    st.subheader("2. Model Performance Comparison")
    download_model_summary = data["model_summary"].copy()

    st.dataframe(
        download_model_summary.round(4),
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        label="Download Model Performance (CSV)",
        data=download_model_summary.to_csv(index=False).encode("utf-8"),
        file_name="f1_model_performance_comparison.csv",
        mime="text/csv",
        disabled=download_model_summary.empty,
        key="download_model_summary",
    )

    st.info(
        "These are the overall Leave-One-Race-Out metrics. They are "
        "not recalculated when the sidebar filters change."
    )

    st.divider()

    # --------------------------------------------------------
    # 3. FILTERED OUT-OF-FOLD PREDICTIONS
    # --------------------------------------------------------

    st.subheader("3. Model Prediction Results")

    prediction_download = data["predictions"].copy()

    prediction_download = prediction_download[
        prediction_download["race_name"].isin(selected_races)
        & prediction_download["compound"].isin(selected_compounds)
        & prediction_download["event_exposure"].isin(selected_exposures)
    ].copy()

    download_models = sorted(
        prediction_download["model"].dropna().unique().tolist()
    )

    model_options = ["All Models"] + download_models

    selected_download_model = st.selectbox(
        "Select model for prediction download",
        model_options,
        key="download_prediction_model",
    )

    if selected_download_model != "All Models":
        prediction_download = prediction_download[
            prediction_download["model"] == selected_download_model
        ].copy()

    st.write(
        f"Prediction records available: **{len(prediction_download):,}**"
    )
    st.caption(
        "The prediction report contains out-of-fold model outputs. "
        "It includes actual lap-time delta, prediction, prediction error, "
        "absolute error, and event-exposure fields."
    )

    if not prediction_download.empty:
        st.dataframe(
            prediction_download.head(20),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No prediction records match the current filters.")

    st.download_button(
        label="Download Prediction Results (CSV)",
        data=prediction_download.to_csv(index=False).encode("utf-8"),
        file_name="f1_filtered_prediction_results.csv",
        mime="text/csv",
        disabled=prediction_download.empty,
        key="download_prediction_results",
    )

    st.caption(
        "Interpretation note: the target is a calibration-relative "
        "lap-time proxy, not a direct measurement of physical tyre wear."
    )


# ============================================================
# 8. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#A5ACB8; padding:10px;">
        <strong style="color:#E10600;">
            F1 TYRE DEGRADATION PREDICTION
        </strong>
        <br>
        2024 Multi-Race Data Science Study
        <br><br>
        Python · Pandas · Scikit-learn · Plotly · Streamlit · OpenF1
        <br><br>
        <small>
        Calibration-relative lap-time changes are proxies,
        not direct tyre-wear measurements.
        </small>
    </div>
    """,
    unsafe_allow_html=True,
)
