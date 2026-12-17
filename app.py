"""Student Performance Analytics Dashboard built with Streamlit and Plotly."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Student Performance Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

PALETTE = {
    "primary": "#2563EB",
    "secondary": "#0EA5E9",
    "accent": "#8B5CF6",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "mat": "#2563EB",
    "por": "#10B981",
}

SCHOOL_LABELS = {
    "GP": "Gabriel Pereira (GP)",
    "MS": "Mousinho da Silveira (MS)",
}

ADDRESS_LABELS = {"U": "Urban", "R": "Rural"}
SEX_LABELS = {"F": "Female", "M": "Male"}
FAMSIZE_LABELS = {"LE3": "<= 3 members", "GT3": "> 3 members"}
PSTATUS_LABELS = {"T": "Living Together", "A": "Apart"}
EDU_LABELS = {
    0: "0 - None",
    1: "1 - Primary (4th)",
    2: "2 - 5th to 9th",
    3: "3 - Secondary",
    4: "4 - Higher Ed",
}
STUDYTIME_LABELS = {
    1: "1 - <2 hrs/wk",
    2: "2 - 2 to 5 hrs/wk",
    3: "3 - 5 to 10 hrs/wk",
    4: "4 - >10 hrs/wk",
}
TRAVELTIME_LABELS = {
    1: "1 - <15 min",
    2: "2 - 15 to 30 min",
    3: "3 - 30 to 60 min",
    4: "4 - >60 min",
}
BINARY_FACTOR_LABELS = {
    "higher": "Wants Higher Education",
    "internet": "Home Internet Access",
    "schoolsup": "Extra School Support",
    "famsup": "Family Educational Support",
    "paid": "Extra Paid Classes",
    "activities": "Extracurricular Activities",
    "nursery": "Attended Nursery School",
    "romantic": "In a Romantic Relationship",
}

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 10px;
        padding: 0.85rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Data Loading & Enrichment
# ---------------------------------------------------------------------------
def _enrich_dataframe(df: pd.DataFrame, subject: str) -> pd.DataFrame:
    """Standardize columns and compute analytical features for a subject dataset."""
    out = df.copy()
    if "Unnamed: 0" in out.columns:
        out = out.drop(columns=["Unnamed: 0"])

    out["subject"] = subject
    out["school_name"] = out["school"].map(SCHOOL_LABELS).fillna(out["school"])
    out["sex_label"] = out["sex"].map(SEX_LABELS).fillna(out["sex"])
    out["address_label"] = out["address"].map(ADDRESS_LABELS).fillna(out["address"])
    out["famsize_label"] = out["famsize"].map(FAMSIZE_LABELS).fillna(out["famsize"])
    out["pstatus_label"] = out["Pstatus"].map(PSTATUS_LABELS).fillna(out["Pstatus"])
    out["studytime_label"] = out["studytime"].map(STUDYTIME_LABELS).fillna(out["studytime"].astype(str))
    out["traveltime_label"] = out["traveltime"].map(TRAVELTIME_LABELS).fillna(out["traveltime"].astype(str))
    out["medu_label"] = out["Medu"].map(EDU_LABELS).fillna(out["Medu"].astype(str))
    out["fedu_label"] = out["Fedu"].map(EDU_LABELS).fillna(out["Fedu"].astype(str))

    out["avg_grade"] = out[["G1", "G2", "G3"]].mean(axis=1).round(2)
    out["grade_change"] = out["G3"] - out["G1"]
    out["parent_edu_avg"] = ((out["Medu"] + out["Fedu"]) / 2.0).round(2)
    out["total_alc"] = out["Dalc"] + out["Walc"]
    out["performance_tier"] = pd.cut(
        out["G3"],
        bins=[-1, 9, 11, 15, 20],
        labels=[
            "At Risk (0-9)",
            "Pass (10-11)",
            "Good (12-15)",
            "Excellent (16-20)",
        ],
    ).astype(str)
    return out


@st.cache_data(show_spinner=False)
def load_datasets(base_dir: str) -> pd.DataFrame:
    """Load mat2.csv and por2.csv from the workspace directory."""
    root = Path(base_dir)
    frames: list[pd.DataFrame] = []

    sources = [
        ("mat2.csv", "Mathematics"),
        ("por2.csv", "Portuguese"),
    ]
    for filename, subject in sources:
        file_path = root / filename
        if file_path.exists():
            raw = pd.read_csv(file_path, index_col=0)
            frames.append(_enrich_dataframe(raw, subject))

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def fit_grade_linear_model(df: pd.DataFrame) -> tuple[np.ndarray, list[str], float] | None:
    """Fit a transparent OLS linear model predicting G3 from key student attributes."""
    feature_cols = [
        "G1",
        "G2",
        "studytime",
        "failures",
        "absences",
        "Medu",
        "Fedu",
        "Dalc",
        "Walc",
        "goout",
    ]
    if len(df) < len(feature_cols) + 5:
        return None

    X = df[feature_cols].to_numpy(dtype=float)
    y = df["G3"].to_numpy(dtype=float)
    X_design = np.column_stack([np.ones(len(X)), X])

    coeffs, _, _, _ = np.linalg.lstsq(X_design, y, rcond=None)
    preds = X_design @ coeffs
    ss_res = float(np.sum((y - preds) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    return coeffs, feature_cols, r2


# ---------------------------------------------------------------------------
# Sidebar Filters
# ---------------------------------------------------------------------------
def apply_sidebar_filters(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Render sidebar controls and return filtered dataframe plus pass threshold."""
    st.sidebar.header("Filters & Settings")

    available_subjects = sorted(df["subject"].unique().tolist())
    subject_choice = st.sidebar.radio(
        "Dataset / Subject",
        options=["All Subjects", *available_subjects],
        index=0,
    )

    pass_threshold = st.sidebar.slider(
        "Pass Grade Threshold (G3 out of 20)",
        min_value=5,
        max_value=15,
        value=10,
        step=1,
    )

    with st.sidebar.expander("Demographics", expanded=True):
        schools = st.multiselect(
            "School",
            options=sorted(df["school"].unique()),
            default=sorted(df["school"].unique()),
            format_func=lambda x: SCHOOL_LABELS.get(x, x),
        )
        sexes = st.multiselect(
            "Sex",
            options=sorted(df["sex"].unique()),
            default=sorted(df["sex"].unique()),
            format_func=lambda x: SEX_LABELS.get(x, x),
        )
        addresses = st.multiselect(
            "Home Address",
            options=sorted(df["address"].unique()),
            default=sorted(df["address"].unique()),
            format_func=lambda x: ADDRESS_LABELS.get(x, x),
        )
        age_min, age_max = int(df["age"].min()), int(df["age"].max())
        age_range = st.slider(
            "Age Range",
            min_value=age_min,
            max_value=age_max,
            value=(age_min, age_max),
        )

    with st.sidebar.expander("Academic & Support", expanded=False):
        study_opts = sorted(df["studytime"].unique())
        study_selected = st.multiselect(
            "Weekly Study Time",
            options=study_opts,
            default=study_opts,
            format_func=lambda x: STUDYTIME_LABELS.get(x, str(x)),
        )
        failure_opts = sorted(df["failures"].unique())
        failures_selected = st.multiselect(
            "Past Class Failures",
            options=failure_opts,
            default=failure_opts,
        )
        higher_opts = st.multiselect(
            "Aspires to Higher Education",
            options=["yes", "no"],
            default=["yes", "no"],
        )
        internet_opts = st.multiselect(
            "Home Internet Access",
            options=["yes", "no"],
            default=["yes", "no"],
        )

    exclude_zero_g3 = st.sidebar.checkbox(
        "Exclude G3 = 0 records",
        value=False,
        help="In this dataset, G3 = 0 typically indicates dropouts or ungraded absences.",
    )

    filtered = df.copy()
    if subject_choice != "All Subjects":
        filtered = filtered[filtered["subject"] == subject_choice]

    filtered = filtered[
        filtered["school"].isin(schools)
        & filtered["sex"].isin(sexes)
        & filtered["address"].isin(addresses)
        & filtered["age"].between(age_range[0], age_range[1])
        & filtered["studytime"].isin(study_selected)
        & filtered["failures"].isin(failures_selected)
        & filtered["higher"].isin(higher_opts)
        & filtered["internet"].isin(internet_opts)
    ]

    if exclude_zero_g3:
        filtered = filtered[filtered["G3"] > 0]

    filtered = filtered.copy()
    filtered["passed"] = filtered["G3"] >= pass_threshold

    st.sidebar.divider()
    st.sidebar.caption(
        f"Showing **{len(filtered):,}** of **{len(df):,}** student records "
        f"({(len(filtered) / len(df) * 100):.1f}%)."
    )
    return filtered, pass_threshold


# ---------------------------------------------------------------------------
# Tab Renderers
# ---------------------------------------------------------------------------
def render_overview_tab(df: pd.DataFrame, pass_threshold: int) -> None:
    """Render grade distributions, subject comparisons, and term progression."""
    col_left, col_right = st.columns([1.4, 1.0])

    with col_left:
        grade_stage = st.radio(
            "Inspect Grade Distribution",
            options=["G3 (Final)", "G2 (Second Period)", "G1 (First Period)"],
            horizontal=True,
        )
        grade_col = grade_stage.split()[0]

        fig_hist = px.histogram(
            df,
            x=grade_col,
            color="subject",
            barmode="overlay",
            nbins=21,
            opacity=0.72,
            color_discrete_map={"Mathematics": PALETTE["mat"], "Portuguese": PALETTE["por"]},
            title=f"{grade_stage} Grade Distribution by Subject",
            labels={grade_col: f"{grade_stage} Score (0-20)", "subject": "Subject"},
        )
        fig_hist.add_vline(
            x=pass_threshold,
            line_dash="dash",
            line_color=PALETTE["danger"],
            annotation_text=f"Pass ({pass_threshold})",
            annotation_position="top right",
        )
        fig_hist.update_layout(height=380, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_hist, use_container_width=True)

    with col_right:
        tier_order = [
            "Excellent (16-20)",
            "Good (12-15)",
            "Pass (10-11)",
            "At Risk (0-9)",
        ]
        tier_counts = (
            df["performance_tier"]
            .value_counts()
            .reindex(tier_order, fill_value=0)
            .reset_index()
        )
        tier_counts.columns = ["Tier", "Students"]

        fig_tier = px.pie(
            tier_counts,
            names="Tier",
            values="Students",
            hole=0.52,
            color="Tier",
            color_discrete_map={
                "Excellent (16-20)": PALETTE["success"],
                "Good (12-15)": PALETTE["primary"],
                "Pass (10-11)": PALETTE["warning"],
                "At Risk (0-9)": PALETTE["danger"],
            },
            title="Final Grade (G3) Performance Tiers",
        )
        fig_tier.update_traces(textposition="inside", textinfo="percent+label")
        fig_tier.update_layout(height=380, showlegend=False, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_tier, use_container_width=True)

    col_a, col_b = st.columns(2)

    with col_a:
        stage_df = (
            df.groupby("subject")[["G1", "G2", "G3"]]
            .mean()
            .reset_index()
            .melt(id_vars="subject", var_name="Term", value_name="Mean Grade")
        )
        fig_prog = px.line(
            stage_df,
            x="Term",
            y="Mean Grade",
            color="subject",
            markers=True,
            color_discrete_map={"Mathematics": PALETTE["mat"], "Portuguese": PALETTE["por"]},
            title="Average Grade Trajectory (G1 → G2 → G3)",
        )
        fig_prog.update_yaxes(range=[0, 20])
        fig_prog.update_layout(height=340, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_prog, use_container_width=True)

    with col_b:
        fig_box = px.box(
            df,
            x="school_name",
            y="G3",
            color="sex_label",
            points="outliers",
            color_discrete_map={"Female": PALETTE["accent"], "Male": PALETTE["secondary"]},
            title="Final Grade (G3) by School & Sex",
            labels={"school_name": "School", "G3": "Final Grade (G3)", "sex_label": "Sex"},
        )
        fig_box.add_hline(y=pass_threshold, line_dash="dot", line_color=PALETTE["danger"])
        fig_box.update_layout(height=340, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_box, use_container_width=True)


def render_drivers_tab(df: pd.DataFrame, pass_threshold: int) -> None:
    """Render study habits, failures, absences, alcohol, and support factor charts."""
    col1, col2 = st.columns(2)

    with col1:
        study_stats = (
            df.groupby(["studytime", "studytime_label"], as_index=False)
            .agg(mean_g3=("G3", "mean"), pass_rate=("passed", "mean"), count=("G3", "size"))
            .sort_values("studytime")
        )
        study_stats["pass_pct"] = (study_stats["pass_rate"] * 100).round(1)

        fig_study = px.bar(
            study_stats,
            x="studytime_label",
            y="mean_g3",
            text=study_stats["mean_g3"].round(2),
            color="pass_pct",
            color_continuous_scale="Blues",
            title="Weekly Study Time vs. Mean Final Grade (G3)",
            labels={
                "studytime_label": "Weekly Study Time",
                "mean_g3": "Mean G3",
                "pass_pct": "Pass Rate (%)",
            },
            hover_data={"count": True, "pass_pct": True},
        )
        fig_study.update_traces(textposition="outside")
        fig_study.update_yaxes(range=[0, 20])
        fig_study.update_layout(height=360, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_study, use_container_width=True)

    with col2:
        fail_stats = (
            df.groupby("failures", as_index=False)
            .agg(mean_g3=("G3", "mean"), pass_rate=("passed", "mean"), count=("G3", "size"))
            .sort_values("failures")
        )
        fail_stats["pass_pct"] = (fail_stats["pass_rate"] * 100).round(1)

        fig_fail = px.bar(
            fail_stats,
            x="failures",
            y="mean_g3",
            text=fail_stats["pass_pct"].apply(lambda v: f"{v:.0f}% pass"),
            color="mean_g3",
            color_continuous_scale="RdYlGn",
            range_color=[4, 15],
            title="Past Class Failures vs. Final Grade & Pass Rate",
            labels={"failures": "Past Failures (3 = 3 or more)", "mean_g3": "Mean G3"},
            hover_data={"count": True, "pass_pct": True},
        )
        fig_fail.update_traces(textposition="outside")
        fig_fail.update_yaxes(range=[0, 20])
        fig_fail.update_layout(height=360, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_fail, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        corr_abs = df["absences"].corr(df["G3"])
        corr_text = f"r = {corr_abs:.2f}" if pd.notna(corr_abs) else "r = N/A"
        fig_abs = px.scatter(
            df,
            x="absences",
            y="G3",
            color="subject",
            opacity=0.65,
            color_discrete_map={"Mathematics": PALETTE["mat"], "Portuguese": PALETTE["por"]},
            title=f"School Absences vs. Final Grade ({corr_text})",
            labels={"absences": "Number of Absences", "G3": "Final Grade (G3)"},
            hover_data=["age", "sex_label", "studytime_label", "failures"],
        )
        fig_abs.add_hline(y=pass_threshold, line_dash="dash", line_color=PALETTE["danger"])
        fig_abs.update_layout(height=360, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_abs, use_container_width=True)

    with col4:
        alc_pivot = (
            df.groupby(["Dalc", "Walc"], as_index=False)
            .agg(mean_g3=("G3", "mean"), count=("G3", "size"))
            .pivot(index="Dalc", columns="Walc", values="mean_g3")
        )
        fig_alc = px.imshow(
            alc_pivot,
            text_auto=".1f",
            aspect="auto",
            color_continuous_scale="RdYlGn",
            origin="lower",
            title="Mean G3 by Workday (Dalc) & Weekend (Walc) Alcohol Use",
            labels={"x": "Weekend Alcohol (1=Low, 5=High)", "y": "Workday Alcohol (1-5)", "color": "Mean G3"},
        )
        fig_alc.update_layout(height=360, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_alc, use_container_width=True)

    st.subheader("Support & Lifestyle Factor Impact")
    selected_factor = st.selectbox(
        "Compare outcomes across binary factor:",
        options=list(BINARY_FACTOR_LABELS.keys()),
        format_func=lambda k: BINARY_FACTOR_LABELS[k],
    )
    factor_summary = (
        df.groupby([selected_factor, "subject"], as_index=False)
        .agg(
            mean_g3=("G3", "mean"),
            pass_rate=("passed", "mean"),
            mean_absences=("absences", "mean"),
            students=("G3", "size"),
        )
    )
    factor_summary["pass_pct"] = (factor_summary["pass_rate"] * 100).round(1)

    f_col1, f_col2 = st.columns(2)
    with f_col1:
        fig_f1 = px.bar(
            factor_summary,
            x=selected_factor,
            y="mean_g3",
            color="subject",
            barmode="group",
            text=factor_summary["mean_g3"].round(2),
            color_discrete_map={"Mathematics": PALETTE["mat"], "Portuguese": PALETTE["por"]},
            title=f"Mean G3 by {BINARY_FACTOR_LABELS[selected_factor]}",
            labels={selected_factor: BINARY_FACTOR_LABELS[selected_factor], "mean_g3": "Mean G3"},
        )
        fig_f1.update_traces(textposition="outside")
        fig_f1.update_yaxes(range=[0, 20])
        fig_f1.update_layout(height=320, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_f1, use_container_width=True)

    with f_col2:
        fig_f2 = px.bar(
            factor_summary,
            x=selected_factor,
            y="pass_pct",
            color="subject",
            barmode="group",
            text=factor_summary["pass_pct"].apply(lambda x: f"{x:.1f}%"),
            color_discrete_map={"Mathematics": PALETTE["mat"], "Portuguese": PALETTE["por"]},
            title=f"Pass Rate (%) by {BINARY_FACTOR_LABELS[selected_factor]}",
            labels={selected_factor: BINARY_FACTOR_LABELS[selected_factor], "pass_pct": "Pass Rate (%)"},
        )
        fig_f2.update_traces(textposition="outside")
        fig_f2.update_yaxes(range=[0, 110])
        fig_f2.update_layout(height=320, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_f2, use_container_width=True)


def render_family_tab(df: pd.DataFrame) -> None:
    """Render parental education, occupations, and household context charts."""
    col1, col2 = st.columns(2)

    with col1:
        edu_long = pd.concat(
            [
                df[["Medu", "G3"]].rename(columns={"Medu": "Level"}).assign(Parent="Mother"),
                df[["Fedu", "G3"]].rename(columns={"Fedu": "Level"}).assign(Parent="Father"),
            ],
            ignore_index=True,
        )
        edu_agg = (
            edu_long.groupby(["Level", "Parent"], as_index=False)
            .agg(mean_g3=("G3", "mean"), count=("G3", "size"))
            .sort_values("Level")
        )
        edu_agg["Level Label"] = edu_agg["Level"].map(EDU_LABELS)

        fig_edu = px.bar(
            edu_agg,
            x="Level Label",
            y="mean_g3",
            color="Parent",
            barmode="group",
            text=edu_agg["mean_g3"].round(2),
            color_discrete_map={"Mother": PALETTE["primary"], "Father": PALETTE["accent"]},
            title="Parental Education Level vs. Mean Final Grade (G3)",
            labels={"Level Label": "Education Level", "mean_g3": "Mean G3"},
        )
        fig_edu.update_traces(textposition="outside")
        fig_edu.update_yaxes(range=[0, 20])
        fig_edu.update_layout(height=360, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_edu, use_container_width=True)

    with col2:
        job_long = pd.concat(
            [
                df[["Mjob", "G3"]].rename(columns={"Mjob": "Occupation"}).assign(Parent="Mother"),
                df[["Fjob", "G3"]].rename(columns={"Fjob": "Occupation"}).assign(Parent="Father"),
            ],
            ignore_index=True,
        )
        job_agg = (
            job_long.groupby(["Occupation", "Parent"], as_index=False)
            .agg(mean_g3=("G3", "mean"), count=("G3", "size"))
            .sort_values("mean_g3", ascending=False)
        )
        fig_job = px.bar(
            job_agg,
            x="Occupation",
            y="mean_g3",
            color="Parent",
            barmode="group",
            text=job_agg["mean_g3"].round(2),
            color_discrete_map={"Mother": PALETTE["primary"], "Father": PALETTE["accent"]},
            title="Parental Occupation vs. Mean Final Grade (G3)",
            labels={"mean_g3": "Mean G3"},
        )
        fig_job.update_traces(textposition="outside")
        fig_job.update_yaxes(range=[0, 20])
        fig_job.update_layout(height=360, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_job, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        reason_agg = (
            df.groupby("reason", as_index=False)
            .agg(mean_g3=("G3", "mean"), pass_rate=("passed", "mean"), count=("G3", "size"))
            .sort_values("mean_g3", ascending=False)
        )
        fig_reason = px.bar(
            reason_agg,
            x="reason",
            y="mean_g3",
            text=reason_agg["count"].apply(lambda c: f"n={c}"),
            color="mean_g3",
            color_continuous_scale="Teal",
            title="Reason for Choosing School vs. Mean G3",
            labels={"reason": "School Choice Reason", "mean_g3": "Mean G3"},
        )
        fig_reason.update_traces(textposition="outside")
        fig_reason.update_yaxes(range=[0, 20])
        fig_reason.update_layout(height=340, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_reason, use_container_width=True)

    with col4:
        travel_agg = (
            df.groupby(["traveltime", "traveltime_label", "address_label"], as_index=False)
            .agg(mean_g3=("G3", "mean"), count=("G3", "size"))
            .sort_values("traveltime")
        )
        fig_travel = px.bar(
            travel_agg,
            x="traveltime_label",
            y="mean_g3",
            color="address_label",
            barmode="group",
            text=travel_agg["mean_g3"].round(2),
            color_discrete_map={"Urban": PALETTE["secondary"], "Rural": PALETTE["warning"]},
            title="Commute Travel Time & Area vs. Mean G3",
            labels={"traveltime_label": "Home-to-School Travel Time", "mean_g3": "Mean G3", "address_label": "Area"},
        )
        fig_travel.update_traces(textposition="outside")
        fig_travel.update_yaxes(range=[0, 20])
        fig_travel.update_layout(height=340, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_travel, use_container_width=True)


def render_correlations_risk_tab(df: pd.DataFrame, pass_threshold: int) -> None:
    """Render correlation analysis, OLS grade estimator, and at-risk student explorer."""
    num_cols = [
        "G3",
        "G2",
        "G1",
        "failures",
        "studytime",
        "Medu",
        "Fedu",
        "age",
        "traveltime",
        "goout",
        "Dalc",
        "Walc",
        "absences",
        "freetime",
        "famrel",
        "health",
    ]
    corr_matrix = df[num_cols].corr().round(2)

    col_left, col_right = st.columns([1.1, 1.2])

    with col_left:
        g3_corr = (
            corr_matrix["G3"]
            .drop("G3")
            .dropna()
            .sort_values()
            .reset_index()
        )
        g3_corr.columns = ["Feature", "Correlation"]
        g3_corr["Direction"] = np.where(g3_corr["Correlation"] >= 0, "Positive", "Negative")

        fig_corr_bar = px.bar(
            g3_corr,
            x="Correlation",
            y="Feature",
            color="Direction",
            orientation="h",
            text=g3_corr["Correlation"].round(2),
            color_discrete_map={"Positive": PALETTE["success"], "Negative": PALETTE["danger"]},
            title="Feature Correlations with Final Grade (G3)",
        )
        fig_corr_bar.update_traces(textposition="outside")
        fig_corr_bar.update_xaxes(range=[-1.05, 1.05])
        fig_corr_bar.update_layout(height=450, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_corr_bar, use_container_width=True)

    with col_right:
        fig_heat = px.imshow(
            corr_matrix,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
            title="Numeric Feature Correlation Matrix",
        )
        fig_heat.update_layout(height=450, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_heat, use_container_width=True)

    st.divider()

    # Interactive OLS What-If Estimator
    st.subheader("Interactive G3 Grade Estimator (OLS Regression on Filtered Cohort)")
    model_result = fit_grade_linear_model(df)
    if model_result is None:
        st.info("Not enough rows in the current filter selection to fit the regression estimator.")
    else:
        coeffs, feature_cols, r2 = model_result
        st.caption(
            f"Transparent linear regression fitted on **{len(df):,}** filtered records "
            f"(in-sample R² = **{r2:.3f}**). Adjust inputs below to test scenarios."
        )
        s1, s2, s3, s4, s5 = st.columns(5)
        in_g1 = s1.slider("G1 Score", 0, 20, int(round(df["G1"].mean())))
        in_g2 = s2.slider("G2 Score", 0, 20, int(round(df["G2"].mean())))
        in_study = s3.slider("Study Time (1-4)", 1, 4, 2)
        in_fail = s4.slider("Past Failures (0-3)", 0, 3, 0)
        in_abs = s5.slider("Absences", 0, 50, int(round(df["absences"].median())))

        input_vec = np.array(
            [
                1.0,
                float(in_g1),
                float(in_g2),
                float(in_study),
                float(in_fail),
                float(in_abs),
                float(df["Medu"].median()),
                float(df["Fedu"].median()),
                float(df["Dalc"].median()),
                float(df["Walc"].median()),
                float(df["goout"].median()),
            ]
        )
        predicted_g3 = float(np.clip(input_vec @ coeffs, 0.0, 20.0))
        status_label = "Projected Pass" if predicted_g3 >= pass_threshold else "Projected At-Risk"
        st.metric(
            label="Estimated Final Grade (G3)",
            value=f"{predicted_g3:.2f} / 20",
            delta=f"{status_label} (threshold {pass_threshold})",
            delta_color="normal" if predicted_g3 >= pass_threshold else "inverse",
        )

    st.divider()

    # At-Risk & Raw Data Explorer
    st.subheader("Student Cohort & Early-Warning Explorer")
    view_mode = st.radio(
        "Cohort View",
        options=[
            "At-Risk Students (G3 < threshold)",
            "Sharp Decliners (G3 - G1 <= -3)",
            "High Absences (>= 10)",
            "All Filtered Students",
        ],
        horizontal=True,
    )

    if view_mode == "At-Risk Students (G3 < threshold)":
        table_df = df[df["G3"] < pass_threshold]
    elif view_mode == "Sharp Decliners (G3 - G1 <= -3)":
        table_df = df[df["grade_change"] <= -3]
    elif view_mode == "High Absences (>= 10)":
        table_df = df[df["absences"] >= 10]
    else:
        table_df = df

    display_cols = [
        "subject",
        "school",
        "sex",
        "age",
        "address",
        "studytime",
        "failures",
        "absences",
        "higher",
        "internet",
        "schoolsup",
        "Dalc",
        "Walc",
        "G1",
        "G2",
        "G3",
        "grade_change",
        "performance_tier",
    ]
    sorted_table = table_df[display_cols].sort_values(["G3", "absences"], ascending=[True, False])
    st.dataframe(sorted_table, use_container_width=True, height=340)

    csv_bytes = sorted_table.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"Download Shown Cohort CSV ({len(sorted_table):,} rows)",
        data=csv_bytes,
        file_name="student_analytics_cohort.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Main Application Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    """Run the Streamlit Student Performance Analytics dashboard."""
    st.title("🎓 Student Performance Analytics Dashboard")
    st.caption(
        "Interactive exploratory analytics across Mathematics (`mat2.csv`) "
        "and Portuguese (`por2.csv`) secondary student cohorts."
    )

    data_dir = Path(__file__).resolve().parent
    raw_df = load_datasets(str(data_dir))

    if raw_df.empty:
        st.error(
            "No dataset files found. Ensure `mat2.csv` and/or `por2.csv` are placed "
            f"in `{data_dir}`."
        )
        st.stop()

    filtered_df, pass_threshold = apply_sidebar_filters(raw_df)

    if filtered_df.empty:
        st.warning("No student records match the current filter selection. Widen your sidebar filters.")
        st.stop()

    # Top-level KPI row
    overall_mean_g3 = float(raw_df["G3"].mean())
    filtered_mean_g3 = float(filtered_df["G3"].mean())
    pass_rate = float(filtered_df["passed"].mean() * 100)
    at_risk_count = int((filtered_df["G3"] < pass_threshold).sum())
    zero_g3_count = int((filtered_df["G3"] == 0).sum())
    mean_absences = float(filtered_df["absences"].mean())
    mean_change = float(filtered_df["grade_change"].mean())

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Students Selected", f"{len(filtered_df):,}", f"{len(filtered_df) / len(raw_df) * 100:.1f}% of total")
    k2.metric(
        "Mean Final Grade (G3)",
        f"{filtered_mean_g3:.2f} / 20",
        f"{filtered_mean_g3 - overall_mean_g3:+.2f} vs overall",
    )
    k3.metric(
        f"Pass Rate (G3 ≥ {pass_threshold})",
        f"{pass_rate:.1f}%",
        f"{mean_change:+.2f} avg G1→G3",
    )
    k4.metric(
        "At-Risk Students",
        f"{at_risk_count:,}",
        f"{zero_g3_count} with G3 = 0",
        delta_color="inverse",
    )
    k5.metric("Mean Absences", f"{mean_absences:.1f}", f"Median {filtered_df['absences'].median():.0f}")

    tab_overview, tab_drivers, tab_family, tab_risk = st.tabs(
        [
            "📊 Overview & Distributions",
            "📚 Academic & Behavioral Drivers",
            "🏠 Family & Socioeconomic",
            "🔍 Correlations & Risk Explorer",
        ]
    )

    with tab_overview:
        render_overview_tab(filtered_df, pass_threshold)

    with tab_drivers:
        render_drivers_tab(filtered_df, pass_threshold)

    with tab_family:
        render_family_tab(filtered_df)

    with tab_risk:
        render_correlations_risk_tab(filtered_df, pass_threshold)


if __name__ == "__main__":
    main()
