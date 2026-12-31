
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="SleepIQ Analytics",
    page_icon="🌙",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parent

# ==================================================
# DASHBOARD DESIGN
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #0f172a;
    color: #f8fafc;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stMetric"] {
    background-color: #1e293b;
    border: 1px solid #334155;
    padding: 20px;
    border-radius: 15px;
}

[data-testid="stMetricValue"] {
    color: #a5b4fc;
}

[data-testid="stMetricLabel"] {
    color: #e2e8f0;
}

.stButton > button,
.stFormSubmitButton > button {
    background-color: #6366f1;
    color: white;
    border: none;
    border-radius: 10px;
    width: 100%;
    padding: 12px;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3 {
    color: #f8fafc;
}

</style>
""", unsafe_allow_html=True)

# ==================================================
# LOAD DATASET
# ==================================================

@st.cache_data
def load_data():

    data = pd.read_csv(
        ROOT / "sleep_health_dataset.csv"
    )

    data.columns = data.columns.str.strip()

    data["Target"] = pd.cut(
        data["sleep_quality_score"],
        bins=[0, 4, 7, 10],
        labels=["Poor", "Moderate", "Good"]
    )

    return data


@st.cache_data
def load_results():

    return pd.read_csv(ROOT / "results.csv")


# ==================================================
# LOAD MODELS
# ==================================================

@st.cache_resource
def load_models():

    return {
        "Logistic Regression": joblib.load(
            ROOT / "logistic_model.pkl"
        ),

        "SVM": joblib.load(
            ROOT / "svm_model.pkl"
        ),

        "Naive Bayes": joblib.load(
            ROOT / "naivebayes_model.pkl"
        ),

        "Decision Tree": joblib.load(
            ROOT / "decisiontree_model.pkl"
        )
    }


# ==================================================
# LOAD PREPROCESSING FILES
# ==================================================

@st.cache_resource
def load_preprocessing():

    return (
        joblib.load(ROOT / "scaler.pkl"),
        joblib.load(ROOT / "num_imputer.pkl"),
        joblib.load(ROOT / "cat_imputer.pkl"),
        joblib.load(ROOT / "num_col.pkl"),
        joblib.load(ROOT / "cat_col.pkl"),
        joblib.load(ROOT / "features.pkl")
    )


try:

    df = load_data()

    results = load_results()

    models = load_models()

    (
        scaler,
        num_imputer,
        cat_imputer,
        num_col,
        cat_col,
        features
    ) = load_preprocessing()

    raw_train = pd.read_csv(
        ROOT / "raw_train.csv"
    )

except Exception as error:

    st.error(
        "Unable to load project files. "
        "Run all notebook cells first."
    )

    st.exception(error)

    st.stop()


# ==================================================
# DATASET COLUMNS
# ==================================================

numeric_columns = df.select_dtypes(
    include="number"
).columns.tolist()

numeric_columns = [
    col for col in numeric_columns
    if col != "person_id"
]

categorical_columns = df.select_dtypes(
    include=["object", "category", "bool", "str"]
).columns.tolist()

categorical_columns = [
    col for col in categorical_columns
    if col != "person_id"
]

class_order = ["Poor", "Moderate", "Good"]

class_colors = {
    "Poor": "#ef4444",
    "Moderate": "#f59e0b",
    "Good": "#10b981"
}

# ==================================================
# CHART DESIGN FUNCTION
# ==================================================

def show_chart(fig):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#1e293b",
        font=dict(color="#e2e8f0"),
        margin=dict(
            l=20, r=20, t=60, b=20
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ==================================================
# PREDICTION PREPROCESSING
# ==================================================

def preprocess_input(input_df):

    input_df = input_df.copy()

    input_df = input_df.reindex(
        columns=raw_train.columns
    )

    input_df[num_col] = num_imputer.transform(
        input_df[num_col]
    )

    input_df[cat_col] = cat_imputer.transform(
        input_df[cat_col]
    )

    input_df[num_col] = scaler.transform(
        input_df[num_col]
    )

    input_df = pd.get_dummies(
        input_df,
        columns=cat_col,
        dtype=int
    )

    input_df = input_df.reindex(
        columns=features,
        fill_value=0
    )

    return input_df


# ==================================================
# SIDEBAR NAVIGATION
# ==================================================

st.sidebar.title("🌙 SleepIQ Analytics")

st.sidebar.caption(
    "Sleep Quality Classification System"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Overview",
        "📊 Descriptive Statistics",
        "📈 Differential Statistics",
        "🔍 Feature Analysis",
        "🤖 Model Performance",
        "🎯 Live Prediction",
        "📁 Batch Prediction",
        "🧹 Data Quality"
    ]
)

st.sidebar.divider()

model_name = st.sidebar.selectbox(
    "Select Classification Model",
    results["Model"].tolist()
)

model = models[model_name]

score = results[
    results["Model"] == model_name
].iloc[0]

best_model_name = results.sort_values(
    "Validation F1",
    ascending=False
).iloc[0]["Model"]

st.sidebar.success(
    "Best Model: " + best_model_name
)

st.sidebar.caption(
    "Target: Sleep Quality"
)

st.sidebar.caption(
    "Classes: Poor, Moderate, Good"
)

# ==================================================
# MAIN HEADER
# ==================================================

st.title("🌙 SleepIQ Analytics Dashboard")

st.caption(
    "Machine Learning • Statistical Analysis • "
    "Sleep Quality Classification"
)

st.divider()

# ==================================================
# PAGE 1: OVERVIEW
# ==================================================

if page == "🏠 Overview":

    st.header("Dataset Overview")

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric(
        "Total Records",
        f"{len(df):,}"
    )

    c2.metric(
        "Model Features",
        len(raw_train.columns)
    )

    c3.metric(
        "Target Classes",
        df["Target"].nunique()
    )

    c4.metric(
        "Average Sleep Score",
        round(
            df["sleep_quality_score"].mean(),
            2
        )
    )

    c5.metric(
        "Missing Values",
        int(df.drop(columns="Target").isnull().sum().sum())
    )

    st.divider()

    col1, col2 = st.columns(2)

    # Sleep quality distribution

    with col1:

        target_counts = (
            df["Target"]
            .value_counts()
            .reindex(class_order, fill_value=0)
            .rename_axis("Sleep Quality")
            .reset_index(name="Count")
        )

        fig = px.pie(
            target_counts,
            names="Sleep Quality",
            values="Count",
            hole=0.55,
            title="Sleep Quality Distribution",
            color="Sleep Quality",
            color_discrete_map=class_colors
        )

        fig.update_traces(
            textinfo="percent+label"
        )

        show_chart(fig)

    # Gender distribution

    with col2:

        if "gender" in df.columns:

            gender_counts = (
                df["gender"]
                .value_counts()
                .rename_axis("Gender")
                .reset_index(name="Count")
            )

            fig = px.bar(
                gender_counts,
                x="Gender",
                y="Count",
                color="Gender",
                title="Gender Distribution",
                text_auto=True
            )

            show_chart(fig)

        else:

            st.info("Gender column unavailable.")

    col3, col4 = st.columns(2)

    # Sleep duration distribution

    with col3:

        fig = px.histogram(
            df,
            x="sleep_duration_hrs",
            nbins=30,
            color="Target",
            color_discrete_map=class_colors,
            title="Sleep Duration Distribution"
        )

        show_chart(fig)

    # Sleep score distribution

    with col4:

        fig = px.histogram(
            df,
            x="sleep_quality_score",
            nbins=30,
            color="Target",
            color_discrete_map=class_colors,
            title="Sleep Quality Score Distribution"
        )

        show_chart(fig)

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(100),
        use_container_width=True
    )


# ==================================================
# PAGE 2: DESCRIPTIVE STATISTICS
# ==================================================

elif page == "📊 Descriptive Statistics":

    st.header("Descriptive Statistical Analysis")

    selected_feature = st.selectbox(
        "Select Numerical Feature",
        numeric_columns
    )

    series = df[selected_feature].dropna()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Mean",
        round(series.mean(), 2)
    )

    c2.metric(
        "Median",
        round(series.median(), 2)
    )

    c3.metric(
        "Standard Deviation",
        round(series.std(), 2)
    )

    c4.metric(
        "Variance",
        round(series.var(), 2)
    )

    c5, c6, c7, c8 = st.columns(4)

    c5.metric(
        "Minimum",
        round(series.min(), 2)
    )

    c6.metric(
        "Maximum",
        round(series.max(), 2)
    )

    c7.metric(
        "Mode",
        round(series.mode().iloc[0], 2)
        if not series.mode().empty
        else "N/A"
    )

    c8.metric(
        "Range",
        round(series.max() - series.min(), 2)
    )

    st.divider()

    statistics = pd.DataFrame({

        "Count": df[numeric_columns].count(),

        "Mean": df[numeric_columns].mean(),

        "Median": df[numeric_columns].median(),

        "Mode": df[numeric_columns].apply(
            lambda x:
            x.mode().iloc[0]
            if not x.mode().empty
            else np.nan
        ),

        "Std": df[numeric_columns].std(),

        "Variance": df[numeric_columns].var(),

        "Minimum": df[numeric_columns].min(),

        "Q1": df[numeric_columns].quantile(0.25),

        "Q3": df[numeric_columns].quantile(0.75),

        "Maximum": df[numeric_columns].max(),

        "Skewness": df[numeric_columns].skew(),

        "Kurtosis": df[numeric_columns].kurt()

    }).round(3)

    st.subheader("Complete Descriptive Statistics")

    st.dataframe(
        statistics,
        use_container_width=True
    )

    st.download_button(
        "Download Descriptive Statistics",
        statistics.to_csv().encode("utf-8"),
        "descriptive_statistics.csv",
        "text/csv"
    )

    col1, col2 = st.columns(2)

    with col1:

        fig = px.histogram(
            df,
            x=selected_feature,
            nbins=40,
            marginal="rug",
            title="Histogram: " + selected_feature
        )

        show_chart(fig)

    with col2:

        fig = px.box(
            df,
            y=selected_feature,
            title="Boxplot: " + selected_feature
        )

        show_chart(fig)

    st.subheader("Categorical Statistics")

    if categorical_columns:

        category = st.selectbox(
            "Select Categorical Feature",
            categorical_columns
        )

        category_counts = (
            df[category]
            .value_counts(dropna=False)
            .rename_axis(category)
            .reset_index(name="Frequency")
        )

        category_counts["Percentage"] = (
            category_counts["Frequency"]
            / len(df) * 100
        ).round(2)

        st.dataframe(category_counts)

        fig = px.bar(
            category_counts,
            x=category,
            y="Frequency",
            color=category,
            title="Categorical Frequency Distribution"
        )

        show_chart(fig)


# ==================================================
# PAGE 3: DIFFERENTIAL STATISTICS
# ==================================================

elif page == "📈 Differential Statistics":

    st.header("Differential Statistical Analysis")

    st.caption(
        "Compare numerical features across "
        "Poor, Moderate and Good sleep quality."
    )

    selected_feature = st.selectbox(
        "Select Feature for Comparison",
        numeric_columns
    )

    grouped = df.groupby(
        "Target",
        observed=True
    )[selected_feature].agg([
        "count",
        "mean",
        "median",
        "std",
        "var",
        "min",
        "max"
    ]).round(3)

    grouped = grouped.reindex(class_order)

    st.subheader("Class-wise Statistical Comparison")

    st.dataframe(
        grouped,
        use_container_width=True
    )

    means = df.groupby(
        "Target",
        observed=True
    )[selected_feature].mean()

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Poor Sleep Mean",
        round(means.get("Poor", np.nan), 2)
    )

    c2.metric(
        "Moderate Sleep Mean",
        round(means.get("Moderate", np.nan), 2)
    )

    c3.metric(
        "Good Sleep Mean",
        round(means.get("Good", np.nan), 2)
    )

    col1, col2 = st.columns(2)

    with col1:

        mean_df = means.rename_axis(
            "Target"
        ).reset_index(name="Mean")

        fig = px.bar(
            mean_df,
            x="Target",
            y="Mean",
            color="Target",
            color_discrete_map=class_colors,
            category_orders={
                "Target": class_order
            },
            title="Mean Comparison by Sleep Quality",
            text_auto=".2f"
        )

        show_chart(fig)

    with col2:

        fig = px.box(
            df,
            x="Target",
            y=selected_feature,
            color="Target",
            color_discrete_map=class_colors,
            category_orders={
                "Target": class_order
            },
            title="Class-wise Boxplot"
        )

        show_chart(fig)

    fig = px.violin(
        df,
        x="Target",
        y=selected_feature,
        color="Target",
        box=True,
        color_discrete_map=class_colors,
        category_orders={
            "Target": class_order
        },
        title="Class-wise Distribution"
    )

    show_chart(fig)

    st.subheader("Mean Comparison of All Features")

    differential = df.groupby(
        "Target",
        observed=True
    )[numeric_columns].mean().T

    differential = differential.reindex(
        columns=class_order
    )

    differential["Good - Poor Difference"] = (
        differential["Good"]
        - differential["Poor"]
    )

    st.dataframe(
        differential.round(3),
        use_container_width=True
    )

    st.download_button(
        "Download Differential Statistics",
        differential.to_csv().encode("utf-8"),
        "differential_statistics.csv",
        "text/csv"
    )


# ==================================================
# PAGE 4: FEATURE ANALYSIS
# ==================================================

elif page == "🔍 Feature Analysis":

    st.header("Feature Analysis and Visualization")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Original Model Features",
        len(raw_train.columns)
    )

    c2.metric(
        "Numerical Features",
        len(num_col)
    )

    c3.metric(
        "Encoded Features",
        len(features)
    )

    st.subheader("Model Feature Information")

    feature_info = pd.DataFrame({

        "Feature": raw_train.columns,

        "Data Type": [
            str(raw_train[col].dtype)
            for col in raw_train.columns
        ],

        "Unique Values": [
            raw_train[col].nunique()
            for col in raw_train.columns
        ],

        "Missing Values": [
            raw_train[col].isnull().sum()
            for col in raw_train.columns
        ]
    })

    st.dataframe(
        feature_info,
        use_container_width=True
    )

    # Correlation heatmap

    st.subheader("Correlation Heatmap")

    correlation = df[numeric_columns].corr()

    fig = px.imshow(
        correlation,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        text_auto=".2f",
        aspect="auto",
        title="Numerical Feature Correlation"
    )

    fig.update_layout(height=850)

    show_chart(fig)

    # Correlation with target score

    st.subheader("Correlation with Sleep Quality Score")

    target_correlation = (
        correlation["sleep_quality_score"]
        .drop("sleep_quality_score")
        .sort_values()
        .rename_axis("Feature")
        .reset_index(name="Correlation")
    )

    fig = px.bar(
        target_correlation,
        x="Correlation",
        y="Feature",
        orientation="h",
        color="Correlation",
        color_continuous_scale="RdBu_r",
        title="Feature Correlation with Original Score"
    )

    fig.update_layout(height=650)

    show_chart(fig)

    # Interactive scatter plot

    st.subheader("Interactive Feature Relationship")

    col1, col2 = st.columns(2)

    with col1:

        x_feature = st.selectbox(
            "X-axis Feature",
            numeric_columns,
            key="scatter_x"
        )

    with col2:

        y_feature = st.selectbox(
            "Y-axis Feature",
            numeric_columns,
            index=min(1, len(numeric_columns)-1),
            key="scatter_y"
        )

    sample_df = df.sample(
        n=min(5000, len(df)),
        random_state=42
    )

    fig = px.scatter(
        sample_df,
        x=x_feature,
        y=y_feature,
        color="Target",
        color_discrete_map=class_colors,
        opacity=0.6,
        title="Feature Relationship by Sleep Quality"
    )

    show_chart(fig)

    # Decision Tree feature importance

    st.subheader("Decision Tree Feature Importance")

    tree = models["Decision Tree"]

    importance = pd.DataFrame({

        "Feature": features,

        "Importance": tree.feature_importances_

    }).sort_values(
        "Importance",
        ascending=False
    )

    fig = px.bar(
        importance.head(20).sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale="Viridis",
        title="Top 20 Encoded Features"
    )

    fig.update_layout(height=650)

    show_chart(fig)

    st.dataframe(
        importance,
        use_container_width=True
    )

    with st.expander("Show All Encoded Features"):

        st.dataframe(
            pd.DataFrame({
                "Encoded Feature": features
            })
        )


# ==================================================
# PAGE 5: MODEL PERFORMANCE
# ==================================================

elif page == "🤖 Model Performance":

    st.header("Classification Model Performance")

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric(
        "Accuracy",
        f"{score['Accuracy']:.2%}"
    )

    c2.metric(
        "Precision",
        f"{score['Precision']:.2%}"
    )

    c3.metric(
        "Recall",
        f"{score['Recall']:.2%}"
    )

    c4.metric(
        "F1 Score",
        f"{score['F1 Score']:.2%}"
    )

    c5.metric(
        "ROC AUC",
        f"{score['ROC AUC']:.2%}"
    )

    st.success(
        "Best Model Based on Validation F1: "
        + best_model_name
    )

    st.subheader("Model Comparison Table")

    st.dataframe(
        results.style.highlight_max(
            subset=[
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score",
                "ROC AUC"
            ],
            color="#065f46"
        ).format(
            precision=4,
            subset=[
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score",
                "ROC AUC"
            ]
        ),
        use_container_width=True
    )

    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC AUC"
    ]

    melted = results.melt(
        id_vars="Model",
        value_vars=metrics,
        var_name="Metric",
        value_name="Score"
    )

    fig = px.bar(
        melted,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        title="Classification Model Comparison",
        text_auto=".2f"
    )

    fig.update_yaxes(range=[0, 1.1])

    show_chart(fig)

    col1, col2 = st.columns(2)

    with col1:

        fig = px.bar(
            results.sort_values("Accuracy"),
            x="Accuracy",
            y="Model",
            orientation="h",
            color="Accuracy",
            title="Accuracy Comparison",
            text_auto=".2%"
        )

        fig.update_xaxes(range=[0, 1.1])

        show_chart(fig)

    with col2:

        fig = px.bar(
            results.sort_values("ROC AUC"),
            x="ROC AUC",
            y="Model",
            orientation="h",
            color="ROC AUC",
            title="ROC AUC Comparison",
            text_auto=".2%"
        )

        fig.update_xaxes(range=[0, 1.1])

        show_chart(fig)

    # Radar chart

    fig = go.Figure()

    for _, row in results.iterrows():

        values = [
            row[metric]
            for metric in metrics
        ]

        fig.add_trace(
            go.Scatterpolar(
                r=values + [values[0]],
                theta=metrics + [metrics[0]],
                fill="toself",
                name=row["Model"],
                opacity=0.6
            )
        )

    fig.update_layout(
        title="Model Performance Radar Chart",
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )
        )
    )

    show_chart(fig)

    st.download_button(
        "Download Model Results",
        results.to_csv(index=False).encode("utf-8"),
        "model_performance.csv",
        "text/csv"
    )


# ==================================================
# PAGE 6: LIVE PREDICTION
# ==================================================

elif page == "🎯 Live Prediction":

    st.header("Live Sleep Quality Prediction")

    st.caption(
        "Enter the sleep and lifestyle information "
        "to generate a classification."
    )

    st.info(
        "Selected Model: " + model_name
    )

    user_input = {}

    with st.form("prediction_form"):

        cols = st.columns(3)

        for i, col in enumerate(raw_train.columns):

            with cols[i % 3]:

                label = col.replace(
                    "_", " "
                ).title()

                if col in cat_col:

                    options = (
                        raw_train[col]
                        .dropna()
                        .unique()
                        .tolist()
                    )

                    user_input[col] = st.selectbox(
                        label,
                        options,
                        key="input_" + col
                    )

                elif set(
                    raw_train[col].dropna().unique()
                ) <= {0, 1}:

                    user_input[col] = st.selectbox(
                        label,
                        [0, 1],
                        format_func=lambda x:
                            "Yes" if x == 1 else "No",
                        key="input_" + col
                    )

                else:

                    # Use original dataset ranges so
                    # valid outlier values remain available.

                    source = (
                        df[col]
                        if col in df.columns
                        else raw_train[col]
                    )

                    source = pd.to_numeric(
                        source,
                        errors="coerce"
                    ).dropna()

                    user_input[col] = st.number_input(
                        label,
                        min_value=float(source.min()),
                        max_value=float(source.max()),
                        value=float(source.median()),
                        key="input_" + col
                    )

        submitted = st.form_submit_button(
            "Generate Sleep Quality Prediction"
        )

    if submitted:

        try:

            input_df = pd.DataFrame([user_input])

            processed = preprocess_input(input_df)

            prediction = model.predict(processed)[0]

            probability = model.predict_proba(
                processed
            )[0]

            confidence = probability[
                list(model.classes_).index(prediction)
            ]

            st.divider()

            st.subheader("Prediction Result")

            if prediction == "Good":

                st.success(
                    "Predicted Sleep Quality: GOOD"
                )

            elif prediction == "Moderate":

                st.warning(
                    "Predicted Sleep Quality: MODERATE"
                )

            else:

                st.error(
                    "Predicted Sleep Quality: POOR"
                )

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Predicted Class",
                    prediction
                )

                st.metric(
                    "Predicted Class Probability",
                    f"{confidence:.2%}"
                )

                gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=float(confidence * 100),
                        number={"suffix": "%"},
                        title={
                            "text": "Model Probability"
                        },
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": "#6366f1"},
                            "steps": [
                                {
                                    "range": [0, 50],
                                    "color": "#7f1d1d"
                                },
                                {
                                    "range": [50, 75],
                                    "color": "#854d0e"
                                },
                                {
                                    "range": [75, 100],
                                    "color": "#065f46"
                                }
                            ]
                        }
                    )
                )

                show_chart(gauge)

            with col2:

                probability_df = pd.DataFrame({

                    "Sleep Quality": model.classes_,

                    "Probability": probability

                })

                fig = px.bar(
                    probability_df,
                    x="Sleep Quality",
                    y="Probability",
                    color="Sleep Quality",
                    color_discrete_map=class_colors,
                    title="Class Probability Distribution",
                    text_auto=".2%"
                )

                fig.update_yaxes(range=[0, 1.1])

                show_chart(fig)

                st.dataframe(probability_df)

            with st.expander("View Entered Features"):

                st.dataframe(input_df)

            with st.expander("View Encoded Model Input"):

                st.dataframe(processed)

        except Exception as error:

            st.error("Prediction failed.")

            st.exception(error)


# ==================================================
# PAGE 7: BATCH PREDICTION
# ==================================================

elif page == "📁 Batch Prediction":

    st.header("Batch Sleep Quality Prediction")

    st.caption(
        "Upload a CSV file containing "
        "multiple records for classification."
    )

    st.download_button(
        "Download Sample Input Template",
        raw_train.head(5).to_csv(
            index=False
        ).encode("utf-8"),
        "prediction_template.csv",
        "text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        batch_df = pd.read_csv(uploaded_file)

        batch_df.columns = (
            batch_df.columns.str.strip()
        )

        st.subheader("Uploaded Data")

        st.dataframe(batch_df.head(20))

        missing_columns = [

            col for col in raw_train.columns

            if col not in batch_df.columns
        ]

        if missing_columns:

            st.error(
                "Missing columns: "
                + ", ".join(missing_columns)
            )

        elif batch_df.empty:

            st.warning("The uploaded file is empty.")

        else:

            if st.button("Run Batch Prediction"):

                try:

                    processed = preprocess_input(
                        batch_df
                    )

                    prediction = model.predict(
                        processed
                    )

                    probabilities = model.predict_proba(
                        processed
                    )

                    batch_df["Predicted Sleep Quality"] = (
                        prediction
                    )

                    for i, label in enumerate(
                        model.classes_
                    ):

                        batch_df[
                            "Probability_" + str(label)
                        ] = probabilities[:, i]

                    st.success(
                        "Batch prediction completed."
                    )

                    st.dataframe(batch_df)

                    counts = (
                        batch_df[
                            "Predicted Sleep Quality"
                        ]
                        .value_counts()
                        .rename_axis("Sleep Quality")
                        .reset_index(name="Count")
                    )

                    fig = px.pie(
                        counts,
                        names="Sleep Quality",
                        values="Count",
                        hole=0.5,
                        color="Sleep Quality",
                        color_discrete_map=class_colors,
                        title="Batch Prediction Distribution"
                    )

                    show_chart(fig)

                    st.download_button(
                        "Download Predictions",
                        batch_df.to_csv(
                            index=False
                        ).encode("utf-8"),
                        "sleep_quality_predictions.csv",
                        "text/csv"
                    )

                except Exception as error:

                    st.exception(error)


# ==================================================
# PAGE 8: DATA QUALITY
# ==================================================

elif page == "🧹 Data Quality":

    st.header("Data Quality and Outlier Analysis")

    c1, c2, c3, c4 = st.columns(4)

    original_df = df.drop(columns="Target")

    c1.metric(
        "Total Rows",
        len(original_df)
    )

    c2.metric(
        "Missing Values",
        int(original_df.isnull().sum().sum())
    )

    c3.metric(
        "Duplicate Rows",
        int(original_df.duplicated().sum())
    )

    c4.metric(
        "Cleaned Training Rows",
        len(raw_train)
    )

    st.subheader("Missing Value Analysis")

    missing = pd.DataFrame({

        "Feature": original_df.columns,

        "Missing Values":
            original_df.isnull().sum().values,

        "Missing Percentage":
            original_df.isnull().mean().values * 100

    })

    st.dataframe(
        missing,
        use_container_width=True
    )

    fig = px.bar(
        missing,
        x="Feature",
        y="Missing Values",
        title="Missing Values by Feature"
    )

    show_chart(fig)

    # Outlier analysis

    st.subheader("IQR Outlier Analysis")

    outlier_columns = [

        col for col in num_col

        if col in df.columns
        and col in raw_train.columns
        and df[col].nunique() > 10
    ]

    if outlier_columns:

        Q1 = df[outlier_columns].quantile(0.25)

        Q3 = df[outlier_columns].quantile(0.75)

        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR

        upper = Q3 + 1.5 * IQR

        outliers = (
            (df[outlier_columns] < lower) |
            (df[outlier_columns] > upper)
        )

        outlier_summary = pd.DataFrame({

            "Feature": outlier_columns,

            "Q1": Q1.values,

            "Q3": Q3.values,

            "IQR": IQR.values,

            "Lower Limit": lower.values,

            "Upper Limit": upper.values,

            "Outlier Count": outliers.sum().values

        })

        st.dataframe(
            outlier_summary.round(3),
            use_container_width=True
        )

        st.caption(
            "These are descriptive IQR counts for the "
            "original dataset, not the notebook's "
            "training-only removal counts."
        )

        fig = px.bar(
            outlier_summary,
            x="Feature",
            y="Outlier Count",
            color="Outlier Count",
            color_continuous_scale="Reds",
            title="Outliers by Numerical Feature"
        )

        show_chart(fig)

        selected = st.selectbox(
            "Select Feature for Cleaning Comparison",
            outlier_columns
        )

        col1, col2 = st.columns(2)

        with col1:

            fig = px.box(
                df,
                y=selected,
                title="Original Dataset"
            )

            show_chart(fig)

        with col2:

            fig = px.box(
                raw_train,
                y=selected,
                title="Cleaned Training Dataset"
            )

            show_chart(fig)

    st.subheader("Cleaned Training Dataset")

    st.dataframe(
        raw_train.head(100),
        use_container_width=True
    )

# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "SleepIQ Analytics | Machine Learning Classification "
    "| Educational Project | Not for Clinical Diagnosis"
)
