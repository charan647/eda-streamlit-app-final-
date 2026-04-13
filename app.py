import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import math

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    VotingClassifier,
    RandomForestRegressor,
    VotingRegressor,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from ydata_profiling import ProfileReport
from streamlit.components.v1 import html

st.set_page_config(page_title="EDA + ML App", layout="wide")


def load_dataset(uploaded_file):
    if uploaded_file.name.lower().endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if uploaded_file.name.lower().endswith(".json"):
        try:
            return pd.read_json(uploaded_file)
        except ValueError:
            uploaded_file.seek(0)
            return pd.read_json(uploaded_file, lines=True)
    raise ValueError("Unsupported file type")


def encode_dataframe(df, existing_encoders=None):
    df_copy = df.copy()
    encoders = {} if existing_encoders is None else existing_encoders.copy()

    for col in df_copy.select_dtypes(include=["object", "category", "bool"]).columns:
        if existing_encoders and col in existing_encoders:
            le = existing_encoders[col]
        else:
            le = LabelEncoder()
            le.fit(df_copy[col].astype(str))
        df_copy[col] = le.transform(df_copy[col].astype(str))
        encoders[col] = le

    return df_copy, encoders


st.title("📊 EDA + Preprocessing + ML App")

# ===============================
# Upload
# ===============================
file = st.file_uploader("Upload CSV or JSON", type=["csv", "json"])

if file is not None:
    if "uploaded_file_name" not in st.session_state or st.session_state.uploaded_file_name != file.name:
        try:
            st.session_state.df = load_dataset(file)
        except Exception as exc:
            st.error(f"Unable to load file: {exc}")
            st.stop()
        st.session_state.uploaded_file_name = file.name
        st.session_state.ml_model = None
        st.session_state.ml_feature_encoders = {}
        st.session_state.ml_target_encoder = None
        st.session_state.last_metrics = {}

    df = st.session_state.df

    tabs = st.tabs(["Overview", "Preprocessing", "Analysis", "Machine Learning", "Report", "Download"])

    with tabs[0]:
        st.header("📌 Dataset Overview")
        st.write("Shape:", df.shape)
        st.dataframe(df.head())
        st.write("Columns:", list(df.columns))

    with tabs[1]:
        st.header("⚙️ Preprocessing")

        with st.expander("Drop columns", expanded=False):
            drop_cols = st.multiselect("Select columns to drop", df.columns)
            if st.button("Apply Drop", key="drop_columns"):
                st.session_state.df = df.drop(columns=drop_cols)
                st.success("Columns dropped")

        with st.expander("Fill missing values", expanded=False):
            if st.button("Fill Missing Values", key="fill_missing"):
                df = st.session_state.df
                for col in df.columns:
                    if df[col].dtype == "object":
                        df[col] = df[col].fillna(df[col].mode()[0])
                    else:
                        df[col] = df[col].fillna(df[col].mean())
                st.session_state.df = df
                st.success("Missing values handled")

        with st.expander("Encode categorical variables", expanded=False):
            if st.button("Encode Categorical Columns", key="encode_categorical"):
                df = st.session_state.df
                for col in df.select_dtypes(include=["object", "category", "bool"]).columns:
                    le = LabelEncoder()
                    df[col] = le.fit_transform(df[col].astype(str))
                st.session_state.df = df
                st.success("Encoding done")

    with tabs[2]:
        st.header("📊 Analysis")
        analysis_type = st.radio("Choose analysis type", ["Univariate", "Bivariate"])

        if analysis_type == "Univariate":
            numeric_cols = df.select_dtypes(include=["number"]).columns
            if numeric_cols.empty:
                st.warning("No numeric columns available.")
            else:
                col = st.selectbox("Select column", numeric_cols)
                chart = st.selectbox("Chart type", ["Histogram", "Boxplot"])
                fig, ax = plt.subplots()
                if chart == "Histogram":
                    sns.histplot(df[col].dropna(), kde=True, ax=ax)
                else:
                    sns.boxplot(y=df[col].dropna(), ax=ax)
                st.pyplot(fig)

        else:
            if "Survived" in df.columns:
                option = st.selectbox(
                    "Select relationship",
                    ["Pclass vs Survived", "Sex vs Survived", "Age vs Survived", "Fare vs Survived"],
                )
                fig, ax = plt.subplots()
                if option == "Pclass vs Survived":
                    sns.countplot(x="Pclass", hue="Survived", data=df, ax=ax)
                elif option == "Sex vs Survived":
                    sns.countplot(x="Sex", hue="Survived", data=df, ax=ax)
                elif option == "Age vs Survived":
                    sns.boxplot(x="Survived", y="Age", data=df, ax=ax)
                else:
                    sns.boxplot(x="Survived", y="Fare", data=df, ax=ax)
                st.pyplot(fig)
            else:
                st.warning("Survived column not found for bivariate examples.")

        with st.expander("Correlation heatmap", expanded=False):
            num_df = df.select_dtypes(include=["number"])
            if not num_df.empty:
                fig, ax = plt.subplots(figsize=(8, 5))
                sns.heatmap(num_df.corr(), annot=True, cmap="coolwarm", ax=ax)
                st.pyplot(fig)
            else:
                st.warning("No numeric columns available for the heatmap.")

    with tabs[3]:
        st.header("🤖 Machine Learning")
        target_col = st.selectbox(
            "Select target column",
            df.columns,
            index=list(df.columns).index("Survived") if "Survived" in df.columns else 0,
        )

        X = df.drop(target_col, axis=1)
        y = df[target_col]
        categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
        target_is_categorical = y.dtype == "object" or y.dtype.name == "category" or y.dtype == "bool"

        with st.expander("Model settings", expanded=True):
            auto_encode = st.checkbox("Auto encode categorical data for modeling", value=True)
            is_classification_target = target_is_categorical or (
                y.nunique() <= 10
                and y.dtype in ["int64", "int32", "int16", "int8", "uint8"]
            )
            if is_classification_target:
                model_choice = st.selectbox(
                    "Select model",
                    ["Logistic Regression", "Random Forest", "Decision Tree", "Voting Ensemble"],
                )
                st.info("Detected task type: Classification")
            else:
                model_choice = st.selectbox(
                    "Select model",
                    ["Linear Regression", "Random Forest Regressor", "Decision Tree Regressor", "Voting Regressor"],
                )
                st.info("Detected task type: Regression")

            st.markdown(f"**Selected model:** {model_choice}")
            if "Voting" in model_choice:
                st.markdown(
                    "Voting models use multiple base learners together. "
                    "For classification, the ensemble combines Logistic Regression, Random Forest, and Decision Tree. "
                    "For regression, it combines Linear Regression, Random Forest Regressor, and Decision Tree Regressor."
                )
            else:
                st.markdown("Use the controls below to set model hyperparameters for the selected model.")

            test_size = st.slider("Test size", 0.1, 0.4, 0.2, step=0.05)
            use_pca = st.checkbox("Use PCA", value=False)
            if use_pca:
                max_components = max(1, min(10, X.shape[1]))
                pca_components = st.slider(
                    "PCA components",
                    1,
                    max_components,
                    min(3, max_components),
                )
                st.write("PCA is applied after scaling and before the model.")
            else:
                pca_components = None

            if is_classification_target:
                if model_choice == "Logistic Regression":
                    lr_C = st.number_input("Logistic C (inverse regularization)", min_value=0.01, max_value=10.0, value=1.0, step=0.1)
                    st.write("Lower values increase regularization.")
                elif model_choice == "Random Forest":
                    rf_estimators = st.slider("Random Forest n_estimators", 50, 200, 100, step=10)
                    rf_max_depth = st.slider("Random Forest max_depth", 1, 20, 5)
                elif model_choice == "Decision Tree":
                    dt_max_depth = st.slider("Decision Tree max_depth", 1, 20, 5)
                else:
                    rf_estimators = st.slider("Voting RF n_estimators", 50, 200, 100, step=10)
                    rf_max_depth = st.slider("Voting RF max_depth", 1, 20, 5)
                    dt_max_depth = st.slider("Voting DT max_depth", 1, 20, 5)
                    lr_C = st.number_input("Voting Logistic C", min_value=0.01, max_value=10.0, value=1.0, step=0.1)
            else:
                if model_choice == "Linear Regression":
                    st.write("Linear Regression does not require special hyperparameters.")
                elif model_choice == "Random Forest Regressor":
                    rf_estimators = st.slider("Random Forest n_estimators", 50, 200, 100, step=10)
                    rf_max_depth = st.slider("Random Forest max_depth", 1, 20, 5)
                elif model_choice == "Decision Tree Regressor":
                    dt_max_depth = st.slider("Decision Tree max_depth", 1, 20, 5)
                else:
                    rf_estimators = st.slider("Voting RF n_estimators", 50, 200, 100, step=10)
                    rf_max_depth = st.slider("Voting RF max_depth", 1, 20, 5)
                    dt_max_depth = st.slider("Voting DT max_depth", 1, 20, 5)

        can_train = True
        if categorical_cols and not auto_encode:
            st.warning("⚠ There are categorical features in X. Enable auto encoding or encode them first.")
            can_train = False
        if target_is_categorical and not auto_encode:
            st.warning("⚠ The target column is categorical. Enable auto encoding to train a model.")
            can_train = False

        if can_train:
            X_model = X.copy()
            y_model = y.copy()
            feature_encoders = {}
            target_encoder = None
            is_classification_target = target_is_categorical or (
                y_model.nunique() <= 10
                and y_model.dtype in ["int64", "int32", "int16", "int8", "uint8"]
            )

            if auto_encode:
                X_model, feature_encoders = encode_dataframe(X_model)
                if target_is_categorical:
                    y_model_df, target_encoders = encode_dataframe(
                        pd.DataFrame({target_col: y_model})
                    )
                    y_model = y_model_df[target_col]
                    target_encoder = target_encoders[target_col]

            if st.button("Train Model", key="train_model"):
                if y_model.isna().any():
                    non_null_idx = y_model.dropna().index
                    X_model = X_model.loc[non_null_idx]
                    y_model = y_model.loc[non_null_idx]

                X_train, X_test, y_train, y_test = train_test_split(
                    X_model, y_model, test_size=test_size, random_state=42
                )

                if is_classification_target:
                    if model_choice == "Logistic Regression":
                        base_model = LogisticRegression(C=lr_C, max_iter=1000)
                    elif model_choice == "Decision Tree":
                        base_model = DecisionTreeClassifier(max_depth=dt_max_depth, random_state=42)
                    elif model_choice == "Random Forest":
                        base_model = RandomForestClassifier(
                            n_estimators=rf_estimators,
                            max_depth=rf_max_depth,
                            random_state=42,
                        )
                    else:
                        ensemble_estimators = [
                            (
                                "lr",
                                LogisticRegression(C=lr_C, max_iter=1000, solver="liblinear"),
                            ),
                            (
                                "rf",
                                RandomForestClassifier(
                                    n_estimators=rf_estimators,
                                    max_depth=rf_max_depth,
                                    random_state=42,
                                ),
                            ),
                            (
                                "dt",
                                DecisionTreeClassifier(max_depth=dt_max_depth, random_state=42),
                            ),
                        ]
                        base_model = VotingClassifier(estimators=ensemble_estimators, voting="soft")
                else:
                    if model_choice == "Linear Regression":
                        base_model = LinearRegression()
                    elif model_choice == "Decision Tree Regressor":
                        base_model = DecisionTreeRegressor(max_depth=dt_max_depth, random_state=42)
                    elif model_choice == "Random Forest Regressor":
                        base_model = RandomForestRegressor(
                            n_estimators=rf_estimators,
                            max_depth=rf_max_depth,
                            random_state=42,
                        )
                    else:
                        ensemble_estimators = [
                            ("lr", LinearRegression()),
                            (
                                "rf",
                                RandomForestRegressor(
                                    n_estimators=rf_estimators,
                                    max_depth=rf_max_depth,
                                    random_state=42,
                                ),
                            ),
                            (
                                "dt",
                                DecisionTreeRegressor(max_depth=dt_max_depth, random_state=42),
                            ),
                        ]
                        base_model = VotingRegressor(estimators=ensemble_estimators)

                steps = [("imputer", SimpleImputer(strategy="mean")), ("scaler", StandardScaler())]
                if use_pca:
                    steps.append(("pca", PCA(n_components=pca_components)))
                steps.append(("model", base_model))

                model = Pipeline(steps)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)

                st.session_state.ml_model = model
                st.session_state.ml_features = list(X.columns)
                st.session_state.ml_feature_encoders = feature_encoders
                st.session_state.ml_target = target_col
                st.session_state.ml_target_encoder = target_encoder
                st.session_state.ml_is_classification = is_classification_target
                st.session_state.ml_is_regression = not st.session_state.ml_is_classification
                st.session_state.last_metrics = {
                    "y_test": y_test,
                    "y_pred": y_pred,
                    "use_pca": use_pca,
                }

        if st.session_state.get("ml_model") is not None:
            with st.expander("Evaluation metrics", expanded=True):
                y_test = st.session_state.last_metrics["y_test"]
                y_pred = st.session_state.last_metrics["y_pred"]
                mae = mean_absolute_error(y_test, y_pred)
                mse = mean_squared_error(y_test, y_pred)
                rmse = math.sqrt(mse)
                r2 = r2_score(y_test, y_pred)

                if st.session_state.ml_is_classification:
                    acc = accuracy_score(y_test, y_pred)
                    report = classification_report(y_test, y_pred, output_dict=True)
                    cm = confusion_matrix(y_test, y_pred)
                    st.metric("Accuracy", f"{acc:.2f}")
                    st.metric("MAE", f"{mae:.2f}")
                    st.metric("RMSE", f"{rmse:.2f}")
                    st.metric("R2", f"{r2:.2f}")
                    st.subheader("Classification Report")
                    st.json(report)
                    fig, ax = plt.subplots()
                    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
                    ax.set_xlabel("Predicted")
                    ax.set_ylabel("Actual")
                    st.pyplot(fig)
                else:
                    st.metric("MAE", f"{mae:.2f}")
                    st.metric("RMSE", f"{rmse:.2f}")
                    st.metric("R2", f"{r2:.2f}")
                    fig, ax = plt.subplots()
                    ax.scatter(y_test, y_pred, alpha=0.6)
                    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color="red")
                    ax.set_xlabel("Actual")
                    ax.set_ylabel("Predicted")
                    ax.set_title("Actual vs Predicted")
                    st.pyplot(fig)

                if st.session_state.last_metrics.get("use_pca"):
                    pca_step = st.session_state.ml_model.named_steps.get("pca")
                    if pca_step is not None:
                        st.write("### PCA details")
                        st.write("Explained variance ratio:")
                        st.bar_chart(pca_step.explained_variance_ratio_)
                    else:
                        st.write("PCA was not applied.")

            with st.expander("Prediction", expanded=False):
                prediction_values = []
                for col in st.session_state.ml_features:
                    if col in st.session_state.ml_feature_encoders:
                        options = df[col].astype(str).unique().tolist()
                        value = st.selectbox(col, options, key=f"pred_{col}")
                        encoded_value = st.session_state.ml_feature_encoders[col].transform([str(value)])[0]
                        prediction_values.append(encoded_value)
                    elif pd.api.types.is_numeric_dtype(df[col]):
                        value = st.number_input(
                            col,
                            float(df[col].min()),
                            float(df[col].max()),
                            float(df[col].mean()),
                            key=f"pred_{col}",
                        )
                        prediction_values.append(value)
                    else:
                        st.warning(f"Skipping unsupported feature {col} for prediction")

                if st.button("Predict", key="predict_model"):
                    pred = st.session_state.ml_model.predict([prediction_values])[0]
                    if st.session_state.ml_is_classification and st.session_state.ml_target_encoder is not None:
                        pred_label = st.session_state.ml_target_encoder.inverse_transform([int(pred)])[0]
                        st.success(f"Predicted {target_col}: {pred_label}")
                    elif st.session_state.ml_is_classification:
                        st.success(f"Predicted {target_col}: {pred}")
                    else:
                        st.info(f"Predicted {target_col}: {pred:.2f}")

    with tabs[4]:
        st.header("📄 Auto Report")
        if st.button("Generate Report", key="generate_report"):
            profile = ProfileReport(df)
            html(profile.to_html(), height=800)

    with tabs[5]:
        st.header("⬇️ Download Cleaned Data")
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("Download CSV", csv, "cleaned_data.csv", "text/csv")
        st.write("Upload a new file or rerun the app to refresh data.")