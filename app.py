"""
DecodeLabs - Project 2: Iris Classification Web App
A Streamlit web interface for the KNN Iris classifier.
"""

import streamlit as st
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

# -----------------------------------------------------------------
# Page config
# -----------------------------------------------------------------
st.set_page_config(page_title="Iris Classifier - DecodeLabs", page_icon="🌸", layout="centered")

# -----------------------------------------------------------------
# Train the model once, cache it so it doesn't retrain on every click
# -----------------------------------------------------------------
@st.cache_resource
def train_model():
    iris = load_iris()
    X, y = iris.data, iris.target

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    # Pick best K via cross-validation (same logic as the original script)
    best_k, best_err = 5, 1.0
    for k in range(1, 21):
        knn = KNeighborsClassifier(n_neighbors=k)
        err = 1 - cross_val_score(knn, X_train, y_train, cv=5).mean()
        if err < best_err:
            best_err, best_k = err, k

    model = KNeighborsClassifier(n_neighbors=best_k)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro")
    cm = confusion_matrix(y_test, preds)

    return model, scaler, iris.target_names, best_k, acc, f1, cm, iris.feature_names, X, y


model, scaler, target_names, best_k, acc, f1, cm, feature_names, X_raw, y_raw = train_model()

# -----------------------------------------------------------------
# UI
# -----------------------------------------------------------------
st.title("🌸 Iris Species Classifier")
st.caption("DecodeLabs · Project 2 · Data Classification Using AI (KNN)")

st.markdown(
    f"**Model:** K-Nearest Neighbors (K={best_k}) &nbsp;|&nbsp; "
    f"**Test Accuracy:** {acc:.1%} &nbsp;|&nbsp; **F1 Score:** {f1:.3f}"
)

st.divider()
st.subheader("Enter flower measurements")

col1, col2 = st.columns(2)
with col1:
    sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.4, 0.1)
    petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 3.8, 0.1)
with col2:
    sepal_width = st.slider("Sepal Width (cm)", 2.0, 4.5, 3.4, 0.1)
    petal_width = st.slider("Petal Width (cm)", 0.1, 2.5, 1.2, 0.1)

new_sample = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
new_sample_scaled = scaler.transform(new_sample)

prediction = model.predict(new_sample_scaled)[0]
probabilities = model.predict_proba(new_sample_scaled)[0]

st.divider()
st.subheader("Prediction")

species_display = {
    "setosa": "🌷 Setosa",
    "versicolor": "🌺 Versicolor",
    "virginica": "🌸 Virginica",
}
predicted_name = target_names[prediction]
st.success(f"### Predicted species: {species_display.get(predicted_name, predicted_name)}")

prob_df = pd.DataFrame({
    "Species": [species_display.get(n, n) for n in target_names],
    "Probability": probabilities,
}).sort_values("Probability", ascending=False)

st.bar_chart(prob_df.set_index("Species"))

with st.expander("📊 Model performance details (on held-out test set)"):
    st.write("**Confusion Matrix**")
    cm_df = pd.DataFrame(cm, index=target_names, columns=target_names)
    st.dataframe(cm_df)
    st.write(f"**Accuracy:** {acc:.4f}  |  **F1 (macro):** {f1:.4f}")

with st.expander("ℹ️ About this app"):
    st.write(
        "This app trains a K-Nearest Neighbors classifier on the classic "
        "Iris dataset (150 samples, 3 species, 4 features). Features are "
        "standardized before training, K is chosen via 5-fold cross-validation, "
        "and the model predicts the species of a flower based on the "
        "measurements you enter above."
    )

st.caption("Built with Streamlit · scikit-learn · DecodeLabs Project 2")