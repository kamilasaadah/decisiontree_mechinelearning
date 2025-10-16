import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

# ======================================================
# 1. Load Dataset
# ======================================================
df = pd.read_csv("Disease_symptom_and_patient_profile_dataset.csv")

# ======================================================
# 2. Preprocessing
# ======================================================
for col in ["Fever", "Cough", "Fatigue", "Difficulty Breathing"]:
    df[col] = df[col].map({"Yes": 1, "No": 0})

df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})

# One-hot encoding tanpa drop (supaya semua kategori ikut)
df = pd.get_dummies(df, columns=["Blood Pressure", "Cholesterol Level"], drop_first=False)

df["Outcome Variable"] = df["Outcome Variable"].map({"Positive": 1, "Negative": 0})

# Fitur & target
X = df.drop(columns=["Disease", "Outcome Variable"])
y = df["Outcome Variable"]

# ======================================================
# 3. Train Model
# ======================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0
)
model = DecisionTreeClassifier(random_state=0, max_depth=4)
model.fit(X_train, y_train)

# print("=== X_train ===")
# print(X_train)

# print("\n=== y_train ===")
# print(y_train)

print("=== X_train (10 baris pertama, semua kolom) ===")
pd.set_option('display.max_columns', None)
print(X_train.head(10))

print("=== y_train (10 baris pertama, semua kolom) ===")
pd.set_option('display.max_columns', None)
print(y_train.head(10))

# Prediksi data uji
y_pred = model.predict(X_test)

# Buat confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("=== Confusion Matrix ===")
print(cm)

# ======================================================
# 4. Streamlit UI
# ======================================================
st.title("🩺 Disease Prediction App (Decision Tree)")

# Tampilkan dataset awal
with st.expander("Lihat Dataset Awal (setelah preprocessing)"):
    st.write(df.head())

# Tampilkan daftar kolom setelah encoding
with st.expander("Daftar Kolom Fitur Setelah Encoding"):
    st.write(list(X.columns))

# Evaluasi model
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
st.subheader("📊 Evaluasi Model")
st.write("Accuracy:", round(acc * 100, 2), "%")
st.text("Classification Report:")
st.text(classification_report(y_test, y_pred))

# Visualisasi pohon keputusan
st.subheader("🌳 Visualisasi Decision Tree")
fig, ax = plt.subplots(figsize=(24, 12))
plot_tree(
    model,
    feature_names=X.columns,
    class_names=["Negative", "Positive"],
    filled=True,
    fontsize=8,
)
st.pyplot(fig)

# Form input pasien
st.subheader("🧑‍⚕️ Prediksi Pasien Baru")
age = st.number_input("Umur Pasien", 0, 120, 25)
gender = st.selectbox("Jenis Kelamin", ["Female", "Male"])
fever = st.selectbox("Fever (Demam)", ["No", "Yes"])
cough = st.selectbox("Cough (Batuk)", ["No", "Yes"])
fatigue = st.selectbox("Fatigue (Lelah)", ["No", "Yes"])
breath = st.selectbox("Difficulty Breathing", ["No", "Yes"])
bp = st.selectbox("Blood Pressure", ["Low", "Normal", "High"])
chol = st.selectbox("Cholesterol Level", ["Low", "Normal", "High"])

# Susun input sesuai semua kolom hasil encoding
input_data = {
    "Age": age,
    "Gender": 1 if gender == "Male" else 0,
    "Fever": 1 if fever == "Yes" else 0,
    "Cough": 1 if cough == "Yes" else 0,
    "Fatigue": 1 if fatigue == "Yes" else 0,
    "Difficulty Breathing": 1 if breath == "Yes" else 0,
    "Blood Pressure_Low": 1 if bp == "Low" else 0,
    "Blood Pressure_Normal": 1 if bp == "Normal" else 0,
    "Blood Pressure_High": 1 if bp == "High" else 0,
    "Cholesterol Level_Low": 1 if chol == "Low" else 0,
    "Cholesterol Level_Normal": 1 if chol == "Normal" else 0,
    "Cholesterol Level_High": 1 if chol == "High" else 0,
}
input_df = pd.DataFrame([input_data])

# Reindex sesuai kolom X (biar urutan & jumlah sama)
input_df = input_df.reindex(columns=X.columns, fill_value=0)

# Prediksi input pasien
if st.button("Prediksi"):
    pred = model.predict(input_df)[0]
    if pred == 1:
        st.success("✅ Hasil Prediksi: POSITIVE (Pasien terindikasi sakit)")
    else:
        st.info("🟢 Hasil Prediksi: NEGATIVE (Pasien sehat)")
