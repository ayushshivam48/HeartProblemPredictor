import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# Sample dataset (simplified Cleveland Heart Disease dataset)
data = pd.DataFrame([
    [63,1,3,145,233,1,0,150,0,2,0,0,1,1],
    [37,1,2,130,250,0,1,187,0,3,0,0,0,0],
    [41,0,1,130,204,0,0,172,0,1,0,0,0,0],
    [56,1,1,120,236,0,1,178,0,1,0,0,1,1],
    [57,0,0,120,354,0,1,163,1,1,0,0,1,1],
    [57,1,0,140,192,0,1,148,0,2,0,0,1,1],
    [56,0,1,140,294,0,0,153,0,2,0,0,1,1],
    [44,1,1,120,263,0,1,173,0,2,0,0,0,0],
    [52,1,2,172,199,1,1,162,0,2,0,0,1,1],
    [57,1,2,150,168,0,0,174,0,2,0,0,1,1],
], columns=["age","sex","cp","trestbps","chol","fbs","restecg","thalach",
            "exang","oldpeak","slope","ca","thal","target"])

# target: 0 = No heart problem, 1 = Heart Disease
X = data.drop("target", axis=1)
y = data["target"]

# Train Decision Tree Classifier
clf = DecisionTreeClassifier()
clf.fit(X, y)

print("❤️ Heart Problem Predictor – ML Version ❤️\n")

# Take user input
def get_input():
    age = int(input("Age: "))
    sex = int(input("Sex (1=Male, 0=Female): "))
    cp = int(input("Chest pain type (0-3): "))
    trestbps = int(input("Resting blood pressure: "))
    chol = int(input("Cholesterol: "))
    fbs = int(input("Fasting blood sugar > 120 mg/dl (1=yes,0=no): "))
    restecg = int(input("Resting ECG results (0-2): "))
    thalach = int(input("Maximum heart rate achieved: "))
    exang = int(input("Exercise induced angina (1=yes,0=no): "))
    oldpeak = float(input("ST depression induced by exercise: "))
    slope = int(input("Slope of peak ST segment (0-2): "))
    ca = int(input("Number of major vessels colored by fluoroscopy (0-3): "))
    thal = int(input("Thalassemia (0=normal,1=fixed defect,2=reversible defect): "))
    return [[age, sex, cp, trestbps, chol, fbs, restecg, thalach,
             exang, oldpeak, slope, ca, thal]]

user_data = get_input()
prediction = clf.predict(user_data)[0]

print("\n🩺 Prediction Result")
if prediction == 0:
    print("✅ Low risk: No major heart problem detected. Maintain healthy lifestyle and checkups.")
else:
    print("⚠️ High risk: Heart-related problem detected. Please consult a doctor immediately.")
