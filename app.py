from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("salary_model.pkl")

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():

    age = int(request.form['age'])
    gender = int(request.form['gender'])
    education = int(request.form['education'])
    experience = int(request.form['experience'])
    job = int(request.form['job'])

    input_data = pd.DataFrame({
        "Age":[age],
        "Gender":[gender],
        "Education":[education],
        "Job_Title":[job],
        "Experience":[experience]
    })

    prediction = model.predict(input_data)

    output = round(prediction[0],2)

    return render_template('index.html',
    prediction_text=f"Predicted Salary: {output}")

if __name__ == "__main__":
    app.run(debug=True)
    