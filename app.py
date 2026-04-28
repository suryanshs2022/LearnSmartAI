from flask import Flask, request, jsonify, render_template
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Create app FIRST
app = Flask(__name__)

# Load datasets
df = pd.read_csv("data.csv")
questions = pd.read_csv("questions.csv")

# Prepare data
df['accuracy'] = (df['marks_obtained'] / df['total_marks']) * 100

# Label function (for training)
def label(acc):
    if acc < 60:
        return "Weak"
    elif acc < 80:
        return "Moderate"
    else:
        return "Strong"

# Create level column
df['level'] = df['accuracy'].apply(label)

# Train ML model
X = df[['marks_obtained', 'time_taken']]
y = df['level']

model = RandomForestClassifier()
model.fit(X, y)

# Question selection function
def get_questions(topic, level):
    if level == "Weak":
        difficulty = ["Easy"]
    elif level == "Moderate":
        difficulty = ["Easy", "Medium"]
    else:
        difficulty = ["Medium", "Hard"]

    filtered = questions[
        (questions['topic'] == topic) &
        (questions['difficulty'].isin(difficulty))
    ]

    return filtered['question'].tolist()

# Home route (UI)
@app.route('/')
def home():
    return render_template('index.html')

# Recommendation API
@app.route('/recommend', methods=['POST'])
def recommend():
    data = request.json

    marks = int(data['marks'])
    time = int(data['time'])
    topic = data['topic']

    # Predict level using ML model
    level = model.predict([[marks, time]])[0]

    # Get questions
    ques = get_questions(topic, level)

    return jsonify({
        "level": level,
        "questions": ques
    })

# Run server
if __name__ == '__main__':
    app.run(debug=True)