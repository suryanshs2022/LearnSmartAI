from sklearn.ensemble import RandomForestClassifier
import pandas as pd

# Load datasets
df = pd.read_csv("data.csv")
questions = pd.read_csv("questions.csv")

# Calculate accuracy
df['accuracy'] = (df['marks_obtained'] / df['total_marks']) * 100

# Label function
def label(acc):
    if acc < 60:
        return "Weak"
    elif acc < 80:
        return "Moderate"
    else:
        return "Strong"

# Apply label
# Step 1: Create level using rule (for training)
df['level'] = df['accuracy'].apply(label)

# Step 2: Prepare data
X = df[['marks_obtained', 'time_taken']]
y = df['level']

# Step 3: Train model
model = RandomForestClassifier()
model.fit(X, y)

# Step 4: Now use model
df['level'] = model.predict(X)

# Recommendation function (basic)
def recommend(level):
    if level == "Weak":
        return "Practice: Easy questions"
    elif level == "Moderate":
        return "Practice: Easy + Medium questions"
    else:
        return "Practice: Medium + Hard questions"

# Apply recommendation
df['recommendation'] = df['level'].apply(recommend)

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

# Output results
for index, row in df.iterrows():
    print(f"Topic: {row['topic']}")
    print(f"Level: {row['level']}")

    ques = get_questions(row['topic'], row['level'])

    print("Recommended Questions:")
    for q in ques:
        print("-", q)

    print("----------------------")




   