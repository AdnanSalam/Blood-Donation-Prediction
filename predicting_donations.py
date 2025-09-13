import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# --- 1. Load the Data ---
try:
    df = pd.read_csv('blood_donation_data.csv')
except FileNotFoundError:
    print("Error: 'blood_donation_data.csv' not found. Make sure it's in the same folder!")
    exit()

# Let's make the column names easier to read
df.rename(columns={
    'Recency (months)': 'months_since_last_donation',
    'Frequency (times)': 'number_of_donations',
    'Monetary (c.c. blood)': 'total_volume_donated',
    'Time (months)': 'months_since_first_donation',
    'donated_in_march_2007': 'target_donated'
}, inplace=True)

print("--- Let's look at the first 5 rows of our data ---")
print(df.head())

# --- 3. Prepare the Data for the AI ---
# X contains all the "clues" (the donor's history)
# y contains the "answer" we want the AI to predict (did they donate?)
X = df.drop('target_donated', axis=1)
y = df['target_donated']

# We split our data: 80% to teach the AI, 20% to test it later.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\n--- Data is ready for the AI ---")
print(f"We will teach the AI with {X_train.shape[0]} examples.")
print(f"We will test the AI with {X_test.shape[0]} examples.")

# --- 4. Teach the AI Model ---
# We're choosing our AI student. Logistic Regression is a good, simple choice for this.
model = LogisticRegression(solver='liblinear')

print("\n--- Teaching the AI... ---")
# This is the "study session" where the AI learns the patterns from our data.
model.fit(X_train, y_train)
print("AI has finished learning!")

# --- 5. Test the AI Model ---
print("\n--- Testing the AI to see how well it learned ---")

# We give the AI the test questions (X_test) and ask it to predict the answers.
y_pred = model.predict(X_test)

# Now, let's compare the AI's predictions (y_pred) to the real answers (y_test).
accuracy = accuracy_score(y_test, y_pred)

print(f"Accuracy Score: {accuracy:.2f}")
print("This means the AI was correct about", round(accuracy * 100), "% of the time!")

print("\n--- Detailed Report ---")
print(classification_report(y_test, y_pred))




























