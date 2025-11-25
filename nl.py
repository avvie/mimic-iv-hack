import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tensorflow import keras
from keras.models import Sequential
from keras.layers import Dense
import json

# --- Step 1: Load and Prepare Data ---
# Replace 'your_data.csv' with your actual file path
# For potentially nested JSON data, a more robust method is to use json_normalize
with open('./output_for_r.json', 'r') as f:
    data = json.load(f)

# Flatten the data (adjust record_path and meta parameters based on your specific JSON structure)
# This example assumes data is a list of dictionaries with some potential nesting.
# If your JSON is already flat, use df = pd.DataFrame(data) instead.
df = pd.json_normalize(
    data, 
    record_path=['stayId_chartData'],
    meta=['gender','race', 'dod', 'marital_status', 'anchor_age', 'los'],
    sep='.'
) 

print("All available columns after json_normalize:")
print(df.columns.tolist())
print("-" * 50)

CATEGORICAL_COLS = ['gender', 'race', 'marital_status', 'valueuom', 'dod']
NUMERICAL_COLS = [col for col in df.columns if col not in CATEGORICAL_COLS and col != 'target_variable' and df[col].dtype in ['int64', 'float64', 'int32', 'float32']]
TARGET_COL = 'los'

for col in NUMERICAL_COLS:
    df[f'{col}_missing'] = df[col].isna().astype(int) # Optional: add a missing indicator flag
    df[col] = df[col].fillna(-999) # Replace with an arbitrary, out-of-range value

for col in CATEGORICAL_COLS:
    df[col] = df[col].fillna('Unknown')
# Define your features (X) and target variable (y)
# Exclude the target variable and any non-numeric/irrelevant columns from features
# Use iloc or column names to select relevant columns
X = df.drop([TARGET_COL], axis=1) # Replace with actual column names
y = df[TARGET_COL] # Replace with actual target column name

# If your target variable is categorical (e.g., "yes/no"), you may need to encode it
# using techniques like LabelEncoder or one-hot encoding

# --- Step 2: Split Data ---
# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), NUMERICAL_COLS),
        ('cat', OneHotEncoder(handle_unknown='ignore'), CATEGORICAL_COLS)
    ],
    remainder='passthrough' # Keep any other columns not specified (e.g., the missing indicators if you added them)
)

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# --- FIX 1: Ensure X data is float32 (ColumnTransformer sometimes outputs 'object' if sparse=True) ---
if hasattr(X_train_processed, 'toarray'): # Check if it's a sparse matrix
    X_train_processed = X_train_processed.toarray().astype(np.float32)
    X_test_processed = X_test_processed.toarray().astype(np.float32)
else:
    X_train_processed = X_train_processed.astype(np.float32)
    X_test_processed = X_test_processed.astype(np.float32)
    
# --- FIX 2: Ensure y data is float32 and doesn't contain nulls ---
y_train = y_train.fillna(y_train.mean()).astype(np.float32)
y_test = y_test.fillna(y_test.mean()).astype(np.float32)


# --- Step 4: Define the Neural Network Model ---
# Use the Sequential model for a simple stack of layers
model = Sequential()

# input_dim is the number of resulting features after preprocessing (One-Hot and Scaling)
model.add(Dense(12, input_dim=X_train_processed.shape[1], activation='relu'))
model.add(Dense(8, activation='relu'))
model.add(Dense(1, activation='linear')) # Example for regression


# --- Step 6: Compile the Model ---
model.compile(loss='mse', optimizer='adam', metrics=['mean_absolute_error'])

# --- Step 7: Train (Fit) the Model ---
model.fit(X_train_processed, y_train, epochs=100, batch_size=10, verbose=1, validation_split=0.2)

# --- Step 8: Evaluate and Predict ---
score = model.evaluate(X_test_processed, y_test, verbose=0)
print(f'Test loss: {score}')
print(f'Test MAE: {score}')

# Make predictions
predictions = model.predict(X_test_processed)