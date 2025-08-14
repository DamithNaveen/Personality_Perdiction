# app.py
from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import json

# Initialize the Flask application
app = Flask(__name__)

# Load the trained model and metadata
try:
    model = joblib.load('personality_model.pkl')
    with open('model_metadata.json', 'r') as f:
        model_metadata = json.load(f)
    print("Model and metadata loaded successfully.")
except FileNotFoundError:
    print("Error: The 'personality_model.pkl' or 'model_metadata.json' file was not found.")
    print("Please make sure these files are in the same directory as app.py.")
    model = None # Set model to None to prevent application from running without it

# Get the list of columns the model was trained on
train_columns = model_metadata['train_columns']
# Get the mapping for the target variable
target_mapping = {v: k for k, v in model_metadata['target_mapping'].items()}

# Define a function to preprocess the incoming data
def preprocess_input(form_data):
    """
    Preprocesses the data from the form to match the format of the training data.
    This includes one-hot encoding categorical features.
    """
    # Create a DataFrame from the form data
    data = {
        'Time_spent_Alone': float(form_data['Time_spent_Alone']),
        'Stage_fear': form_data['Stage_fear'],
        'Social_event_attendance': float(form_data['Social_event_attendance']),
        'Going_outside': float(form_data['Going_outside']),
        'Drained_after_socializing': form_data['Drained_after_socializing'],
        'Friends_circle_size': float(form_data['Friends_circle_size']),
        'Post_frequency': float(form_data['Post_frequency'])
    }
    input_df = pd.DataFrame([data])

    # Handle one-hot encoding for categorical features
    # These are the columns the original preprocess function would have created.
    # We need to ensure they are present and in the correct order.
    
    # Initialize all one-hot encoded columns to 0
    # Based on your previous preprocess code with `drop_first=True`,
    # 'Stage_fear' with categories 'No'/'Yes' would become 'Stage_fear_Yes'.
    # 'Drained_after_socializing' with categories 'No'/'Yes' would become 'Drained_after_socializing_Yes'.
    
    # Example for Stage_fear:
    if 'Stage_fear_Yes' in train_columns:
        input_df['Stage_fear_Yes'] = (input_df['Stage_fear'] == 'Yes').astype(int)
    
    # Example for Drained_after_socializing:
    if 'Drained_after_socializing_Yes' in train_columns:
        input_df['Drained_after_socializing_Yes'] = (input_df['Drained_after_socializing'] == 'Yes').astype(int)

    # Drop the original categorical columns
    input_df = input_df.drop(columns=['Stage_fear', 'Drained_after_socializing'])

    # Ensure the columns are in the same order as the training data
    # Create a DataFrame with all original training columns, filled with zeros.
    # Then, update the values with the current input.
    final_input_df = pd.DataFrame(0, index=[0], columns=train_columns)
    for col in input_df.columns:
        if col in final_input_df.columns:
            final_input_df[col] = input_df[col].values

    return final_input_df

@app.route('/')
def home():
    """
    Renders the index.html template.
    """
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    Handles the prediction request.
    """
    if model is None:
        return jsonify({'error': 'Model not loaded. Please check the server logs.'}), 500

    try:
        # Get data from the form submission
        form_data = request.json
        print("Received form data:", form_data)

        # Preprocess the data
        processed_data = preprocess_input(form_data)
        print("Processed data for prediction:", processed_data)

        # Make a prediction
        prediction_encoded = model.predict(processed_data)[0]
        prediction_label = target_mapping.get(prediction_encoded, 'Unknown')
        print("Prediction:", prediction_label)

        # Return the prediction as a JSON response
        return jsonify({'prediction': prediction_label})

    except Exception as e:
        print(f"An error occurred: {e}")
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    # You might want to use a more robust server like Gunicorn for production
    # In a typical local dev environment, this is fine
    app.run(debug=True)
