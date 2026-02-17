
from flask import Flask, render_template, request, jsonify
import sys
import os
import joblib
import pandas as pd

# Add src to path so we can import modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

from src.inference import load_inference_artifacts, predict_patient

app = Flask(__name__)

# Load artifacts once at startup
artifacts = load_inference_artifacts(os.path.join(os.path.dirname(__file__), 'models'))

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/assessment')
def assessment():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not artifacts:
        return jsonify({'error': 'Model artifacts not loaded.'}), 500

    try:
        # Get data from form
        data = request.form.to_dict()
        
        # Convert numeric fields
        # Ideally, we should have a schema validation, but for prototype:
        numeric_fields = ['Age at Diagnosis', 'Fever Duration']
        for field in numeric_fields:
            if field in data:
                try:
                    data[field] = float(data[field])
                except ValueError:
                    data[field] = 0 # Default or error

        # Make prediction
        prediction, probability, explanations, model_votes = predict_patient(data, artifacts)
        
        return jsonify({
            'prediction': prediction,
            'probability': f"{probability:.1f}%",
            'explanations': explanations,
            'model_votes': model_votes
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
