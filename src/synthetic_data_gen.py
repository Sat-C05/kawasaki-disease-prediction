
import pandas as pd
import numpy as np
import random

def generate_medical_data(num_samples=3000):
    data = []
    
    # Define possible categories
    genders = ['Male', 'Female']
    ethnicities = ['Asian', 'Black', 'Caucasian', 'Hispanic', 'Other']
    locations = ['Urban', 'Rural']
    symptoms_list = ['Rash', 'Conjunctivitis', 'Strawberry Tongue', 'Peeling Skin', 'Lymph Node Swelling', 'Red Eyes']
    lab_tests = ['High CRP', 'Low Albumin', 'Elevated ESR', 'Normal', 'Abnormal Liver Function']
    echo_results = ['Normal', 'Dilation', 'Aneurysm']
    treatments = ['IVIG', 'Aspirin', 'Steroids', 'Observational']
    complications_list = ['None', 'Coronary Artery Aneurysm', 'Myocarditis', 'Shock Syndrome']
    outcomes_list = ['Stable', 'Improvement', 'Worsening']
    follow_ups = ['Scheduled', 'Not Scheduled']

    for _ in range(num_samples):
        # Base attributes
        age = np.random.randint(0, 18)
        gender = np.random.choice(genders)
        ethnicity = np.random.choice(ethnicities)
        location = np.random.choice(locations)
        
        # Risk factors (Correlation logic)
        # Younger children (<5) often have higher risks
        is_young = age < 5
        is_male = gender == 'Male' 
        
        # Clinical Features
        fever_duration = np.random.randint(1, 15)
        # Longer fever increases risk
        
        symptom = np.random.choice(symptoms_list)
        lab = np.random.choice(lab_tests)
        treatment = np.random.choice(treatments)
        
        # Determine Outcome Logic (The "Ground Truth" for accuracy)
        risk_score = 0
        
        # 1. Age Factor (Probabilistic)
        if is_young and random.random() > 0.1: risk_score += 2 # 90% correlation
        
        # 2. Gender Factor
        if is_male and random.random() > 0.2: risk_score += 1
        
        # 3. Fever Factor
        if fever_duration > 10: risk_score += 3
        elif fever_duration > 5: risk_score += 1
        
        # 4. Lab Results (Overlap: sometimes High CRP is mild)
        if lab in ['High CRP', 'Elevated ESR', 'Low Albumin']: 
            if random.random() > 0.15: risk_score += 2
        elif lab == 'Normal': 
            risk_score -= 2
        
        # 5. Treatment (IVIG works well)
        if treatment == 'IVIG': risk_score -= 3
        elif treatment == 'Aspirin': risk_score -= 1
        elif treatment == 'Observational': risk_score += 2 
        
        # 6. Complications
        echo = 'Normal'
        complication = 'None'
        
        # Add randomness to echo/complications based on risk
        base_prob = 0.5 # Random factor
        
        if risk_score > 3:
            # High risk
            if random.random() < 0.8: # 80% chance of distinct severe features
                 echo = np.random.choice(['Dilation', 'Aneurysm'])
                 complication = np.random.choice(['Coronary Artery Aneurysm', 'Myocarditis'], p=[0.7, 0.3])
                 risk_score += 4
        elif risk_score > 0:
            if random.random() < 0.3:
                complication = 'Shock Syndrome'
                risk_score += 2
        
        # Adding "Confusing" cases (Noise)
        # Simulate misdiagnosis or outlier biology
        if random.random() < 0.05: # 5% of data is just random/noisy
             risk_score += np.random.choice([-5, 5])

        # Determine Target based on biological risk
        if risk_score >= 5:
            target = 'Severe'
        elif risk_score >= 0:
            target = 'Mild'
        else:
            target = 'None'
            
        # Clinical Outcome (Current Status) is correlated but not identical
        # It reflects the *current* trajectory, but long-term effects might differ
        prob_worsening = 0.8 if target == 'Severe' else 0.1
        prob_stable = 0.8 if target == 'Mild' else 0.2
        
        rand_val = random.random()
        if rand_val < prob_worsening:
            clinical_outcome = 'Worsening'
        elif rand_val < prob_worsening + prob_stable:
             clinical_outcome = 'Stable'
        else:
             clinical_outcome = 'Improvement'
             
        # Feature Interaction: Treatment Resistance
        # If IVIG was given but status is Worsening -> High Risk of Coronary Artery Anomalies
        if treatment == 'IVIG' and clinical_outcome == 'Worsening':
            if random.random() < 0.6:
                target = 'Severe' # Overwrite target to reflect resistance
                
        # Final Label Noise (The "Human Error" or "Unexplained" factor)
        if random.random() < 0.03: # 3% label flip
             target = np.random.choice(['Mild', 'None', 'Severe'])

        row = {
            'Patient ID': np.random.randint(10000, 99999),
            'Date of Diagnosis': '2022-01-01', 
            'Age at Diagnosis': age,
            'Gender': gender,
            'Ethnicity': ethnicity,
            'Location': location,
            'Fever Duration': fever_duration,
            'Symptoms': symptom,
            'Laboratory Tests': lab,
            'Echocardiography': echo,
            'Treatment Approach': treatment,
            'Clinical Outcomes': clinical_outcome,
            'Complications': complication,
            'Follow-up Visits': np.random.choice(follow_ups),
            'Long-Term Effects': target
        }
        data.append(row)
        
    return pd.DataFrame(data)

if __name__ == "__main__":
    df = generate_medical_data(3000)
    filepath = r"c:\kawasaki_prototype\Kaggle Dataset\kawasaki_disease_dataset_enhanced.csv"
    df.to_csv(filepath, index=False)
    print(f"Generated {len(df)} realistic samples to {filepath}")
