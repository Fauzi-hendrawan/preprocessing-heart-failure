import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
import os

def load_and_preprocess_data(input_path, output_path):
    # 1. Load Data
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"File tidak ditemukan di: {input_path}")
        
    df = pd.read_csv(input_path)
    print(f"Data dimuat. Shape awal: {df.shape}")

    # 2. Definisi Fitur & Target
    target_column = 'DEATH_EVENT'
    if target_column not in df.columns:
         raise ValueError(f"Kolom target '{target_column}' tidak ditemukan dalam dataset.")

    X = df.drop(target_column, axis=1)
    y = df[target_column]

    # 3. Split Data (Samakan dengan eksperimen: 80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 4. Preprocessing (Standard Scaler)
    numerical_features = ['age', 'creatinine_phosphokinase', 'ejection_fraction', 
                          'platelets', 'serum_creatinine', 'serum_sodium', 'time']
    categorical_features = ['anaemia', 'diabetes', 'high_blood_pressure', 'sex', 'smoking']

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', 'passthrough', categorical_features)
        ])

    # Fit pada training, transform pada training & test
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    feature_names = numerical_features + categorical_features
    
    X_train_df = pd.DataFrame(X_train_processed, columns=feature_names)
    X_test_df = pd.DataFrame(X_test_processed, columns=feature_names)
    train_df = pd.concat([X_train_df, y_train.reset_index(drop=True)], axis=1)
    test_df = pd.concat([X_test_df, y_test.reset_index(drop=True)], axis=1)

    # 5. Simpan Data
    os.makedirs(output_path, exist_ok=True)
    train_df.to_csv(os.path.join(output_path, 'train_data.csv'), index=False)
    test_df.to_csv(os.path.join(output_path, 'test_data.csv'), index=False)
    
    print(f"Preprocessing selesai. Data disimpan di: {output_path}")

if __name__ == "__main__":
    INPUT_FILE = '../heart_failure_raw/heart_failure_dataset.csv'
    OUTPUT_DIR = 'heart_failure_preprocessing' 
    
    load_and_preprocess_data(INPUT_FILE, OUTPUT_DIR)