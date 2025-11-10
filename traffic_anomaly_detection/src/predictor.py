import torch
import joblib
import json
import os
import pandas as pd
import numpy as np
import yaml

from src.model import build_model

class Predictor:
    def __init__(self, artifacts_path):
        self.artifacts_path = artifacts_path
        self.model = None
        self.scaler = None
        self.metadata = None
        self.device = None
        self._load_artifacts()

    def _load_artifacts(self):
        print(f"Loading artifacts from {self.artifacts_path}...")
        
        # Load model
        model_path = os.path.join(self.artifacts_path, 'tab_transformer_model.pth')
        # We need config to build the model structure first
        config_path = os.path.join('traffic_anomaly_detection', 'config', 'main_config.yaml')
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)

        # The model needs cardinalities for categorical features
        metadata_path = os.path.join(self.artifacts_path, 'metadata.json')
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)
        
        categories_cardinalities = [v for k, v in self.metadata['cat_feat_cardinality'].items()]

        self.model = build_model(config, categories=categories_cardinalities)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        print("Model loaded successfully.")

        # Load scaler
        scaler_path = os.path.join(self.artifacts_path, 'scaler.pkl')
        self.scaler = joblib.load(scaler_path)
        print("Scaler loaded successfully.")
        
        print("Artifacts loaded.")

    def preprocess_input(self, input_df: pd.DataFrame):
        print("Preprocessing input data...")
        # Ensure all required columns are present
        required_num_features = self.scaler.feature_names_in_
        required_cat_features = list(self.metadata['cat_feat_mappings'].keys())

        for col in required_num_features:
            if col not in input_df.columns:
                raise ValueError(f"Missing numerical feature: {col}")
        for col in required_cat_features:
            if col not in input_df.columns:
                raise ValueError(f"Missing categorical feature: {col}")

        # Scale numerical features
        input_df[required_num_features] = self.scaler.transform(input_df[required_num_features])

        # Encode categorical features
        cat_codes_list = []
        for col in required_cat_features:
            mapping = self.metadata['cat_feat_mappings'][col]
            # Create a reverse mapping from category name to code
            reverse_mapping = {v: int(k) for k, v in mapping.items()}
            
            # Get the total number of categories for this feature (for unseen values)
            num_categories = self.metadata['cat_feat_cardinality'][col] - 1
            
            codes = input_df[col].apply(lambda x: reverse_mapping.get(x, num_categories)).values
            cat_codes_list.append(codes)

        cats = torch.tensor(np.stack(cat_codes_list, axis=1), dtype=torch.int64).to(self.device)
        conts = torch.tensor(input_df[required_num_features].values, dtype=torch.float32).to(self.device)
        
        print("Input data preprocessed.")
        return conts, cats

    def predict(self, input_df: pd.DataFrame):
        conts, cats = self.preprocess_input(input_df)
        
        with torch.no_grad():
            outputs = self.model(conts, cats)
            probs = torch.sigmoid(outputs).cpu().numpy()
            predictions = (probs > 0.5).astype(int)
            
        return predictions, probs