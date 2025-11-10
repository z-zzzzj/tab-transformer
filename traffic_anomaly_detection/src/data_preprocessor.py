import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import yaml
import os
import joblib
import json
import torch
from torch.utils.data import TensorDataset, DataLoader

class DataPreprocessor:
    def __init__(self, config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        self.paths = self.config['paths']
        self.params = self.config['data_preprocessing']
        self.cat_features = self.params['categorical_features']
        self.num_features = self.params.get('numerical_features') # May be None
        self.target = self.params['target_column']

    def load_data(self, sample_frac=None):
        print(f"Loading data from {self.paths['raw_data']}...")
        data_path = self.paths['raw_data']
        df = pd.read_csv(data_path)
        df.columns = df.columns.str.strip()
        if sample_frac:
            print(f"Sampling {sample_frac*100}% of the data for MVP.")
            df = df.sample(frac=sample_frac, random_state=42)
        return df

    def clean_data(self, df):
        print("Cleaning data...")
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(inplace=True)
        return df

    def define_features(self, df):
        if not self.num_features:
            print("Numerical features not specified, auto-detecting...")
            self.num_features = [col for col in df.select_dtypes(include=np.number).columns 
                                 if col not in self.cat_features and col != self.target]
            self.config['data_preprocessing']['numerical_features'] = self.num_features
        print(f"Categorical features: {self.cat_features}")
        print(f"Numerical features: {self.num_features}")
        print(f"Target: {self.target}")

    def encode_labels(self, df):
        print("Encoding labels...")
        df[self.target] = df[self.target].apply(lambda x: 0 if 'BENIGN' in x else 1)
        return df

    def _create_and_save_metadata(self, df):
        print("Creating and saving metadata...")
        metadata = {'cat_feat_cardinality': {}}
        for col in self.cat_features:
            df[col] = df[col].astype('category')
            metadata['cat_feat_cardinality'][col] = len(df[col].cat.categories) + 1
        
        metadata['cat_feat_mappings'] = {col: {i: cat for i, cat in enumerate(df[col].cat.categories)} 
                                         for col in self.cat_features}

        artifacts_dir = os.path.join('traffic_anomaly_detection', self.paths['artifacts'])
        os.makedirs(artifacts_dir, exist_ok=True)
        metadata_path = os.path.join(artifacts_dir, 'metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=4)
        print(f"Metadata saved to {metadata_path}")
        return metadata

    def scale_numerical_features(self, train_df, val_df, test_df):
        print("Scaling numerical features...")
        scaler = StandardScaler()
        train_df[self.num_features] = scaler.fit_transform(train_df[self.num_features])
        val_df[self.num_features] = scaler.transform(val_df[self.num_features])
        test_df[self.num_features] = scaler.transform(test_df[self.num_features])
        
        artifacts_dir = os.path.join('traffic_anomaly_detection', self.paths['artifacts'])
        scaler_path = os.path.join(artifacts_dir, 'scaler.pkl')
        joblib.dump(scaler, scaler_path)
        print(f"Scaler saved to {scaler_path}")
        return train_df, val_df, test_df

    def split_data(self, df):
        print("Splitting data...")
        train_val_df, test_df = train_test_split(df, test_size=self.params['test_size'], random_state=42, stratify=df[self.target])
        val_size_adjusted = self.params['val_size'] / (1 - self.params['test_size'])
        train_df, val_df = train_test_split(train_val_df, test_size=val_size_adjusted, random_state=42, stratify=train_val_df[self.target])
        return train_df, val_df, test_df

    def get_dataloaders(self, train_df, val_df, test_df):
        print("Creating DataLoaders...")
        batch_size = self.config['training_params']['batch_size']

        def create_dataset(df):
            cat_codes_list = []
            for col in self.cat_features:
                num_categories = len(train_df[col].cat.categories)
                codes = df[col].cat.codes.values.copy()
                codes[codes == -1] = num_categories  # Map unseen to the last index
                cat_codes_list.append(codes)
            
            cats = torch.tensor(np.stack(cat_codes_list, axis=1), dtype=torch.int64)
            conts = torch.tensor(df[self.num_features].values, dtype=torch.float32)
            labels = torch.tensor(df[self.target].values, dtype=torch.float32).unsqueeze(1)
            return TensorDataset(conts, cats, labels)

        train_dataset = create_dataset(train_df)
        val_dataset = create_dataset(val_df)
        test_dataset = create_dataset(test_df)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        return train_loader, val_loader, test_loader

    def run(self, sample_frac=None):
        df = self.load_data(sample_frac=sample_frac)
        df = self.clean_data(df)
        df = self.encode_labels(df)
        self.define_features(df)
        
        train_df, val_df, test_df = self.split_data(df)
        
        metadata = self._create_and_save_metadata(train_df)
        # Apply categorical encoding based on training set categories
        for col in self.cat_features:
            train_df[col] = train_df[col].astype('category')
            # Get the categories from the training set
            train_categories = train_df[col].cat.categories
            # Apply these categories to validation and test sets
            val_df[col] = pd.Categorical(val_df[col], categories=train_categories, ordered=True)
            test_df[col] = pd.Categorical(test_df[col], categories=train_categories, ordered=True)
            # Unseen categories will be handled in get_dataloaders by mapping them to a new index


        train_df, val_df, test_df = self.scale_numerical_features(train_df, val_df, test_df)
        
        train_loader, val_loader, test_loader = self.get_dataloaders(train_df, val_df, test_df)
        
        categories_cardinalities = [v for k, v in metadata['cat_feat_cardinality'].items()]

        print("Data preprocessing complete.")
        return train_loader, val_loader, test_loader, categories_cardinalities