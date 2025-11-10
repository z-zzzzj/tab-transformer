import torch
from torch.optim import AdamW
import torch.nn as nn
import os
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

class Trainer:
    def __init__(self, model, train_loader, val_loader, test_loader, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.config = config
        self.device = self._get_device()
        self.model.to(self.device)
        
        self.optimizer = AdamW(self.model.parameters(), lr=self.config['training_params']['learning_rate'])
        self.criterion = nn.BCEWithLogitsLoss()
        self.best_val_loss = float('inf')
        self.epochs_no_improve = 0

    def _get_device(self):
        if self.config['training_params']['device'] == 'auto':
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.config['training_params']['device']

    def train_epoch(self):
        self.model.train()
        total_loss = 0
        for conts, cats, labels in self.train_loader:
            conts, cats, labels = conts.to(self.device), cats.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(cats, conts)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            
        return total_loss / len(self.train_loader)

    def validate_epoch(self):
        self.model.eval()
        total_loss = 0
        with torch.no_grad():
            for conts, cats, labels in self.val_loader:
                conts, cats, labels = conts.to(self.device), cats.to(self.device), labels.to(self.device)
                outputs = self.model(cats, conts)
                loss = self.criterion(outputs, labels)
                total_loss += loss.item()
                
        return total_loss / len(self.val_loader)

    def _save_checkpoint(self, epoch, val_loss):
        artifacts_dir = os.path.join('traffic_anomaly_detection', self.config['paths']['artifacts'])
        os.makedirs(artifacts_dir, exist_ok=True)
        model_path = os.path.join(artifacts_dir, 'tab_transformer_model.pth')
        
        print(f"Validation loss decreased ({self.best_val_loss:.6f} --> {val_loss:.6f}). Saving model...")
        torch.save(self.model.state_dict(), model_path)
        self.best_val_loss = val_loss
        self.epochs_no_improve = 0

    def run_training(self):
        print(f"Starting training on {self.device}...")
        for epoch in range(self.config['training_params']['epochs']):
            train_loss = self.train_epoch()
            val_loss = self.validate_epoch()
            
            print(f"Epoch {epoch+1}/{self.config['training_params']['epochs']} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

            if val_loss < self.best_val_loss:
                self._save_checkpoint(epoch, val_loss)
            else:
                self.epochs_no_improve += 1
                if self.epochs_no_improve >= self.config['training_params']['early_stopping_patience']:
                    print(f"Early stopping triggered after {self.epochs_no_improve} epochs with no improvement.")
                    break
        
        print("Training finished.")

    def evaluate(self):
        self.model.eval()
        all_labels = []
        all_preds = []
        all_pred_probs = []
        with torch.no_grad():
            for conts, cats, labels in self.test_loader:
                conts, cats, labels = conts.to(self.device), cats.to(self.device), labels.to(self.device)
                
                outputs = self.model(cats, conts)
                probs = torch.sigmoid(outputs)
                preds = probs > 0.5
                
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_pred_probs.extend(probs.cpu().numpy())

        all_labels = np.array(all_labels)
        all_preds = np.array(all_preds)
        all_pred_probs = np.array(all_pred_probs)

        report = {
            'accuracy': accuracy_score(all_labels, all_preds),
            'precision': precision_score(all_labels, all_preds),
            'recall': recall_score(all_labels, all_preds),
            'f1_score': f1_score(all_labels, all_preds)
        }
        return report, all_labels, all_pred_probs, all_preds