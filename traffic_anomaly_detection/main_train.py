import yaml
import os
import torch
from src.data_preprocessor import DataPreprocessor
from src.model import build_model
from src.trainer import Trainer
from src.visualization import plot_confusion_matrix, plot_roc_curve

os.environ['CUDA_LAUNCH_BLOCKING'] = "1"

def main():
    print("Starting the training pipeline...")
    
    # 1. 加载配置
    # The config file is inside the traffic_anomaly_detection directory
    config_path = os.path.join('traffic_anomaly_detection', 'config', 'main_config.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 2. 数据预处理
    preprocessor = DataPreprocessor(config_path)
    # For MVP, use a 10% sample of the data
    train_loader, val_loader, test_loader, categories_cardinalities = preprocessor.run(sample_frac=0.1)
    print("Data preprocessing and DataLoader creation complete.")

    # 3. 构建模型
    # The number of numerical features is now determined in the preprocessor
    # We need to update the config object if it was auto-detected
    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(preprocessor.config, f)
    model = build_model(preprocessor.config, categories=categories_cardinalities)
    print("Model built successfully.")

    # 4. 初始化训练器
    trainer = Trainer(model, train_loader, val_loader, test_loader, preprocessor.config)
    print("Trainer initialized.")

    # 5. 运行训练 (跳过)
    # print("Starting training run...")
    # trainer.run_training()
    
    # 6. 评估模型
    print("\nEvaluating the best model on the test set...")
    model_path = os.path.join('traffic_anomaly_detection', config['paths']['artifacts'], 'tab_transformer_model.pth')
    
    if os.path.exists(model_path):
        # Determine device from config, same logic as in Trainer
        if config['training_params']['device'] == 'auto':
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = config['training_params']['device']
            
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device) 
        print("Best model loaded for evaluation.")
        
        # 运行评估
        report, y_true, y_pred_probs, y_pred_classes = trainer.evaluate()
        print("Evaluation complete.")
        print("Evaluation Report:")
        for key, value in report.items():
            print(f"  {key}: {value:.4f}")
        
        # 保存评估报告
        report_path = os.path.join('traffic_anomaly_detection', config['paths']['artifacts'], 'evaluation_report.txt')
        with open(report_path, 'w') as f:
            f.write("Evaluation Report\n")
            f.write("===================\n")
            for key, value in report.items():
                f.write(f"{key}: {value:.4f}\n")
        print(f"\nEvaluation report saved to {report_path}")

        # 7. 可视化
        print("\nGenerating visualizations...")
        artifacts_path = os.path.join('traffic_anomaly_detection', config['paths']['artifacts'])
        # 从预处理器或配置中获取类别标签
        # 假设 'BENIGN' 是 0, 异常是 1
        class_names = preprocessor.label_encoder.classes_ if hasattr(preprocessor, 'label_encoder') else ['BENIGN', 'ATTACK']
        plot_confusion_matrix(y_true, y_pred_classes, classes=class_names, output_path=artifacts_path)
        plot_roc_curve(y_true, y_pred_probs, output_path=artifacts_path)
        print("Visualizations generated successfully.")
    else:
        print(f"Could not find the saved model at {model_path}. Skipping evaluation.")
    
    print("\nMVP training pipeline finished successfully!")

if __name__ == '__main__':
    main()