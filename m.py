import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import f1_score
import joblib # 用于保存scaler

# --- 1. 环境与设备设置 ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# --- 2. 数据加载与预处理 ---
# 注意：此为示例路径，请替换为你的实际路径
df = pd.read_csv('Wednesday-workingHours.pcap_ISCX.csv')

# <--- 此处插入你在科研训练中使用的完整数据清洗代码 --->
# 例如：清理列名、处理inf/NaN、筛选'BENIGN'和'DoS Hulk'等
# ... (此处省略，请确保你的数据清洗步骤与之前一致)
# 假设清洗后的df已准备好

# 识别类别和连续特征
categorical_features = ['Protocol']
# 假设 'Protocol' 列中的值为 'TCP', 'UDP', 'ICMP' 等字符串
# 为了能被LabelEncoder处理，需要先将其转换为数值
protocol_map = {p: i for i, p in enumerate(df['Protocol'].unique())}
df['Protocol'] = df['Protocol'].map(protocol_map)


# 从DataFrame中获取所有列名
all_cols = [col for col in df.columns if col not in ['Label']] # 假设 'Label' 是你的目标列
continuous_features = [col for col in all_cols if col not in categorical_features]

# 对类别特征进行编码 (虽然上面已经手动编码，但使用LabelEncoder更规范)
# label_encoders = {}
# for col in categorical_features:
#     le = LabelEncoder()
#     df[col] = le.fit_transform(df[col])
#     label_encoders[col] = le
#     print(f"Feature '{col}' has {len(le.classes_)} unique categories.")

# 对连续特征进行标准化
scaler = StandardScaler()
df[continuous_features] = scaler.fit_transform(df[continuous_features])
joblib.dump(scaler, 'scaler.pkl') # 保存scaler以备后用
print("Scaler saved as scaler.pkl")

# 准备X和y
X_categ = torch.tensor(df[categorical_features].values, dtype=torch.int64)
X_cont = torch.tensor(df[continuous_features].values, dtype=torch.float32)

y_encoder = LabelEncoder()
y = torch.tensor(y_encoder.fit_transform(df['Label']), dtype=torch.float32)

# 数据集划分
X_train_categ, X_test_categ, X_train_cont, X_test_cont, y_train, y_test = train_test_split(
    X_categ, X_cont, y, test_size=0.3, random_state=42, stratify=y
)

# 创建PyTorch DataLoader
train_dataset = TensorDataset(X_train_categ, X_train_cont, y_train)
test_dataset = TensorDataset(X_test_categ, X_test_cont, y_test)

train_loader = DataLoader(train_dataset, batch_size=512, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=1024)


# --- 3. 模型定义与实例化 ---
# (使用第二步中定义的模型)
model = TabTransformer(
    categories = (len(protocol_map),),  # 动态获取类别数
    num_continuous = len(continuous_features),
    dim = 32,
    dim_out = 1,
    depth = 6,
    heads = 8,
    attn_dropout = 0.1,
    ff_dropout = 0.1,
    mlp_hidden_mults = (4, 2),
).to(device)


# --- 4. 训练设置 ---
criterion = nn.BCEWithLogitsLoss() # 内部包含Sigmoid，比自己加Sigmoid更稳定
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
epochs = 20


# --- 5. 训练与验证循环 ---
for epoch in range(epochs):
    model.train()
    total_loss = 0
    for batch_categ, batch_cont, batch_y in train_loader:
        batch_categ, batch_cont, batch_y = batch_categ.to(device), batch_cont.to(device), batch_y.to(device)

        optimizer.zero_grad()
        outputs = model(batch_categ, batch_cont)
        loss = criterion(outputs.squeeze(), batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    # 验证
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch_categ, batch_cont, batch_y in test_loader:
            batch_categ, batch_cont = batch_categ.to(device), batch_cont.to(device)
            outputs = model(batch_categ, batch_cont)
            preds = torch.sigmoid(outputs).squeeze().round() # 转换为0或1的预测
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch_y.cpu().numpy())

    f1 = f1_score(all_labels, all_preds)

    print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(train_loader):.4f}, Test F1-Score: {f1:.4f}")


# --- 6. 保存模型 ---
torch.save(model.state_dict(), 'tab_transformer_model.pth')
print("Model saved as tab_transformer_model.pth")
