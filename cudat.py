import torch

# 1. 检查CUDA是否可用
is_available = torch.cuda.is_available()
print(f"CUDA is available: {is_available}")

# 2. 如果可用，则打印更多详细信息
if is_available:
    # 获取GPU数量
    device_count = torch.cuda.device_count()
    print(f"Number of GPUs available: {device_count}")

    # 获取当前GPU的索引号
    current_device = torch.cuda.current_device()
    print(f"Current GPU index: {current_device}")

    # 获取当前GPU的名称
    device_name = torch.cuda.get_device_name(current_device)
    print(f"Current GPU name: {device_name}")
else:
    print("CUDA not found. The model will run on CPU.")

