import torch

# 载入你的权重文件
checkpoint = torch.load("E:\山东理工大学\小论文2\plotpheno\models\weight.pth", map_location="cpu")

# 获取模型权重字典（OpenMMLab 权重保存在 'state_dict' 中）
state_dict = checkpoint.get("state_dict", checkpoint)

# 统计所有参数的元素总数
total_params = sum(p.numel() for p in state_dict.values())

print(f"总参数量: {total_params / 1e6:.2f} M")