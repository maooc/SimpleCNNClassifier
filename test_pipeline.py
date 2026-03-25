#!/usr/bin/env python3
"""
训练-推理闭环测试脚本
用于验证从模型训练到推理服务的完整流程
"""
import os
import sys
import subprocess
import time
import requests
import torch
from PIL import Image
import numpy as np

# 配置
LOGS_DIR = './logs'
DATASET_DIR = './dataset_reduced'
MODEL_PATH = os.path.join(LOGS_DIR, 'dog_vs_cat.pth')
API_URL = 'http://localhost:8000'

def create_test_directory_structure():
    """创建测试所需的目录结构"""
    print("=" * 60)
    print("1. 创建测试目录结构")
    print("=" * 60)
    
    # 创建 logs 目录
    os.makedirs(LOGS_DIR, exist_ok=True)
    print(f"✓ 日志目录: {LOGS_DIR}")
    
    # 创建简化的数据集结构（用于快速测试）
    for split in ['train', 'val']:
        for cls in ['cat', 'dog']:
            path = os.path.join(DATASET_DIR, split, cls)
            os.makedirs(path, exist_ok=True)
            print(f"✓ 数据集目录: {path}")
    
    # 生成测试图像（随机噪声图像）
    print("\n生成测试图像...")
    for split in ['train', 'val']:
        for cls in ['cat', 'dog']:
            for i in range(10):  # 每个类别生成10张测试图
                img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
                img_path = os.path.join(DATASET_DIR, split, cls, f'img_{i}.jpg')
                img.save(img_path)
    
    print(f"✓ 测试数据集已生成: {DATASET_DIR}")

def run_training():
    """运行训练流程（简化版本）"""
    print("\n" + "=" * 60)
    print("2. 运行模型训练")
    print("=" * 60)
    
    # 创建一个简化的训练脚本用于快速测试
    quick_train_script = '''
import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

from net import NetExample
from config import transform_train, transform_test, batch_size, num_workers

# 配置
logs_dir = './logs'
os.makedirs(logs_dir, exist_ok=True)
PATH = os.path.join(logs_dir, 'dog_vs_cat.pth')

# 快速训练配置
quick_epochs = 1
cuda = torch.cuda.is_available()

# 加载数据集
dataset_folder = './dataset_reduced'
train_folder = os.path.join(dataset_folder, "train")

print(f"从 {train_folder} 加载数据集...")
train_dataset = torchvision.datasets.ImageFolder(
    root=train_folder,
    transform=transform_train
)

train_dataloader = torch.utils.data.DataLoader(
    train_dataset, 
    batch_size=min(batch_size, 8),
    shuffle=True, 
    num_workers=num_workers
)

print(f"类别: {train_dataset.classes}")
print(f"样本数量: {len(train_dataset)}")

# 创建模型
net = NetExample(in_channels=3, out_classes=2)
if cuda:
    net = net.cuda()

# 损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(net.parameters(), lr=0.01, momentum=0.9)

# 快速训练
print(f"开始快速训练 ({quick_epochs} 轮)...")
net.train()
for epoch in range(quick_epochs):
    running_loss = 0.0
    for i, data in enumerate(train_dataloader, 0):
        inputs, labels = data
        if cuda:
            inputs, labels = inputs.cuda(), labels.cuda()
            
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        if i % 2 == 1:
            print(f"[迭代 {i+1}] loss: {running_loss / 2:.3f}")
            running_loss = 0.0

# 保存模型
print(f"保存模型到: {PATH}")
torch.save(net.state_dict(), PATH)
print("训练完成!")
'''
    
    # 在当前目录创建训练脚本以确保模块可导入
    script_path = './quick_train_tmp.py'
    with open(script_path, 'w') as f:
        f.write(quick_train_script)
    
    try:
        result = subprocess.run(
            [sys.executable, script_path],
            capture_output=True,
            text=True,
            cwd=os.getcwd()
        )
        print(result.stdout)
        if result.stderr:
            print("警告/错误信息:", result.stderr)
    except Exception as e:
        print(f"训练执行出错: {e}")
        return False
    
    # 验证模型文件生成
    if os.path.exists(MODEL_PATH):
        print(f"✓ 模型文件已生成: {MODEL_PATH}")
        print(f"  文件大小: {os.path.getsize(MODEL_PATH) / 1024:.2f} KB")
        return True
    else:
        print(f"✗ 错误: 未找到模型文件 {MODEL_PATH}")
        return False

def verify_model_load():
    """验证模型能否正确加载"""
    print("\n" + "=" * 60)
    print("3. 验证模型加载")
    print("=" * 60)
    
    from net import NetExample
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    try:
        model = NetExample(in_channels=3, out_classes=2)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.to(device)
        model.eval()
        print("✓ 模型成功加载!")
        
        # 测试推理
        test_input = torch.randn(1, 3, 224, 224).to(device)
        with torch.no_grad():
            output = model(test_input)
        print(f"✓ 推理测试通过，输出形状: {output.shape}")
        return True
    except Exception as e:
        print(f"✗ 模型加载失败: {e}")
        return False

def test_fastapi_app_directly():
    """直接测试 FastAPI 应用（不启动服务器）"""
    print("\n" + "=" * 60)
    print("4. 直接测试 FastAPI 应用逻辑")
    print("=" * 60)
    
    # 模拟 app.py 中的模型加载逻辑
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    
    try:
        # 导入 app 模块
        import importlib
        import app as app_module
        importlib.reload(app_module)
        
        # 手动调用启动事件
        import asyncio
        asyncio.run(app_module.load_model())
        
        if app_module.model is not None:
            print("✓ FastAPI 应用成功加载模型!")
            return True
        else:
            print("✗ FastAPI 应用未能加载模型")
            return False
    except Exception as e:
        print(f"✗ FastAPI 应用测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def create_test_image():
    """创建测试图像"""
    img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    test_img_path = '/tmp/test_prediction.jpg'
    img.save(test_img_path)
    return test_img_path

def run_full_pipeline_test():
    """运行完整的端到端测试"""
    print("\n" + "=" * 60)
    print("运行完整的训练-推理闭环测试")
    print("=" * 60)
    
    results = {}
    
    # 步骤1: 创建目录结构和测试数据
    create_test_directory_structure()
    results['directory'] = True
    
    # 步骤2: 运行训练
    results['training'] = run_training()
    
    # 步骤3: 验证模型加载
    results['model_load'] = verify_model_load()
    
    # 步骤4: 测试 FastAPI 应用
    results['fastapi_test'] = test_fastapi_app_directly()
    
    # 汇总结果
    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)
    
    all_passed = True
    for test_name, passed in results.items():
        status = "通过" if passed else "失败"
        print(f"{test_name}: {status}")
        if not passed:
            all_passed = False
    
    print("-" * 60)
    if all_passed:
        print("✓ 所有测试通过! 训练-推理闭环正常工作!")
    else:
        print("✗ 部分测试失败，请检查上面的错误信息")
    
    return all_passed

def cleanup():
    """清理测试文件"""
    print("\n" + "=" * 60)
    print("清理临时文件")
    print("=" * 60)
    
    # 保留生成的模型，方便后续测试
    print("提示: 生成的模型文件保存在 ./logs/dog_vs_cat.pth")
    print("提示: 测试数据集保存在 ./dataset_reduced")
    print("可以使用以下命令启动推理服务:")
    print("  python -m uvicorn app:app --host 0.0.0.0 --port 8000")
    print("或使用 Docker:")
    print("  docker compose up -d inference")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='训练-推理闭环测试工具')
    parser.add_argument('--full', action='store_true', help='运行完整测试')
    parser.add_argument('--cleanup', action='store_true', help='清理测试文件')
    
    args = parser.parse_args()
    
    if args.cleanup:
        cleanup()
        sys.exit(0)
    
    if args.full:
        success = run_full_pipeline_test()
        sys.exit(0 if success else 1)
    else:
        print("使用方法:")
        print("  python test_pipeline.py --full     # 运行完整测试")
        print("  python test_pipeline.py --cleanup  # 清理测试文件")