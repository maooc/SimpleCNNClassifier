#!/bin/bash
# Docker 环境验证脚本
# 用于验证 Docker 容器内训练和推理的一致性

set -e

echo "========================================"
echo "Docker 训练-推理闭环验证脚本"
echo "========================================"

# 检查 Docker 是否运行
if ! docker info > /dev/null 2>&1; then
    echo "错误: Docker 未运行或无法连接"
    exit 1
fi

echo ""
echo "1. 构建 Docker 镜像..."
echo "----------------------------------------"
docker build -t cnn-classifier-verify .

echo ""
echo "2. 验证容器内模型是否可正确加载..."
echo "----------------------------------------"
docker run --rm -v "$(pwd)/logs:/app/logs" cnn-classifier-verify python -c "
import torch
from net import NetExample
import os

MODEL_PATH = './logs/dog_vs_cat.pth'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

if os.path.exists(MODEL_PATH):
    model = NetExample(in_channels=3, out_classes=2)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    print(f'Docker 容器中模型加载成功: {MODEL_PATH}')
    print(f'使用设备: {device}')
    
    # 测试推理
    test_input = torch.randn(1, 3, 224, 224).to(device)
    with torch.no_grad():
        output = model(test_input)
    print(f'推理测试通过, 输出形状: {output.shape}')
    print('✓ Docker 环境验证通过!')
else:
    print('模型文件不存在，请先运行训练: docker compose run --rm train')
"

echo ""
echo "3. 验证 Docker Compose 配置..."
echo "----------------------------------------"
docker compose config > /dev/null && echo "✓ Docker Compose 配置有效"

echo ""
echo "========================================"
echo "验证完成！"
echo "========================================"
echo ""
echo "可用命令:"
echo "  docker compose run --rm train    # 运行训练"
echo "  docker compose up -d inference   # 启动推理 API 服务"
echo "  docker compose run --rm eval     # 运行评估"
echo "  docker compose down              # 停止服务"
echo ""
echo "API 文档: http://localhost:8000/docs"