# Simple CNN Classifier

This is a very simple repo for explaining basic concepts about 
Convolutional Neural Networks (CNNs) to beginners.
The example exploits the PyTorch library (https://pytorch.org/) 
for performing a basic binary classification task on the Kaggle
Dogs vs. Cats dataset (https://www.kaggle.com/c/dogs-vs-cats/data).

## Preparing the dataset
1) Download the dataset from Kaggle 
2) Use the script ``prepare_dataset.py`` in order to split train 
   samples in two folders.
  
## Training
Use the script ``train.py`` in order to train a CNN for this purpose.

## Validation
Use the script ``eval.py`` in order to evaluate the CNN performance on this task.

---

## Docker 部署

### 快速开始

```bash
# 构建镜像
docker build -t simplecnn-classifier .

# 运行推理服务
docker run -d -p 8000:8000 -v $(pwd)/logs:/app/logs simplecnn-classifier
```

### 使用 Docker Compose

本项目提供多种服务配置：

```bash
# 启动推理服务
docker-compose --profile inference up -d

# 运行训练
docker-compose --profile train run training

# 运行评估
docker-compose --profile eval run evaluation

# 开发模式（支持热重载）
docker-compose --profile dev up
```

### 服务说明

| 服务 | 用途 | 端口 |
|------|------|------|
| `inference` | 推理 API 服务 | 8000 |
| `training` | 模型训练 | - |
| `evaluation` | 模型评估 | - |
| `dev` | 开发环境 | 8000 |

### 训练-推理闭环

1. **训练模型**：
```bash
# 准备数据集到 dataset_reduced/train/{cat,dog}
docker-compose --profile train run training
```

2. **启动推理服务**：
```bash
docker-compose --profile inference up -d
```

3. **验证模型加载**：
```bash
curl http://localhost:8000/
# 返回 model_info 包含 "status": "trained"
```

---

## FastAPI 推理 API

### 启动服务

```bash
# 使用 Docker Compose
docker-compose --profile inference up -d

# 或直接运行
uvicorn app:app --host 0.0.0.0 --port 8000
```

### API 端点

| 端点 | 方法 | 描述 |
|------|------|------|
| `/` | GET | 服务状态（含模型信息） |
| `/health` | GET | 健康检查 |
| `/predict` | POST | 单张图片预测 |
| `/predict/batch` | POST | 批量图片预测 |

### 使用示例

```bash
# 健康检查
curl http://localhost:8000/health

# 单张图片预测
curl -X POST "http://localhost:8000/predict" \
  -H "accept: application/json" \
  -F "file=@/path/to/image.jpg"

# 批量预测
curl -X POST "http://localhost:8000/predict/batch" \
  -F "files=@image1.jpg" \
  -F "files=@image2.jpg"
```

### Python 调用示例

```python
import requests

url = "http://localhost:8000/predict"
files = {"file": open("test.jpg", "rb")}
response = requests.post(url, files=files)
print(response.json())
```

---

## GitHub Actions CI/CD

本项目配置了自动化 CI/CD 流程：

- **代码检查**: Flake8 语法检查
- **导入测试**: 验证模块导入
- **Docker 构建**: 自动构建镜像
- **安全扫描**: Trivy 漏洞扫描

---

## 项目结构

```
.
├── Dockerfile              # Docker 镜像配置
├── docker-compose.yml      # Docker Compose 配置
├── app.py                  # FastAPI 推理 API
├── train.py                # 训练脚本（原始）
├── train_simple.py         # 训练脚本（简化版）
├── eval.py                 # 评估脚本
├── net.py                  # 网络定义
├── config.py               # 配置文件
├── requirements.txt        # Python 依赖
├── .github/
│   └── workflows/
│       └── ci.yml          # CI 配置
├── dataset_reduced/       # 数据集目录
│   ├── train/
│   │   ├── cat/
│   │   └── dog/
│   └── val/
│       ├── cat/
│       └── dog/
└── logs/                   # 模型保存目录
    ├── dog_vs_cat.pth      # 模型权重
    └── model_info.json     # 模型元信息
```

---

## 环境要求

- Python 3.9+
- PyTorch
- FastAPI
- Docker (可选)
