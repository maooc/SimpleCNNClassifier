# Simple CNN Classifier
This is a very simple repo for explaining basic concepts about 
Convolutional Neural Networks (CNNs) to beginners.
The example exploits the PyTorch library (https://pytorch.org/) 
for performing a basic binary classification task on the Kaggle
Dogs vs. Cats dataset (https://www.kaggle.com/c/dogs-vs-cats/data).

## 快速开始 (Docker 部署)

本项目已支持 Docker 容器化部署，提供训练、评估和推理服务。

### 环境要求
- Docker
- Docker Compose
- NVIDIA GPU (可选，用于加速训练和推理)
- NVIDIA Container Toolkit (GPU 支持所需)

### 数据集准备

1) 从 Kaggle 下载 Dogs vs. Cats 数据集
2) 使用 `prepare_dataset.py` 脚本将训练样本分割到两个文件夹中
   ```bash
   python prepare_dataset.py
   ```

### Docker 命令说明

#### 1. 构建镜像
```bash
docker build -t cnn-classifier .
```

#### 2. 使用 Docker Compose 启动服务

##### 启动训练
```bash
docker compose run --rm train
```

##### 启动推理 API 服务
```bash
docker compose up -d inference
```

##### 启动评估
```bash
docker compose run --rm eval
```

##### 查看服务日志
```bash
docker compose logs -f inference
```

##### 停止服务
```bash
docker compose down
```

### 推理 API 使用说明

启动推理服务后，API 将在 `http://localhost:8000` 提供服务。

#### 可用接口

- `GET /` - 服务状态检查
- `GET /health` - 健康检查
- `POST /predict` - 单图预测 (支持 JPG/PNG 格式)
- `POST /predict_batch` - 批量图像预测

#### API 文档

访问 Swagger UI 文档：`http://localhost:8000/docs`

#### 使用示例

```bash
# 检查服务状态
curl http://localhost:8000/

# 单图预测
curl -X POST -F "file=@/path/to/your/image.jpg" http://localhost:8000/predict

# 批量预测
curl -X POST -F "files=@/path/to/image1.jpg" -F "files=@/path/to/image2.jpg" http://localhost:8000/predict_batch
```

响应示例：
```json
{
  "filename": "cat.jpg",
  "predicted_class": "cat",
  "confidence": 0.9876,
  "probabilities": {
    "cat": 0.9876,
    "dog": 0.0124
  }
}
```

## 传统方式运行

### Preparing the dataset
1) Download the dataset from Kaggle 
2) Use the script ``prepare_dataset.py`` in order to split train 
   samples in two folders.

### Training
Use the script ``train.py`` in order to train a CNN for this purpose.
```bash
python train.py
```

### Validation
Use the script ``eval.py`` in order to evaluate the CNN performance on this task.
```bash
python eval.py
```

### 本地启动推理 API
```bash
pip install fastapi uvicorn python-multipart
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

## CI/CD 流程

本项目配置了 GitHub Actions CI/CD 流程，包含：
- 代码质量检查 (flake8)
- 依赖安装测试
- Docker 镜像构建
- FastAPI 接口测试
- Docker Compose 配置验证

当代码推送到 `main` 或 `master` 分支时会自动触发 CI 流程。

## 项目结构

```
.
├── Dockerfile              # Docker 构建文件
├── docker-compose.yml      # Docker Compose 配置
├── app.py                  # FastAPI 推理服务
├── train.py                # 训练脚本
├── eval.py                 # 评估脚本
├── net.py                  # 网络模型定义
├── config.py               # 配置文件
├── utils.py                # 工具函数
├── requirements.txt        # Python 依赖
├── .github/
│   └── workflows/
│       └── ci.yml          # GitHub Actions CI 配置
├── logs/                   # 模型日志目录（自动创建）
└── dataset_reduced/        # 数据集目录（需自行准备）
```