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

## Docker 部署指南

本项目支持 Docker 化部署，包含训练、推理 API 和评估服务。

### 快速开始

#### 1. 构建镜像
```bash
docker compose build
```

#### 2. 运行训练服务
```bash
docker compose --profile train up
```

#### 3. 运行推理 API 服务
```bash
docker compose --profile api up -d
```
API 将在 http://localhost:8000 启动

#### 4. 运行评估服务
```bash
docker compose --profile eval up
```

### API 接口文档

启动 API 服务后，可以访问以下端点：

| 端点 | 方法 | 描述 |
|------|------|------|
| `/` | GET | API 信息 |
| `/health` | GET | 健康检查 |
| `/predict` | POST | 单张图片预测 |
| `/predict/batch` | POST | 批量图片预测 |
| `/model/info` | GET | 模型信息 |

#### 预测示例
```bash
# 单张图片预测
curl -X POST "http://localhost:8000/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@cat.jpg"

# 返回示例
{
  "filename": "cat.jpg",
  "predicted_class": "cat",
  "confidence": 0.9876,
  "class_probabilities": {
    "cat": 0.9876,
    "dog": 0.0124
  }
}
```

### Docker Compose 服务说明

| 服务名 | Profile | 描述 |
|--------|---------|------|
| `train` | `train` | 训练 CNN 模型 |
| `api` | `api` | FastAPI 推理服务 |
| `eval` | `eval` | 模型评估 |
| `prepare` | `prepare` | 数据集准备 |

### 环境变量

| 变量名 | 默认值 | 描述 |
|--------|--------|------|
| `MODEL_PATH` | `./logs/dog_vs_cat.pth` | 模型文件路径 |

### GPU 支持

确保已安装 NVIDIA Docker 运行时，Docker Compose 配置已包含 GPU 资源分配。

---

## CI/CD

本项目使用 GitHub Actions 进行持续集成和部署：

- **代码检查**: flake8 代码质量检查
- **测试构建**: 验证依赖安装和导入
- **Docker 构建**: 自动构建并推送镜像到 GitHub Container Registry
- **安全扫描**: Trivy 漏洞扫描

---

## 项目结构

```
.
├── app.py                 # FastAPI 推理服务
├── config.py              # 全局配置
├── docker-compose.yml     # Docker Compose 配置
├── Dockerfile             # Docker 镜像构建
├── eval.py                # 评估脚本
├── net.py                 # 网络模型定义
├── net_tan2018.py         # 其他网络模型
├── prepare_dataset.py     # 数据集准备
├── reduce_dataset.py      # 数据集缩减
├── requirements.txt       # Python 依赖
├── requirements-api.txt   # API 服务依赖
├── train.py               # 训练脚本
└── utils.py               # 工具函数
```

## 许可证

详见 [LICENSE](LICENSE) 文件。
