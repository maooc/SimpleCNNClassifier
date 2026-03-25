# SimpleCNNClassifier Docker Image
# 支持训练和推理服务

FROM python:3.9-slim

# 设置工作目录
WORKDIR /app

# 安装系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    wget \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 复制依赖文件
COPY requirements.txt .
COPY requirements-api.txt .

# 安装 Python 依赖
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir -r requirements-api.txt

# 复制项目代码
COPY config.py .
COPY net.py .
COPY net_tan2018.py .
COPY utils.py .
COPY train.py .
COPY eval.py .
COPY prepare_dataset.py .
COPY app.py .

# 创建日志和模型目录
RUN mkdir -p logs models dataset

# 暴露 API 端口
EXPOSE 8000

# 默认命令（可被覆盖）
CMD ["python", "train.py"]
