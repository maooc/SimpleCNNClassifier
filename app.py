############################################
# FastAPI 推理服务
# 提供 CNN 模型的 REST API 接口
############################################

import os
import io
import torch
import torchvision
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image, ImageFile
from typing import Dict, List
import numpy as np

from config import transform_test, NUM_CLASSES, CHANNELS, mean_norm, std_norm
from net import Net, NetExample

ImageFile.LOAD_TRUNCATED_IMAGES = True

# 创建 FastAPI 应用
app = FastAPI(
    title="Simple CNN Classifier API",
    description="猫狗分类 CNN 模型的推理 API",
    version="1.0.0"
)

# 全局变量
model = None
class_names = ["cat", "dog"]  # 根据实际类别调整
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 模型路径
MODEL_PATH = os.environ.get("MODEL_PATH", "./logs/dog_vs_cat.pth")


def load_model():
    """加载训练好的模型"""
    global model

    # 初始化网络结构
    model = NetExample(in_channels=CHANNELS, out_classes=NUM_CLASSES)

    # 加载模型权重
    if os.path.exists(MODEL_PATH):
        state_dict = torch.load(MODEL_PATH, map_location=device)
        model.load_state_dict(state_dict)
        print(f"模型已从 {MODEL_PATH} 加载")
    else:
        print(f"警告: 未找到模型文件 {MODEL_PATH}，使用随机初始化权重")

    model.to(device)
    model.eval()


@app.on_event("startup")
async def startup_event():
    """应用启动时加载模型"""
    load_model()


@app.get("/")
async def root():
    """根路径 - API 信息"""
    return {
        "message": "Simple CNN Classifier API",
        "version": "1.0.0",
        "model_loaded": model is not None,
        "device": str(device),
        "classes": class_names
    }


@app.get("/health")
async def health_check():
    """健康检查端点"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": str(device)
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    单张图片预测接口

    - **file**: 上传的图片文件 (JPEG, PNG)
    - 返回: 预测类别和置信度
    """
    if model is None:
        raise HTTPException(status_code=503, detail="模型未加载")

    # 验证文件类型
    allowed_types = ["image/jpeg", "image/png", "image/jpg"]
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型: {file.content_type}，请上传 JPEG 或 PNG 图片"
        )

    try:
        # 读取图片
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        # 预处理
        input_tensor = transform_test(image)
        input_tensor = input_tensor.unsqueeze(0).to(device)

        # 推理
        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        predicted_class = class_names[predicted.item()]
        confidence_score = confidence.item()

        # 获取所有类别的概率
        all_probs = probabilities[0].cpu().numpy()
        class_probabilities = {
            class_names[i]: float(all_probs[i])
            for i in range(len(class_names))
        }

        return {
            "filename": file.filename,
            "predicted_class": predicted_class,
            "confidence": round(confidence_score, 4),
            "class_probabilities": class_probabilities
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"预测失败: {str(e)}")


@app.post("/predict/batch")
async def predict_batch(files: List[UploadFile] = File(...)):
    """
    批量图片预测接口

    - **files**: 上传的多张图片文件
    - 返回: 每张图片的预测结果
    """
    if model is None:
        raise HTTPException(status_code=503, detail="模型未加载")

    results = []

    for file in files:
        # 验证文件类型
        allowed_types = ["image/jpeg", "image/png", "image/jpg"]
        if file.content_type not in allowed_types:
            results.append({
                "filename": file.filename,
                "error": f"不支持的文件类型: {file.content_type}"
            })
            continue

        try:
            # 读取图片
            contents = await file.read()
            image = Image.open(io.BytesIO(contents)).convert("RGB")

            # 预处理
            input_tensor = transform_test(image)
            input_tensor = input_tensor.unsqueeze(0).to(device)

            # 推理
            with torch.no_grad():
                outputs = model(input_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, 1)

            predicted_class = class_names[predicted.item()]
            confidence_score = confidence.item()

            results.append({
                "filename": file.filename,
                "predicted_class": predicted_class,
                "confidence": round(confidence_score, 4)
            })

        except Exception as e:
            results.append({
                "filename": file.filename,
                "error": str(e)
            })

    return {
        "batch_size": len(files),
        "results": results
    }


@app.get("/model/info")
async def model_info():
    """获取模型信息"""
    if model is None:
        raise HTTPException(status_code=503, detail="模型未加载")

    # 计算模型参数数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "model_type": model.__class__.__name__,
        "num_classes": NUM_CLASSES,
        "input_channels": CHANNELS,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "device": str(device),
        "classes": class_names
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
