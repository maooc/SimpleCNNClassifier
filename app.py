from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import torch
import torch.nn.functional as F
from PIL import Image
import io
import os

from net import Net, NetExample
from config import transform_test, NUM_CLASSES, CHANNELS

app = FastAPI(title="CNN 猫狗分类器",
              description="基于 PyTorch 的猫狗分类 API 服务",
              version="1.0.0")

# 全局变量用于存储模型
model = None
classes = ['cat', 'dog']
class_to_idx = {'cat': 0, 'dog': 1}
idx_to_class = {0: 'cat', 1: 'dog'}

MODEL_PATH = './logs/dog_vs_cat.pth'

@app.on_event("startup")
async def load_model():
    """
    应用启动时加载模型
    """
    global model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 检查模型文件是否存在
    if os.path.exists(MODEL_PATH):
        # 加载模型 - 注意：训练使用 NetExample 模型（与 train.py 第 68 行一致）
        model = NetExample(in_channels=CHANNELS, out_classes=NUM_CLASSES)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.to(device)
        model.eval()
        print(f"模型已加载到设备: {device}")
        print(f"模型架构: NetExample (与训练脚本一致)")
    else:
        print(f"警告: 模型文件 {MODEL_PATH} 不存在，请先训练模型")
        print(f"提示: 运行 'python train.py' 或 'docker compose run --rm train' 进行训练")

@app.get("/")
async def root():
    """
    API 根路径，返回服务状态
    """
    return {
        "message": "CNN 猫狗分类 API 服务",
        "status": "运行中",
        "model_loaded": model is not None,
        "version": "1.0.0"
    }

@app.get("/health")
async def health_check():
    """
    健康检查接口
    """
    return {"status": "healthy", "model_loaded": model is not None}

@app.post("/predict", summary="图像分类预测")
async def predict(file: UploadFile = File(...)):
    """
    上传图像文件进行分类预测

    - **file**: 图像文件 (支持 JPG, PNG 格式)
    
    返回预测结果和置信度
    """
    global model
    
    if model is None:
        raise HTTPException(status_code=500, detail="模型未加载，请先训练模型并放置在 ./logs/dog_vs_cat.pth")
    
    # 检查文件类型
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="请上传图像文件")
    
    try:
        # 读取图像文件
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        
        # 图像预处理
        device = next(model.parameters()).device
        img_tensor = transform_test(image).unsqueeze(0).to(device)
        
        # 模型推理
        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        # 获取预测结果
        predicted_idx = predicted.item()
        predicted_class = idx_to_class.get(predicted_idx, "未知")
        confidence_score = confidence.item()
        
        # 构建结果
        result = {
            "filename": file.filename,
            "predicted_class": predicted_class,
            "confidence": round(confidence_score, 4),
            "probabilities": {
                idx_to_class[i]: round(probabilities[0][i].item(), 4)
                for i in range(len(classes))
            }
        }
        
        return JSONResponse(content=result)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"处理图像时出错: {str(e)}")

@app.post("/predict_batch", summary="批量图像分类预测")
async def predict_batch(files: list[UploadFile] = File(...)):
    """
    批量上传图像文件进行分类预测

    - **files**: 图像文件列表 (支持 JPG, PNG 格式)
    
    返回所有图像的预测结果和置信度
    """
    global model
    
    if model is None:
        raise HTTPException(status_code=500, detail="模型未加载，请先训练模型并放置在 ./logs/dog_vs_cat.pth")
    
    results = []
    
    for file in files:
        # 检查文件类型
        if not file.content_type.startswith('image/'):
            results.append({
                "filename": file.filename,
                "error": "无效的文件类型"
            })
            continue
        
        try:
            # 读取图像文件
            contents = await file.read()
            image = Image.open(io.BytesIO(contents)).convert('RGB')
            
            # 图像预处理
            device = next(model.parameters()).device
            img_tensor = transform_test(image).unsqueeze(0).to(device)
            
            # 模型推理
            with torch.no_grad():
                outputs = model(img_tensor)
                probabilities = F.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, 1)
            
            # 获取预测结果
            predicted_idx = predicted.item()
            predicted_class = idx_to_class.get(predicted_idx, "未知")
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
    
    return JSONResponse(content={"results": results})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)