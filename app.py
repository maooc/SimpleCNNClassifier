import os
import io
import json
from typing import Optional

import torch
import torchvision.transforms as transforms
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image

from net import Net, NetExample
from config import NUM_CLASSES, CHANNELS, mean_norm, std_norm

app = FastAPI(
    title="SimpleCNN Classifier API",
    description="猫狗分类器推理 API",
    version="1.0.0"
)

model = None
device = None
transform = None
class_names = ["cat", "dog"]
model_info = {}


def load_model():
    global model, device, transform, model_info

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logs_dir = './logs'
    model_path = os.path.join(logs_dir, 'dog_vs_cat.pth')
    info_path = os.path.join(logs_dir, 'model_info.json')

    if os.path.exists(info_path):
        with open(info_path, 'r') as f:
            model_info = json.load(f)
        model_type = model_info.get('model_type', 'Net')
    else:
        model_type = 'NetExample'

    if os.path.exists(model_path):
        if model_type == 'NetExample':
            model = NetExample(in_channels=CHANNELS, out_classes=NUM_CLASSES)
        else:
            model = Net(in_channels=CHANNELS, out_features=NUM_CLASSES)
        
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
        print(f"成功加载模型: {model_type}")
    else:
        print("警告: 未找到训练好的模型，使用未训练的 NetExample")
        model = NetExample(in_channels=CHANNELS, out_classes=NUM_CLASSES)
        model_info = {'model_type': 'NetExample', 'status': 'untrained'}

    model = model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean_norm, std=std_norm),
    ])


@app.on_event("startup")
async def startup_event():
    load_model()


@app.get("/")
async def root():
    return {
        "message": "SimpleCNN Classifier API 正在运行",
        "status": "ok",
        "model_info": model_info
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "device": str(device),
        "model_loaded": model is not None
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="请上传图片文件")

    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        input_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(input_tensor)
            probabilities = torch.nn.functional.softmax(output, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][predicted_class].item()

        return JSONResponse(content={
            "filename": file.filename,
            "predicted_class": class_names[predicted_class],
            "class_index": predicted_class,
            "confidence": round(confidence, 4),
            "probabilities": {
                class_names[0]: round(probabilities[0][0].item(), 4),
                class_names[1]: round(probabilities[0][1].item(), 4)
            }
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"预测失败: {str(e)}")


@app.post("/predict/batch")
async def predict_batch(files: list[UploadFile] = File(...)):
    results = []
    for file in files:
        if not file.content_type.startswith("image/"):
            results.append({
                "filename": file.filename,
                "error": "非图片文件"
            })
            continue

        try:
            image_bytes = await file.read()
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

            input_tensor = transform(image).unsqueeze(0).to(device)

            with torch.no_grad():
                output = model(input_tensor)
                probabilities = torch.nn.functional.softmax(output, dim=1)
                predicted_class = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0][predicted_class].item()

            results.append({
                "filename": file.filename,
                "predicted_class": class_names[predicted_class],
                "class_index": predicted_class,
                "confidence": round(confidence, 4)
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
