from fastapi import FastAPI
from pydantic import BaseModel
from typing import List , Literal
from fastapi import HTTPException
import logging , asyncio 
from typing import Any
from fastapi import Header
from fastapi.responses import JSONResponse
# import pandas as pd
# import joblib
from model_utils import predict as predict_real

logging.basicConfig(level=logging.INFO)

app = FastAPI()



@app.get("/health")
def health_check():
    return JSONResponse(content={"status": "ok"})
#input scheme
class PredictRequest(BaseModel):
    model: Literal["Random Forest", "SVM"]
    input: List[float]
class MultiPredictRequest(BaseModel):
    models: List[Literal["Random Forest", "SVM"]]
    input: List[float]

#Prediction logic 
def predict_with_random_forest(features):
    return predict_real("random_forest", features)

def predict_with_svm(features):
    return predict_real("svm", features) 

async def predict_model(model: str, features: List[float]) -> dict[str, Any]:
    model_key = "random_forest" if model == "Random Forest" else "svm"
    proba = predict_real(model_key, features)
    return {
    "model": model,
    "survived": proba >= 0.5,
    "probability": proba 
    }  

#API endpoint
@app.post("/predict")
def predict(request: PredictRequest):
    if request.model == "Random Forest":
        prediction = predict_with_random_forest(request.input)
    elif request.model == "SVM":
        prediction = predict_with_svm(request.input)
    else:
        raise HTTPException(status_code=400, detail="Invalid model selected.")
    logging.info(f"Received request - Model: {request.model}, Input: {request.input}")     
    return {
    "model": request.model,
    "survived": prediction >= 0.5,
    "probability": prediction }


@app.post("/predict-multi")
async def predict_multi(
    request: MultiPredictRequest,
    user_type: str = Header(default="anonymous")):
    if user_type != "logged_in":
        raise HTTPException(status_code=403, detail="Only logged-in users can use multi-model prediction.")
    
    logging.info(f"[MULTI] Requested models: {request.models}, Input: {request.input}")
    tasks = [predict_model(model, request.input) for model in request.models]
    results = await asyncio.gather(*tasks)
    summary = {
    "total_models": len(results),
    "successful": sum("prediction" in r for r in results),
    "failed": sum("error" in r for r in results)
}

    return {
    "metadata": {
        "input": request.input,
        "requested_models": request.models
    },
    "results": results,
    "summary": summary
}

@app.get("/")
def root():
    return {"message": "Welcome to the Multi-Model Prediction API"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=5000, reload=True)

