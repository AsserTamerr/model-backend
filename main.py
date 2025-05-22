from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

#input scheme
class PredictRequest(BaseModel):
    model: str
    input: list

#Prediction logic 
def predict_with_random_forest(features):
    return ["RF prediction for " + str(features)]

def predict_with_svm(features):
    return ["SVM prediction for " + str(features)]

#API endpoint
@app.post("/predict")
def predict(request: PredictRequest):
    if request.model == "Random Forest":
        prediction = predict_with_random_forest(request.input)
    elif request.model == "SVM":
        prediction = predict_with_svm(request.input)
    else:
        return {"error": "Invalid model selected."}
    
    return {"prediction": prediction}