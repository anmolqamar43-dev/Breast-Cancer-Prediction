from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import joblib
import pandas as pd

app = FastAPI(title="Breast Cancer Prediction")

model = joblib.load("model.pkl")

app.mount("/static", StaticFiles(directory="static"), name="static")

templates = Jinja2Templates(directory="templates")

# Get feature names from dataset
df = pd.read_csv("breast_cancer_dataset.csv")
feature_names = list(df.drop("target", axis=1).columns)


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "request": request,
            "features": feature_names,
            "prediction": None,
        },
    )


@app.post("/", response_class=HTMLResponse)
async def predict(request: Request):

    form = await request.form()

    values = []

    for feature in feature_names:
        values.append(float(form[feature]))

    prediction = model.predict([values])[0]

    result = "Benign" if prediction == 1 else "Malignant"

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "features": feature_names,
            "prediction": result
        }
    )
@app.get("/")
async def home():
    return {"message": "API is working"}
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)