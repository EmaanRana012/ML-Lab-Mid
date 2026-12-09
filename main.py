import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.linear_model import LinearRegression, LogisticRegression

df = pd.read_csv("salary_data.csv")
X = df[["YearsExperience"]]

lin = LinearRegression().fit(X, df["Salary"])

df["HighSalary"] = (df["Salary"] > df["Salary"].median()).astype(int)
log = LogisticRegression().fit(X, df["HighSalary"])

app = FastAPI()

class Item(BaseModel):
    years: float

@app.get("/")
def home():
    return {"status": "running"}

@app.post("/predict")
def predict(item: Item):
    x = pd.DataFrame({"YearsExperience": [item.years]})
    return {"salary": round(float(lin.predict(x)[0]), 2)}

@app.post("/predict_class")
def predict_class(item: Item):
    x = pd.DataFrame({"YearsExperience": [item.years]})
    return {
        "high_salary": bool(log.predict(x)[0]),
        "probability": round(float(log.predict_proba(x)[0][1]), 3),
    }
