from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, EmailStr
from typing import Dict
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils import resample

app = FastAPI(title="Purchase Prediction Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class LoginRequest(BaseModel):
    email: EmailStr
    password: str

class ForgotPasswordRequest(BaseModel):
    email: EmailStr

class PredictRequest(BaseModel):
    time_spent: float
    pages_viewed: int
    cart_value: float
    purchase_frequency: int

users_db: Dict[str, Dict[str, str]] = {
    "admin@example.com": {"password": "admin123", "name": "Admin User"},
    "saanvi@example.com": {"password": "saanvi123", "name": "Saanvi"}
}

best_model = None
scaler = None
time_bin_encoder = None
target_encoder = None
model_metrics = {}

feature_columns = [
    "Time_Spent",
    "Pages_Viewed",
    "Cart_Value",
    "Purchase_Frequency",
    "Average_Cart_Value",
    "Cart_Value_Log",
    "Time_Spent_Binned"
]

def train_model():
    global best_model, scaler, time_bin_encoder, target_encoder, model_metrics

    np.random.seed(42)
    n = 250

    time_spent = np.random.normal(12,5,n)
    pages_viewed = np.random.normal(8,3,n)
    cart_value = np.random.normal(2500,1200,n)
    purchase_frequency = np.random.normal(3,1.5,n)

    time_spent = np.clip(time_spent,1,30)
    pages_viewed = np.clip(pages_viewed,1,20)
    cart_value = np.clip(cart_value,100,10000)
    purchase_frequency = np.clip(purchase_frequency,0,10)

    purchase_score = (
        0.18*time_spent +
        0.12*pages_viewed +
        0.0005*cart_value +
        0.35*purchase_frequency
    )

    threshold = np.median(purchase_score)

    purchase_status = np.where(purchase_score > threshold,"Purchased","Not Purchased")

    data = pd.DataFrame({
        "Time_Spent":time_spent,
        "Pages_Viewed":pages_viewed,
        "Cart_Value":cart_value,
        "Purchase_Frequency":purchase_frequency,
        "Purchase_Status":purchase_status
    })

    data["Average_Cart_Value"] = data["Cart_Value"]/(data["Purchase_Frequency"]+1)
    data["Cart_Value_Log"] = np.log1p(data["Cart_Value"])

    bins=[0,5,15,np.inf]
    labels=["Low","Medium","High"]

    data["Time_Spent_Binned"]=pd.cut(
        data["Time_Spent"],
        bins=bins,
        labels=labels,
        right=False
    )

    time_bin_encoder = LabelEncoder()
    target_encoder = LabelEncoder()

    data["Time_Spent_Binned"]=time_bin_encoder.fit_transform(data["Time_Spent_Binned"])
    data["Purchase_Status"]=target_encoder.fit_transform(data["Purchase_Status"])

    x=data[feature_columns]
    y=data["Purchase_Status"]

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    x_train,x_test,y_train,y_test=train_test_split(
        x_scaled,y,test_size=0.2,random_state=42,stratify=y
    )

    rf = RandomForestClassifier()

    param_grid={
        "n_estimators":[50,100],
        "max_depth":[5,10,None]
    }

    grid=GridSearchCV(rf,param_grid,cv=5,n_jobs=-1)
    grid.fit(x_train,y_train)

    best_model=grid.best_estimator_

    y_pred=best_model.predict(x_test)

    acc=accuracy_score(y_test,y_pred)

    model_metrics={
        "accuracy":float(acc),
        "best_params":grid.best_params_
    }

@app.on_event("startup")
def startup_event():
    train_model()

@app.get("/")
def home():
    return {"message":"Purchase Prediction Backend Running"}

@app.post("/predict")
def predict(payload: PredictRequest):

    average_cart_value = payload.cart_value/(payload.purchase_frequency+1)
    cart_value_log=np.log1p(payload.cart_value)

    if payload.time_spent <5:
        time_bin="Low"
    elif payload.time_spent<15:
        time_bin="Medium"
    else:
        time_bin="High"

    time_bin_encoded=int(time_bin_encoder.transform([time_bin])[0])

    input_df=pd.DataFrame([{
        "Time_Spent":payload.time_spent,
        "Pages_Viewed":payload.pages_viewed,
        "Cart_Value":payload.cart_value,
        "Purchase_Frequency":payload.purchase_frequency,
        "Average_Cart_Value":average_cart_value,
        "Cart_Value_Log":cart_value_log,
        "Time_Spent_Binned":time_bin_encoded
    }])

    scaled=scaler.transform(input_df)

    prediction=best_model.predict(scaled)[0]
    probs=best_model.predict_proba(scaled)[0]

    label=target_encoder.inverse_transform([prediction])[0]

    return {
        "prediction":label,
        "confidence":float(max(probs))
    }

@app.get("/metrics")
def metrics():
    return model_metrics