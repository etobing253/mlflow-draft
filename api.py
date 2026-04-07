from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from src.preprocess import cleaning_data_process
from pydantic import BaseModel
import pandas as pd
import mlflow
import io

# set tracking server uri for logging
mlflow.set_tracking_uri(uri="http://127.0.0.1:8080")

logged_model = 'runs:/7c345bd25c6545b48b49433dc2182f08/house_price_model_new'

# Load model as a PyFuncModel.
best_model = mlflow.pyfunc.load_model(logged_model)

# create FastAPI object
app = FastAPI()


# init base model to define the data type
class APIData(BaseModel):
    city: str
    bedrooms: float
    bathrooms: float
    sqft_living: int
    sqft_lot: int
    sqft_above: int
    sqft_basement: str
    floors: float
    waterfront: bool
    view: int
    condition: int
    yr_built: int
    yr_renovated: str


@app.get("/")
def root():
    return {
        "msg": "House Price Prediction API",
        "available_endpoints": [
            "/predict (single data point)",
            "/predict-csv (CSV file upload)"
        ],
        "status": "success"
    }


# Single data point prediction
@app.post("/predict")
def predict(data: APIData):
    # Convert input data to DataFrame
    df_data = pd.DataFrame([data.dict()])
 
    # using function preprocess data from previous section
    df_data = cleaning_data_process(data=df_data)
    
    # Predict the input data
    y_pred = best_model.predict(df_data)
    
    if y_pred[0] is None:
        return {
            "res": "Failed API",
            "house_price_prediction": None,
            "status_code": 500,
            "error_msg": "Prediction returned None."
        }
        
    return {
        "res": "Found API",
        "house_price_prediction": y_pred[0],
        "status_code": 200,
        "error_msg": ""
    }


# CSV file upload and prediction
@app.post("/predict-csv")
async def predict_csv(file: UploadFile = File(...)):
    # Check file type
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are supported")
    
    try:
        # Read the uploaded file
        contents = await file.read()
        
        # Convert to DataFrame
        df = pd.read_csv(io.BytesIO(contents))
        
        # Preprocess the data
        df_processed = cleaning_data_process(data=df)
        
        # do predict
        predictions = best_model.predict(df_processed)
        
        # store the result into dictionary
        result = {
            "total_predictions": len(predictions),
            "predictions": predictions.tolist(),
            "status_code": 200
        }
        
        # return into json response
        return JSONResponse(content = result)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing CSV: {str(e)}")
