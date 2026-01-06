# Building fast api with same model

from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import joblib

app = FastAPI(
    title = 'API FOR LINNERUD DATA',
    description = 'Build fast API from scratch for linnerud dataset'
)

model = joblib.load('linnerud_pipeline_model.pkl')

class InputFeatures(BaseModel):
  Chins : int
  Situps : int
  jumps : int

@app.get('/')
def home():
  return {'message' : "Api for Linnerud is running"}

@app.post('/predict')
def predict(features : InputFeatures):
  input_data = np.array([[features.Chins, features.Situps, features.jumps]])
  prediction = model.predict(input_data)
  return {
      'predicted_weight': prediction[0][0],
      'predicted_waist': prediction[0][1],
      'predicted_pulse': prediction[0][2]
  }