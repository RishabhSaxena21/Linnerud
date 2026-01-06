import pandas as pd
import numpy as np
from sklearn.datasets import load_linnerud
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# 1. Load Data
linnerud_data = load_linnerud()
x = linnerud_data.data
y = linnerud_data.target

# 2. Split Data
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state= 42)

# 3. Create a Pipeline for preprocessing and modeling
# The pipeline will first scale the data and then apply Linear Regression
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('regressor', LinearRegression())
])

# 4. Fit the pipeline to the training data
pipeline.fit(x_train, y_train)

# 5. Make predictions on the test data using the fitted pipeline
y_pred = pipeline.predict(x_test)

# 6. Evaluate the model
print(f'The mean_squared_error of model (with pipeline) :', mean_squared_error(y_test, y_pred))
print(f'The r2_score of model (with pipeline) :', r2_score(y_test, y_pred))

# 7. Save the trained pipeline model
joblib.dump(pipeline, 'linnerud_pipeline_model.pkl')
print('Trained and Saved pipeline model Successfully!')