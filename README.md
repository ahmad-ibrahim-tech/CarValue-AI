
# CarValue AI
### Used Car Price Prediction System for Pakistan

## 1. Introduction

CarValue AI is a machine learning project that predicts the estimated prices of used cars in Pakistan.

The system uses car information such as manufacturer, model, manufacturing year, engine capacity, mileage, assembly, registration city, and transmission to estimate a car's price.

A Streamlit web application allows users to enter car details and receive an estimated price.

## 2. Objectives

- Collect and analyze a Pakistani used-car dataset.
- Clean and preprocess the dataset using Pandas.
- Perform Exploratory Data Analysis (EDA).
- Visualize patterns and relationships in car prices.
- Train a machine learning regression model.
- Optimize model parameters using GridSearchCV.
- Evaluate model performance.
- Develop a user-friendly prediction website.

## 3. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib
- Git and GitHub

## 4. Dataset

Dataset: Extended Text Regression - Used Car Pakistan

Source:
https://huggingface.co/datasets/multabench/extended-text-reg-used-car-pakistan

The dataset contains information about Pakistani used cars.

Original dataset records: 72,655

Records after removing duplicates: 71,148

Target variable: Price

Features include:
- Make
- Model
- Version
- Make Year
- Engine Capacity (CC)
- Assembly
- Mileage
- Registered City
- Transmission

## 5. Data Cleaning and Preprocessing

The dataset was loaded and inspected using Pandas.

The following preprocessing steps were performed:

- Checked missing values.
- Identified and removed duplicate records.
- Separated numerical and categorical features.
- Handled missing numerical values using median imputation.
- Handled missing categorical values using most frequent imputation.
- Applied One-Hot Encoding to categorical features.

## 6. Exploratory Data Analysis

Five visualizations were generated:

1. Price Distribution
2. Average Price by Manufacturer
3. Average Price by Manufacturing Year
4. Average Price by Transmission
5. Mileage vs Price

All graphs are saved in the screenshots folder.

## 7. Machine Learning Model

Algorithm: Random Forest Regressor

The project uses a Scikit-learn Pipeline containing:

- Data preprocessing
- Numerical and categorical transformations
- Random Forest Regression

The dataset was divided into:

- 80% Training Data
- 20% Testing Data

GridSearchCV with 3-fold cross-validation was used for hyperparameter tuning.

Best Parameters:

- Number of Estimators: 50
- Maximum Depth: 20

The trained model was saved using Joblib.

## 8. Model Evaluation

The model was evaluated using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and R² Score.

Results:

- MAE: Rs. 214,574.55
- RMSE: Rs. 727,032.66
- R² Score: 0.9604
- R² Percentage: 96.04%

## 9. Web Application

The project includes a Streamlit web application.

Users can enter:

- Manufacturer
- Car Model
- Version
- Manufacturing Year
- Engine Capacity
- Mileage
- Assembly
- Registered City
- Transmission

After clicking the Predict Car Price button, the application displays the estimated car price in Pakistani Rupees.

## 10. Project Structure

```text
PROJECT P4AI 2/
│
├── data/
│   ├── used_cars.csv
│   └── cleaned_cars.csv
│
├── models/
│   └── car_price_model.pkl
│
├── screenshots/
│   ├── price_distribution.png
│   ├── manufacturer_average_price.png
│   ├── price_by_year.png
│   ├── price_by_transmission.png
│   └── mileage_vs_price.png
│
├── dataset.py
├── inspect_data.py
├── train.py
├── app.py
├── requirements.txt
└── README.md
```

## 11. How to Run the Project

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

The application will open in a web browser.

## 12. Conclusion

CarValue AI demonstrates how machine learning can be used to estimate used-car prices in Pakistan.

The project combines data collection, cleaning, visualization, preprocessing, model training, evaluation, and web application development into one complete system.

The model provides estimated prices based on the information supplied by the user.

---

**Project:** CarValue AI  
**Course:** Programming for AI  
**Language:** Python
```
