# SyriaTel Customer Churn Prediction

## Predicting Subscriber Attrition to Drive Retention Strategies



## Project Overview
This project develops a machine learning solution to predict customer churn for SyriaTel, a telecommunications provider. By identifying customers at high risk of leaving, the business can take proactive, data-driven actions to improve retention and reduce revenue loss.

## Business Problem
SyriaTel is experiencing customer churn — customers discontinuing their service. By identifying patterns in customer behavior and account characteristics, the company can target retention efforts effectively.

## Projective Objectives
- Predict which customers are likely to churn
- Identify key drivers of churn behavior
- Enable data-driven customer retention strategies


## Data Source
The dataset contains 3,333 customer records with 21 features including:
- Key Features: Usage minutes (Day/Evening/Night/International), Customer Service calls, Plan types, and Account charges.
- Target Variable: churn (True/False).
- Class Imbalance: Only ~14.5% of the data represents churned customers, requiring specialized handling during modeling.


## Methodology

### Preprocessing Pipeline

```python
preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numeric_features),
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
])
```

### Feature Engineering

Additional features created to improve model performance:

| Feature | Description |
|---------|-------------|
| `total_minutes` | Sum of day, evening, and night minutes |
| `total_charge` | Sum of all call charges |
| `calls_per_minute` | Customer service calls per minute (smoothed) |
| `many_service_calls` | Binary flag for 3+ service calls |

### Models Evaluated

1. **Logistic Regression** (baseline)
2. **Decision Tree**
3. **Random Forest**
4. **Gradient Boosting**
5. **Dummy Classifier** (benchmark)

## Hyperparameter Tuning

GridSearchCV with 5-fold cross-validation, optimized for F1-score.


##  Results

### Model Performance Comparison

| Model | Recall | F1-Score | ROC-AUC |
|-------|--------|----------|---------|
| Random Forest | 0.7010 | 0.7907 | 0.8767 |
| Gradient Boosting | 0.7113 | 0.7709 | 0.8885 |
| Decision Tree | 0.6495 | 0.6667 | 0.7993 |
| Logistic Regression | 0.2371 | 0.3286 | 0.8171 |
| Baseline (Dummy) | 0.0000 | 0.0000 | 0.5000 |

### Tuned Model Performance

After hyperparameter tuning, the Random Forest model achieved:

| Metric | Value |
|--------|-------|
| Recall | 0.6804 |
| F1-Score | 0.7765 |
| ROC-AUC | 0.8835 |

### Best Parameters (Tuned Random Forest)

```python
{
    'classifier__max_depth': None,
    'classifier__n_estimators': 200
}
```

###  Confusion Matrix Analysis
- The tuned model demonstrates:
- High precision for churn detection (~0.90)
- Good balance between precision and recall
- Improved identification of at-risk customers compared to baseline


##  Key Findings

### 1. Customer Service Interactions
- Higher number of service calls strongly correlates with churn
- Customers with **3+ calls** are significantly more likely to leave

### 2. Usage Patterns
- High day minutes (and corresponding charges) indicate potential dissatisfaction
- Usage intensity alone isn't the full story

### 3. Plan Features
- **International plan** subscribers show higher churn rates
- **Voicemail plan** subscribers tend to stay longer


### Model Perforamance Insights
- Ensemble methods (Random Forest, Gradient Boosting) significantly outperform simpler models
- F1-score is the most appropriate metric given class imbalance
- Recall of ~68% means we can identify about 2 out of 3 potential churners
- Precision of ~90% ensures retention efforts focus on genuinely at-risk customers


## Business Recommendations

### Immediate Actions

| Action | Target |
|--------|--------|
| Flag 3+ service calls | Retention follow-up |
| Prioritize high day-minute users | Plan optimization |
| Offer voicemail plans | At-risk customers |
| Deploy weekly risk scoring | Monitoring system |

### Strategic Initiatives

- **Customer Service:** Investigate repeat call root causes; implement callback systems
- **Plan Optimization:** Recommend better-suited plans; offer loyalty discounts
- **Early Warning:** Integrate predictions with CRM; automate retention campaigns



## Repository Structure
├── data/
│ ├── raw/  
│ └── processed/ 
├── notebooks/
│ └── syriatel_churn.ipynb # Main analysis notebook
├── src/
│ ├── preprocessing.py # Data preprocessing pipeline
│ └── model_utils.py # Reusable evaluation functions
├── visualizations/ # Generated plots and figures
├── models/ # Saved model files
├── requirements.txt
├── .gitignore
└── README.md

# Requirements
pip install -r requirements.txt
### Main Libraries
pandas
numpy
matplotlib
seaborn
scikit-learn
jupyter

#  Installation and Usage

 1. **Clone the repository:**
   ```bash
   git clone https://github.com/angiew63/syriatel-churn-prediction.git
   cd syriatel-churn-prediction
  ```

 2. **Install Requirements**
   ``` bash
    pip install -r requirements.txt
<<<<<<< HEAD
   
=======
   ```
>>>>>>> ca1e2a5 (docs: update project overview and setup instructions)
 3. **Run notebook**
    Open notebooks/syriatel_churn.ipynb in Jupyter or VS Code to view the full workflow.
    Execute cells to reproduce the analysis


# Limitations
- No time-based features → cannot predict when churn will occur
- Model performance may degrade over time → requires retraining
- Class imbalance handled, but still impacts minority class prediction


## Author
Angela Mutiga

## License
MIT
EOF
