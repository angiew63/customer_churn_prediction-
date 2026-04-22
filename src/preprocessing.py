"""
Data preprocessing pipeline
"""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Custom transformer for feature engineering.
    """
    def __init__(self):
        pass
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X = X.copy()
        
        # Only add new features if original columns exist
        if 'total day minutes' in X.columns:
            X['total_minutes'] = (
                X['total day minutes'] +
                X['total eve minutes'] +
                X['total night minutes']
            )
            
            X['total_charge'] = (
                X['total day charge'] +
                X['total eve charge'] +
                X['total night charge']
            )
            
            X['calls_per_minute'] = X['customer service calls'] / (X['total day minutes'] + 1)
            X['many_service_calls'] = (X['customer service calls'] > 3).astype(int)
        
        return X


def create_preprocessing_pipeline():
    """
    Create a preprocessing pipeline with scaling and encoding.
    """
    # Define columns (these must match your dataframe AFTER feature engineering)
    numeric_cols = [
        'account length', 'area code', 'number vmail messages',
        'total day minutes', 'total day calls', 'total day charge',
        'total eve minutes', 'total eve calls', 'total eve charge',
        'total night minutes', 'total night calls', 'total night charge',
        'total intl minutes', 'total intl calls', 'total intl charge',
        'customer service calls'
    ]
    
    # These columns will be one-hot encoded
    categorical_cols = ['international plan', 'voice mail plan']
    
    # Create preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_cols),
            ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_cols)
        ]
    )
    
    # Create full pipeline
    pipeline = Pipeline([
        ('feature_engineer', FeatureEngineer()),
        ('preprocessor', preprocessor)
    ])
    
    return pipeline