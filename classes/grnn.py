import pandas as pd
import numpy as np


class GRNN:
    def __init__(self, df: pd.DataFrame, sigma: float=0.5):
        """
        DataFrame info:
            1. Must contain target column named "target"
            2. All other columns are considered features
        """
        assert "target" in df.columns, "No target column named 'target' found!"
        assert len(df.columns) > 1, "Not enough feature columns in dataframe!"

        df = df.copy()
        self.target = df.pop("target").values
        self.features = df

        check = [df[f'{col}'].dtype in ("float64", "int64") for col in df.columns]
        assert all(check), "All feature columns must be type 'float64' or 'int64'!"
        
        self.num_features = len(self.features.columns)

        self.input_layer = InputLayer(self.num_features)
        self.pattern_layer = PatternLayer(self.features, sigma=sigma)
        self.summation_num_layer = SummationNumeratorLayer(self.target)
        self.summation_denom_layer = SummationDenominatorLayer()
        self.division_layer = DivisionLayer()
    
    def __call__(self, features: np.ndarray) -> str:
        pattern_out = self.pattern_layer(self.input_layer(features))
        sum_num = self.summation_num_layer(pattern_out)
        sum_denom = self.summation_denom_layer(pattern_out)
        division_out = self.division_layer(sum_num, sum_denom)

        return division_out

class InputLayer:
    def __init__(self, num_features: int):
        self.num_features = num_features
    
    def __call__(self, features):
        assert len(features) == self.num_features, f"Number of training features != {self.num_features}"
        return features


class PatternLayer:
    def __init__(self, df, sigma):
        self.num_features = len(df.columns)
        self.num_samples = len(df)

        self.sigma_square = sigma**2

        self.weights = []
        for i in range(self.num_samples):
            self.weights.append(df.iloc[i].values)
        
        self.weights = np.array(self.weights)
    
    def __call__(self, features: np.ndarray):
        shape = (self.num_features,)
        assert features.shape == shape, f"Feature array must be of shape {shape}!"

        outs = []
        for i in range(len(self.weights)):
            euclidean_distance = np.sum((self.weights[i]-features)**2)
            outs.append(np.exp(-euclidean_distance/self.sigma_square))

        return np.array([outs]).T


class SummationNumeratorLayer:
    def __init__(self, target_values: np.ndarray):
        self.target_values = target_values

    def __call__(self, pattern_outputs: np.ndarray) -> float:
        return np.dot(pattern_outputs.T, self.target_values)


class SummationDenominatorLayer:
    def __init__(self):
        pass
    
    def __call__(self, pattern_outputs: np.ndarray) -> float:
        return np.sum(pattern_outputs)


class DivisionLayer:
    def __init__(self, epsilon=1e-10):
        self.epsilon = epsilon
    
    def __call__(self, numerator: float, denominator: float) -> float:
        if denominator < self.epsilon:
            return [0.0]
        return numerator / denominator
