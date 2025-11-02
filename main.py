from classes.grnn import GRNN
import pandas as pd
import numpy as np
from config import get_config


def get_accuracy(preds: list[int | float], gt: list[int | float]):
    preds = np.array(preds).astype('float64')
    gt = np.array(gt).astype('float64')

    correct = sum(preds == gt)
    print(preds, gt)
    print(preds==gt)
    print(correct)
    return correct / len(preds)


def get_mse(preds: list[int | float], gt: list[int | float]):
    preds = np.array(preds).astype('float64')
    gt = np.array(gt).astype('float64')
    return np.sum((preds-gt)**2)


def main(config):
    sigma = config['sigma']

    print("===== GRNN for regression (approximation of function y=x1+x2) =====")

    # Training data for testing purposes
    df = pd.DataFrame(
        data=[[1,2,3], [3,4,7], [5,6,11], [7,8,15], [9,10,19]],
        columns=['x', 'x2', 'target']
    )

    # ----- Initialize GRNN model (trained when initialized) -----
    grnn = GRNN(df, sigma)

    # ----- Validate model to see accuracy -----
    preds, gt = [], df.target.to_list()
    print("\n----- Validate model on training dataset -----")

    for i in range(len(df)):
        sample = np.array(df.iloc[i].drop('target').values)
        pred = grnn(sample)
        preds.append(pred[0])
        print(f"\t~ Sample - {sample}, Prediction - {pred}, True - {df.iloc[i].target}")
    print(f"Overall MSE: {round(get_mse(preds, gt), 4)}")

    # ----- Test model on unseen data -----
    test_df = pd.DataFrame(
        data=[[6,6,12], [2.5,4.5,7], [4,5,9], [3.7,8.3,12], [0,4.5,4.5]],
        columns=['x1','x2','target']
    )

    test_preds, gt = [], test_df.target.to_list()
    print("\n----- Test model on unseen data -----")

    for i in range(len(test_df)):
        sample = np.array(test_df.iloc[i].drop('target').values)
        pred = grnn(sample)
        test_preds.append(pred[0])
        print(f"\t~ Sample - {sample}, Prediction - {pred}, True - {test_df.iloc[i].target}")
    print(f"Overall MSE: {round(get_mse(test_preds, gt), 4)}")


if __name__ == "__main__":
    config = get_config()
    main(config)
