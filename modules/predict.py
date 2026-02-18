import logging
import os
import pandas as pd
import dill
import json
from glob import glob


def load_model(path):
    """Load the latest trained model"""
    logging.info(f'Looking for models in: {path}/data/models/')
    model_files = glob(f'{path}/data/models/*.pkl')
    logging.info(f'Found files: {model_files}')

    if not model_files:
        raise FileNotFoundError("No trained models found")

    latest_model = max(model_files, key=os.path.getctime)

    with open(latest_model, 'rb') as file:
        model = dill.load(file)

    logging.info(f'Model loaded: {latest_model}')
    return model


def load_test_data(path):
    """Load all test data"""
    test_files = glob(f'{path}/data/test/*.json')

    dfs = []
    for file in test_files:
        with open(file) as f:
            data = json.load(f)
        df = pd.DataFrame([data])
        dfs.append(df)

    test_data = pd.concat(dfs, ignore_index=True)
    logging.info(f'Loaded {len(test_data)} test records')
    return test_data


def make_predictions(model, test_data):
    """Make predictions"""
    predictions = model.predict(test_data)
    return predictions


def save_predictions(test_data, predictions, path):
    """Save predictions to csv"""
    results = test_data.copy()
    results['prediction'] = predictions

    os.makedirs(f'{path}/data/predictions', exist_ok=True)

    output_file = f'{path}/data/predictions/predictions.csv'
    results.to_csv(output_file, index=False)

    logging.info(f'Predictions saved to {output_file}')


def predict():
    path = os.environ.get('PROJECT_PATH', '.')

    model = load_model(path)
    test_data = load_test_data(path)
    predictions = make_predictions(model, test_data)
    save_predictions(test_data, predictions, path)

    logging.info('Done!')


if __name__ == '__main__':
    predict()