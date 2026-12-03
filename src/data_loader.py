import pandas as pd
import numpy as np
from pathlib import Path

# Get project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset location
DATA_PATH = PROJECT_ROOT / "dataset" / "housing_data.csv"


def load_housing_data():

    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded successfully!")

    return df