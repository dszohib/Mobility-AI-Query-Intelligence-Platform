from datasets import load_dataset
import pandas as pd

def load_mobility_dataset():

    ds = load_dataset("GD-ML/MobilityBench")

    split = list(ds.keys())[0]

    df = ds[split].to_pandas()

    return df