import argparse

import pandas as pd
import torch

from utils_hyperparameter_tuning import hyper_tune_main

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
PIN_MEMORY = (DEVICE == "cuda")
USE_AMP = False  # (DEVICE == "cuda")


# TODO type hints, readme, fler optimizer i hpt

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--optuna_path',
                        default="sqlite:////Users/hampusgustavsson/Projects/image2biomass/optuna/db.sqlite3")
    parser.add_argument('--model_directory',
                        default='/Users/hampusgustavsson/Projects/image2biomass/models')
    parser.add_argument('--data_path',
                        default="/Users/hampusgustavsson/Projects/image2biomass/csiro-biomass/train.csv")
    parser.add_argument('--image_directory',
                        default="/Users/hampusgustavsson/Projects/image2biomass/csiro-biomass")
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()

    df = pd.read_csv(args.data_path, index_col=0)
    num_workers = 2  # os.cpu_count()

    optuna_path = args.optuna_path
    model_directory = args.model_directory
    image_directory = args.image_directory

    hyper_tune_main(optuna_path=optuna_path,
                    model_directory=model_directory,
                    image_directory=image_directory,
                    df=df,
                    pin_memory=PIN_MEMORY,
                    num_workers=num_workers,
                    use_amp=USE_AMP,
                    device=DEVICE)
