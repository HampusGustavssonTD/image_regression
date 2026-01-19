import gc
import shutil
import os

import torch
import torch.nn as nn
from torchvision.transforms import InterpolationMode
import optuna

from utils_model import get_model
from utils_train import train_model

WEIGHT_COLS = ['Ryegrass_Clover',
               'Ryegrass',
               'Phalaris_Clover',
               'Clover',
               'Fescue',
               'Lucerne',
               'Phalaris_BarleyGrass_SilverGrass_SpearGrass_Clover_Capeweed',
               'Fescue_CrumbWeed',
               'WhiteClover',
               'THE_REST']
FEATURE_WEIGH_COL = 'sample_weight'
FEATURE_NAME_COL = 'Species'
STRATIFIED_COL = 'Sampling_Date'


def suggest_data_and_model(trial, weight_cols, batch_range):
    params = {}
    class_weights = [trial.suggest_float(f"class_weight_{i}", 0.3, 2.0) for i in weight_cols]
    params["class_weights"] = class_weights

    params['lr_head'] = trial.suggest_float("lr_head", 1e-4, 1e-3, log=True)
    params['lr_bb'] = trial.suggest_float("lr_backbone", 1e-5, 3e-4, log=True)
    params['weight_decay'] = trial.suggest_float("weight_decay", 1e-5, 5e-4, log=True)

    params['batch_size'] = trial.suggest_int("batch_size", *batch_range)
    params["head_type"] = trial.suggest_categorical("head_type", ['baseline', 'mlp', 'mlp_norm'])

    if params['head_type'] in ("mlp", "mlp_norm"):
        params['hidden_dim'] = trial.suggest_categorical("hidden_dim", [128, 160, 192, 256, 320, 384, 512])
        params['dropout_p'] = trial.suggest_float("dropout_p", 0.0, 0.35)
    else:
        params['hidden_dim'] = None
        params['dropout_p'] = None
    # Cropping / scaling while preserving ~2:1

    # Geometry
    params["rotation_deg"] = trial.suggest_float("rotation_deg", 0.0, 3.0)

    # Photometric
    params["brightness"] = trial.suggest_float("brightness", 0.0, 0.2)
    params["contrast"] = trial.suggest_float("contrast", 0.0, 0.2)
    params["saturation"] = trial.suggest_float("saturation", 0.0, 0.2)
    params["hue"] = trial.suggest_float("hue", 0.0, 0.02)

    print(f'{params = }')

    return params


def tune_flow(criterion,
              epochs,
              patience,
              interpolation,
              mean,
              std,
              input_width,
              input_height,
              target_w,
              model_name,
              freeze,
              batch_range,
              y_cols,
              device,
              num_workers,
              df,
              model_directory,
              image_directory,
              pin_memory,
              use_amp,
              trial):
    params = suggest_data_and_model(trial, WEIGHT_COLS, batch_range=batch_range)

    print(f"Training {model_name} on {device}...")
    model, _ = get_model(model_name=model_name,
                         output_dim=len(y_cols),
                         head_type=params['head_type'],
                         hidden_dim=params['hidden_dim'],
                         dropout_p=params['dropout_p'])

    ret = train_model(model=model,
                      model_name=model_name,
                      df=df,
                      image_directory=image_directory,
                      device=device,
                      num_workers=num_workers,
                      pin_memory=pin_memory,
                      freeze=freeze,
                      model_directory=model_directory,
                      batch_size=params['batch_size'],
                      rotation_deg=params['rotation_deg'],
                      brightness=params['brightness'],
                      contrast=params['contrast'],
                      saturation=params['saturation'],
                      hue=params['hue'],
                      lr_head=params['lr_head'],
                      lr_bb=params['lr_bb'],
                      weight_decay=params['weight_decay'],
                      weight_col=FEATURE_WEIGH_COL,
                      weight_cols=WEIGHT_COLS,
                      class_weights=params['class_weights'],
                      class_col=FEATURE_NAME_COL,
                      stratified_col=STRATIFIED_COL,
                      y_cols=y_cols,
                      criterion=criterion,
                      interpolation=interpolation,
                      mean=mean,
                      std=std,
                      input_width=input_width,
                      input_height=input_height,
                      epochs=epochs,
                      patience=patience,
                      target_w=target_w,
                      use_amp=use_amp,
                      trial=trial)

    model.to("cpu")
    del model
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    # TODO
    # if trial.state == optuna.trial.TrialState.PRUNED:
    #    return ret

    try:
        if ret < trial.study.best_value:
            print('Saving model...')
            for i in range(5):
                src = os.path.join(model_directory, f"temp_model_regression_{i}.pth")
                dst = os.path.join(model_directory, f"model_regression_{i}.pth")
                shutil.copy(src=src, dst=dst)
    except Exception as e:
        print('Saving model because it is the first...')
        for i in range(5):
            src = os.path.join(model_directory, f"temp_model_regression_{i}.pth")
            dst = os.path.join(model_directory, f"model_regression_{i}.pth")
            shutil.copy(src=src, dst=dst)

    return ret


def hyper_tune_main(optuna_path,
                    model_directory,
                    image_directory,
                    df,
                    device,
                    num_workers,
                    pin_memory,
                    use_amp):
    criterion = nn.MSELoss(reduction="none")  # todo huber
    target_w = torch.tensor([1 / 3, 1 / 3, 1 / 3], dtype=torch.float32, device=device)
    y_cols = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g']  # , 'GDM_g', 'Dry_Total_g']

    # Model stale parameters
    freeze = 2
    model_name = "timm:convnext_base"  # args.model_name timm:vit_large_patch14_dinov2

    # Training stale parameters
    epochs = 60
    patience = 7
    batch_range = [4, 16]

    # Transformation stale parameters
    interpolation = InterpolationMode.BICUBIC
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    input_width = 288 * 2
    input_height = 288

    study = optuna.create_study(direction="minimize",
                                storage=optuna_path,
                                study_name=model_name + '3',
                                load_if_exists=True)

    # study.enqueue_trial({"scheduler_name": 'none', 'batch_size': 16})

    objective = lambda trial: tune_flow(criterion=criterion,
                                        epochs=epochs,
                                        patience=patience,
                                        target_w=target_w,
                                        interpolation=interpolation,
                                        mean=mean,
                                        std=std,
                                        input_width=input_width,
                                        input_height=input_height,
                                        model_name=model_name,
                                        freeze=freeze,
                                        batch_range=batch_range,
                                        y_cols=y_cols,
                                        df=df,
                                        device=device,
                                        num_workers=num_workers,
                                        pin_memory=pin_memory,
                                        model_directory=model_directory,
                                        image_directory=image_directory,
                                        use_amp=use_amp,
                                        trial=trial)

    study.optimize(objective,
                   n_trials=20,
                   gc_after_trial=True)

    trial = study.best_trial
    print(f"Best trial: Value {trial.value = }")
    print(f"Best trial: Params {trial.params = }")
