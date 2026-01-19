import math
import copy
import os.path
import gc

import numpy as np
import torch
import optuna
import pandas as pd

from utils_dataloader import get_loaders, y_loss
from utils_scheduler import build_scheduler
from utils_optimizer import build_optimizer


def inner_train(model,
                device,
                epochs,
                patience,
                train_loader,
                val_loader,
                scheduler,
                scheduler_name,
                optimizer,
                criterion,
                target_w,
                use_amp):
    best_val = math.inf
    best_state = None
    epochs_no_improve = 0

    for epoch in range(epochs):
        # ---- train ----

        model.train()
        total_loss = 0.0
        n_seen = 0

        for batch in train_loader:
            imgs, ys, ws = batch
            imgs, ys, ws = imgs.to(device), ys.to(device), ws.to(device)

            bs = imgs.size(0)

            optimizer.zero_grad(set_to_none=True)

            if use_amp:
                with torch.autocast(device_type=device, dtype=torch.float16):
                    preds = model(imgs)
                    loss = y_loss(criterion, preds, ys, sample_w=ws, target_w=target_w)
            else:
                preds = model(imgs)
                loss = y_loss(criterion, preds, ys, sample_w=ws, target_w=target_w)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * bs
            n_seen += bs

        avg_train_loss = total_loss / max(1, n_seen)

        # ---- validation ----
        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for imgs, ys in val_loader:
                imgs, ys = imgs.to(device), ys.to(device)
                if use_amp:
                    with torch.autocast(device_type=device, dtype=torch.float16):
                        preds = model(imgs)
                        vloss = y_loss(criterion, preds, ys, sample_w=None, target_w=target_w)
                else:
                    preds = model(imgs)
                    vloss = y_loss(criterion, preds, ys, sample_w=None, target_w=target_w)

                val_loss_sum += vloss.item() * imgs.size(0)

        avg_val_loss = val_loss_sum / len(val_loader.dataset)

        print(f"Epoch {epoch + 1}/{epochs} | Train {avg_train_loss} | Val {avg_val_loss}")

        # ---- LR scheduler step ----
        if scheduler_name == 'plateau':
            scheduler.step(avg_val_loss)
        elif scheduler_name == 'none':
            pass
        else:
            scheduler.step()

        # ---- Early stopping bookkeeping ----
        if avg_val_loss < best_val:
            best_val = avg_val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch + 1}. Best Val: {best_val:.4f}")
                break
    model.load_state_dict(best_state)

    return best_val, model


def train_model(model,
                model_name,
                freeze,
                df,
                model_directory,
                image_directory,
                device,
                pin_memory,
                num_workers,
                y_cols,
                weight_col,
                weight_cols,
                class_weights,
                class_col,
                stratified_col,
                lr_bb,
                lr_head,
                weight_decay,
                step_size,
                gamma,
                cosine_tmax,
                criterion,
                plateau_factor,
                plateau_patience,
                scheduler_name,
                hue,
                batch_size,
                brightness,
                input_height,
                input_width,
                rotation_deg,
                saturation,
                contrast,
                mean,
                std,
                interpolation,
                epochs,
                patience,
                target_w,
                trial,
                use_amp):
    scores = []
    base_state = copy.deepcopy(model.state_dict())

    months = pd.to_datetime(df[stratified_col]).dt.month

    # Month frequencies
    month_counts = months.value_counts()

    most_common_months = month_counts.index.tolist()  # high → low
    least_common_months = month_counts.sort_values().index.tolist()  # low → high

    for i in range(5):
        print(f'{i = }')
        high_month = most_common_months[i]
        low_month = least_common_months[i]

        # Selected indices (i-th highest + i-th lowest)
        selected_mask = (months == high_month) | (months == low_month)
        selected_indices = df.index[selected_mask]
        # Remaining indices
        remaining_indices = df.index[~selected_mask]

        train_df = df.iloc[remaining_indices].reset_index(drop=True)
        val_df = df.iloc[selected_indices].reset_index(drop=True)

        train_loader, val_loader, val_transform = get_loaders(train_df,
                                                              val_df,
                                                              pin_memory=pin_memory,
                                                              num_workers=num_workers,
                                                              image_directory=image_directory,
                                                              batch_size=batch_size,
                                                              y_cols=y_cols,
                                                              weight_col=weight_col,
                                                              class_col=class_col,
                                                              weight_cols=weight_cols,
                                                              class_weights=class_weights,
                                                              input_height=input_height,
                                                              input_width=input_width,
                                                              rotation_deg=rotation_deg,
                                                              brightness=brightness,
                                                              contrast=contrast,
                                                              saturation=saturation,
                                                              hue=hue,
                                                              mean=mean,
                                                              std=std,
                                                              interpolation=interpolation)

        model.load_state_dict(base_state)
        model.to(device)

        optimizer = build_optimizer(model=model,
                                    model_name=model_name,
                                    freeze=freeze,
                                    lr_head=lr_head,
                                    lr_backbone=lr_bb,
                                    weight_decay=weight_decay)

        scheduler = build_scheduler(optimizer=optimizer,
                                    name=scheduler_name,
                                    step_size=step_size,
                                    gamma=gamma,
                                    cosine_tmax=cosine_tmax,
                                    plateau_factor=plateau_factor,
                                    plateau_patience=plateau_patience)

        best_val, model = inner_train(model=model,
                                      device=device,
                                      epochs=epochs,
                                      patience=patience,
                                      train_loader=train_loader,
                                      val_loader=val_loader,
                                      scheduler=scheduler,
                                      scheduler_name=scheduler_name,
                                      optimizer=optimizer,
                                      criterion=criterion,
                                      target_w=target_w,
                                      use_amp=use_amp)
        scores.append(best_val)
        torch.save(model.state_dict(), os.path.join(model_directory, f"temp_model_regression_{i}.pth"))

        del optimizer
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        elif device.startswith("cuda"):
            torch.cuda.empty_cache()
        trial.report(np.mean(scores), step=i)

        if trial.should_prune():
            raise optuna.TrialPruned()

    return np.mean(scores)  # , val_transform  # , model
