from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR, ReduceLROnPlateau


def build_scheduler(optimizer,
                    name: str,
                    step_size,
                    gamma,
                    cosine_tmax,
                    plateau_factor,
                    plateau_patience
                    ):
    """
    Return a scheduler instance or None. For 'plateau', call scheduler.step(val_loss).
    For others, call scheduler.step() each epoch.
    """
    if name == "none": # todo ta bort
        return None
    if name == "step":
        return StepLR(optimizer, step_size=step_size, gamma=gamma)
    if name == "cosine":
        # T_max is in epochs; can also use epochs*steps_per_epoch for per-step cosine.
        return CosineAnnealingLR(optimizer, T_max=cosine_tmax)
    if name == "plateau":
        return ReduceLROnPlateau(optimizer, mode="min", factor=plateau_factor, patience=plateau_patience)
    raise ValueError(f"Unknown scheduler: {name}")

