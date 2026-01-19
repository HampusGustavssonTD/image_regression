import torch


def build_optimizer(model: torch.nn.Module,
                    model_name,
                    freeze,
                    lr_head: float,
                    lr_backbone: float,
                    weight_decay: float,
                    betas=(0.9, 0.999)):
    """
    Create AdamW optimizer for tf_efficientnetv2_l_in21k with:
      - higher LR for head (regression head)
      - lower LR for backbone
      - no weight decay on norms and biases

    Args:
        model: timm model, e.g. timm.create_model('tf_efficientnetv2_l_in21k', pretrained=True)
        lr_head: learning rate for the head (new regression layers)
        lr_backbone: learning rate for the backbone (pretrained feature extractor)
        weight_decay: weight decay for 'decay' params (non-norm, non-bias)
        betas: AdamW betas

    Returns:
        torch.optim.Optimizer
    """

    # Get the classifier / head module (works for most timm models)
    print(f'{model_name = }')
    head = model.get_classifier()
    head_param_ids = set(id(p) for p in head.parameters())
    print(f'{head_param_ids = }')
    if model_name in ('timm:vit_large_patch14_dinov2',):
        head_param_ids = head_param_ids.union(set(id(p) for p in model.blocks[-1 * freeze].parameters()))
    elif model_name in ('timm:convnext_small', 'timm:convnext_base'):
        head_param_ids = head_param_ids.union(set(id(p) for p in model.stages[-1 * freeze].parameters()))
    print(f'{head_param_ids = }')

    backbone_decay_params = []
    backbone_no_decay_params = []
    head_decay_params = []
    head_no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        is_head = id(param) in head_param_ids

        # Heuristic: norms & biases -> no weight decay
        is_bias = name.endswith(".bias")
        is_norm_like = ("bn" in name.lower()
                        or "norm" in name.lower()
                        or "ln" in name.lower()
                        or "gn" in name.lower())
        no_decay = is_bias or is_norm_like or param.ndim == 1

        if is_head:
            # Head params
            if no_decay:
                head_no_decay_params.append(param)
            else:
                head_decay_params.append(param)
        else:
            # Backbone params
            if no_decay:
                backbone_no_decay_params.append(param)
            else:
                backbone_decay_params.append(param)

    param_groups = [
        # Backbone
        {
            "params": backbone_decay_params,
            "lr": lr_backbone,
            "weight_decay": weight_decay,
        },
        {
            "params": backbone_no_decay_params,
            "lr": lr_backbone,
            "weight_decay": 0.0,
        },
        # Head
        {
            "params": head_decay_params,
            "lr": lr_head,
            "weight_decay": weight_decay,
        },
        {
            "params": head_no_decay_params,
            "lr": lr_head,
            "weight_decay": 0.0,
        },
    ]

    optimizer = torch.optim.AdamW(param_groups, betas=betas)
    return optimizer
