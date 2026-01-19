from torchvision import models as tvm
import torch.nn as nn
import timm


def get_head(head_type, in_features, output_dim, hidden_dim, dropout_p):
    if head_type == 'baseline':
        return nn.Sequential(nn.Linear(in_features, output_dim),
                             #nn.ReLU(),
                             )
    elif head_type == 'mlp':
        return nn.Sequential(nn.Linear(in_features, hidden_dim),
                             nn.ReLU(),
                             nn.Dropout(dropout_p),
                             nn.Linear(hidden_dim, output_dim),
                             #nn.ReLU(),
                             )
    elif head_type == 'mlp_norm':
        return nn.Sequential(nn.Linear(in_features, hidden_dim),
                             nn.LayerNorm(hidden_dim),  # better than BatchNorm for small batches
                             nn.ReLU(),
                             nn.Dropout(dropout_p),
                             nn.Linear(hidden_dim, output_dim),
                             #nn.ReLU(),
                             )


def get_model(model_name: str, output_dim: int, head_type, hidden_dim, dropout_p):
    provider, name = model_name.split(":", 1)
    if model_name in ('timm:vit_large_patch14_dinov2',):
        model = timm.create_model(name, pretrained=True)
        in_features = model.num_features
        head = get_head(head_type, in_features, output_dim, hidden_dim, dropout_p)
        model.head = head

    if provider == "timm":
        model = timm.create_model(name, pretrained=True)

        clf = model.get_classifier() if hasattr(model, "get_classifier") else None

        in_features = None
        if isinstance(clf, nn.Linear):
            in_features = clf.in_features
        elif isinstance(clf, nn.Sequential):
            for m in reversed(clf):
                if hasattr(m, "in_features"):
                    in_features = m.in_features
                    break
        elif clf is not None and hasattr(clf, "fc") and isinstance(clf.fc, nn.Linear):
            in_features = clf.fc.in_features

        if in_features is None and hasattr(model, "num_features"):
            in_features = model.num_features
        if in_features is None:
            raise RuntimeError(f"Could not infer in_features for timm model '{name}'")

        head = get_head(head_type, in_features, output_dim, hidden_dim, dropout_p)

        attached = False

        # Case A: RegNet-style ClassifierHead with .fc
        if clf is not None and hasattr(model, "head") and hasattr(model.head, "fc") and clf is model.head.fc:
            model.head.fc = head
            attached = True

        # Case B: classifier is a top-level Linear or Sequential
        if not attached and isinstance(clf, nn.Linear):
            if hasattr(model, "classifier") and clf is model.classifier:
                model.classifier = head
                attached = True
            elif hasattr(model, "fc") and clf is model.fc:
                model.fc = head
                attached = True
            elif hasattr(model, "head") and clf is model.head:
                model.head = head
                attached = True

        if not attached and isinstance(clf, nn.Sequential):
            if hasattr(model, "classifier") and clf is model.classifier:
                model.classifier = head
                attached = True
            elif hasattr(model, "head") and clf is model.head:
                model.head = head
                attached = True

        # Final generic fallback
        if not attached:
            if hasattr(model, "classifier"):
                model.classifier = head
            elif hasattr(model, "head"):
                model.head = head
            else:
                model.fc = head

    elif provider == "tv":
        if name in ("efficientnet_b0", "efficientnet_b3"):
            if name == "efficientnet_b0":
                model = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1)
            else:
                model = tvm.efficientnet_b3(weights=tvm.EfficientNet_B3_Weights.IMAGENET1K_V1)

            in_features = model.classifier[1].in_features
            model.classifier[1] = get_head(head_type, in_features, output_dim, hidden_dim, dropout_p)

        elif name == "resnet50":
            model = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V1)
            in_features = model.fc.in_features
            model.fc = get_head(head_type, in_features, output_dim, hidden_dim, dropout_p)

        elif name in ("convnext_tiny", "convnext_small"):
            if name == "convnext_small":
                model = tvm.convnext_small(weights=tvm.ConvNeXt_Small_Weights.IMAGENET1K_V1)
            else:
                model = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)

            in_features = model.classifier[2].in_features
            model.classifier[2] = get_head(head_type, in_features, output_dim, hidden_dim, dropout_p)
        else:
            raise ValueError(f"Unsupported torchvision model: {name}")

    else:
        raise ValueError(f"Unknown provider: {provider}")

    return model, model.default_cfg
