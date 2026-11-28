"""Model construction and checkpoints.

New checkpoints store everything needed to rebuild the network:
    {"arch", "encoder", "num_classes", "classes", "edge_head", "state_dict", "meta"}
edge_head (E5/E6): the building model has a second output channel for roof outlines.
Old checkpoints from the hackathon (inria_unet.pt, uavid_unet.pt) only store
{"state_dict", "encoder", ...}; they are U-Nets, and are loaded as such.
"""
import torch


def out_channels(num_classes: int, edge_head: bool = False) -> int:
    return num_classes + (1 if edge_head else 0)


def build_model(arch: str, encoder: str, num_classes: int, pretrained: bool = True, edge_head: bool = False):
    import segmentation_models_pytorch as smp
    weights = "imagenet" if pretrained else None
    num_classes = out_channels(num_classes, edge_head)
    if arch == "unet":
        return smp.Unet(encoder_name=encoder, encoder_weights=weights, in_channels=3, classes=num_classes)
    if arch == "segformer":
        return smp.Segformer(encoder_name=encoder, encoder_weights=weights, in_channels=3, classes=num_classes)
    if arch == "upernet":
        return smp.UPerNet(encoder_name=encoder, encoder_weights=weights, in_channels=3, classes=num_classes)
    raise ValueError(f"unknown arch {arch}")


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def save_checkpoint(path, model, arch, encoder, num_classes, classes=None, meta=None, edge_head=False):
    torch.save({"arch": arch, "encoder": encoder, "num_classes": num_classes, "edge_head": edge_head,
                "classes": classes, "state_dict": model.state_dict(), "meta": meta or {}}, path)


def load_model(path, device="cpu"):
    """-> (model in eval mode on device, info dict with arch / encoder / num_classes / classes / meta)"""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "arch" in ck:
        info = {k: ck.get(k) for k in ("arch", "encoder", "num_classes", "classes", "meta")}
        info["edge_head"] = bool(ck.get("edge_head", False))
    else:  # hackathon checkpoint: U-Net; 8 classes if it lists them, else binary
        classes = ck.get("classes")
        info = {"arch": "unet", "encoder": ck.get("encoder", "resnet34"),
                "num_classes": len(classes) if classes else 1, "classes": classes,
                "meta": {k: v for k, v in ck.items() if k not in ("state_dict", "classes")}, "edge_head": False}
    model = build_model(info["arch"], info["encoder"], info["num_classes"], pretrained=False,
                        edge_head=info["edge_head"])
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), info
