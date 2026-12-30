#!/usr/bin/env python3
"""
Generowanie wizualizacji XAI (Explainable AI) dla wytrenowanych modeli:
1. Grad-CAM (Gradient-weighted Class Activation Mapping) dla Custom CNN, ResNet18 i MobileNetV2
2. Saliency Maps (mapy gradientowe wrażliwości pikseli wejściowych) oraz analiza XAI przypadków False Positive
"""

import os
import json
from typing import Tuple
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image
import torch
import torch.nn.functional as F

from src.models import build_model
from src.dataset import get_eval_transforms


def compute_gradcam(model: torch.nn.Module, model_key: str, input_tensor: torch.Tensor) -> Tuple[np.ndarray, float]:
    """
    Oblicza mapę Grad-CAM (300x300) oraz prawdopodobieństwo P(Wada) dla podanego modelu i tensora (1, 3, 300, 300).
    """
    model.eval()
    activations = []
    gradients = []

    # Wybór docelowej warstwy konwolucyjnej dla każdej architektury
    if model_key == "cnn":
        target_layer = model.features[-1]  # Wyjście bloku cech (256, 18, 18)
    elif model_key == "resnet18":
        target_layer = model.layer4        # Wyjście layer4 (512, 10, 10)
    elif model_key == "mobilenet_v2":
        target_layer = model.features      # Wyjście features (1280, 10, 10)
    else:
        raise ValueError(f"Nieznany model: {model_key}")

    def forward_hook(module, inp, out):
        out.retain_grad()
        activations.append(out)

    h_f = target_layer.register_forward_hook(forward_hook)

    try:
        model.zero_grad()
        x = input_tensor.clone().detach().requires_grad_(True)
        logit = model(x)
        prob = float(torch.sigmoid(logit).item())

        # Propagacja wsteczna względem logitu klasy wadliwej (1)
        logit.backward()

        act = activations[0].detach()        # (1, C, H, W)
        grad = activations[0].grad.detach()  # (1, C, H, W)

        # Wagi istotności kanałów alpha_k = średnia przestrzenna gradientu
        weights = torch.mean(grad, dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = torch.sum(weights * act, dim=1, keepdim=True)   # (1, 1, H, W)
        cam = F.relu(cam)

        # Interpolacja dwuliniowa do rozmiaru obrazu 300x300
        cam = F.interpolate(cam, size=(300, 300), mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()

        # Normalizacja do [0, 1]
        if cam_np.max() - cam_np.min() > 1e-8:
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min())
        else:
            cam_np = np.zeros_like(cam_np)

        return cam_np, prob
    finally:
        h_f.remove()


def compute_saliency(model: torch.nn.Module, input_tensor: torch.Tensor) -> np.ndarray:
    """
    Oblicza gradientową mapę wrażliwości pikseli (Vanilla Saliency Map: max_c |d(logit)/d(x_c)|).
    """
    model.eval()
    model.zero_grad()
    x = input_tensor.clone().detach().requires_grad_(True)
    logit = model(x)
    logit.backward()

    grad = x.grad.detach().abs().squeeze(0)  # (3, 300, 300)
    saliency, _ = torch.max(grad, dim=0)     # (300, 300)
    sal_np = saliency.cpu().numpy()

    # Wygładzenie percentylowe dla czytelnej wizualizacji
    p99 = np.percentile(sal_np, 99.5)
    sal_np = np.clip(sal_np, 0, p99)
    if sal_np.max() > 1e-8:
        sal_np = sal_np / sal_np.max()
    return sal_np


def overlay_heatmap(img_pil: Image.Image, heatmap: np.ndarray, alpha: float = 0.45, cmap_name: str = "jet") -> np.ndarray:
    """Nakłada mapę cieplną [0, 1] na oryginalny obraz RGB."""
    img_np = np.array(img_pil.convert("RGB").resize((300, 300)), dtype=np.float32) / 255.0
    colormap = plt.get_cmap(cmap_name)
    colored_heat = colormap(heatmap)[:, :, :3]  # (300, 300, 3)
    blended = (1.0 - alpha) * img_np + alpha * colored_heat
    return np.clip(blended, 0.0, 1.0)


def main():
    device = torch.device("cpu")
    transform = get_eval_transforms()
    os.makedirs("reports/figures", exist_ok=True)

    # Załadowanie 3 wytrenowanych modeli
    models_cfg = [
        ("cnn", "models_weights/custom_cnn.pth", "Custom CNN"),
        ("resnet18", "models_weights/resnet18.pth", "ResNet18"),
        ("mobilenet_v2", "models_weights/mobilenet_v2.pth", "MobileNetV2"),
    ]
    loaded_models = {}
    for m_key, w_path, m_name in models_cfg:
        m = build_model(m_key, pretrained=False, device=device)
        m.load_state_dict(torch.load(w_path, map_location=device))
        m.eval()
        loaded_models[m_key] = (m, m_name)

    # Wczytanie próbek ze zbioru testowego
    with open("reports/test_split.json", "r", encoding="utf-8") as f:
        test_split = json.load(f)

    def_samples = [p for p, l in zip(test_split["test_filepaths"], test_split["test_labels"]) if l == 1][:3]
    ok_samples = [p for p, l in zip(test_split["test_filepaths"], test_split["test_labels"]) if l == 0][:2]
    fp_sample = "casting_data/ok_front/cast_ok_0_5965.jpeg"
    if not os.path.exists(fp_sample):
        fp_sample = ok_samples[0]

    # Rysunek 1: Porównanie Grad-CAM dla 3 modeli na 3 wadliwych odlewach
    fig, axes = plt.subplots(3, 4, figsize=(13, 9.2))
    fig.suptitle(
        "XAI: Porównanie map aktywacji Grad-CAM dla 3 architektur na wadliwych odlewach (def_front)",
        fontsize=13, fontweight="bold", y=0.98
    )

    for row, img_path in enumerate(def_samples):
        img_pil = Image.open(img_path).convert("RGB")
        inp = transform(img_pil).unsqueeze(0).to(device)
        fname = os.path.basename(img_path)

        # Kolumna 0: Oryginalny obraz
        axes[row, 0].imshow(img_pil)
        axes[row, 0].set_title(f"Oryginał (WADA #{row+1})\n{fname}", fontsize=9.5, fontweight="bold")
        axes[row, 0].axis("off")

        # Kolumny 1-3: Grad-CAM dla Custom CNN, ResNet18, MobileNetV2
        for col, (m_key, _, m_name) in enumerate(models_cfg, start=1):
            model, _ = loaded_models[m_key]
            cam_map, prob = compute_gradcam(model, m_key, inp)
            blended = overlay_heatmap(img_pil, cam_map, alpha=0.45, cmap_name="jet")
            axes[row, col].imshow(blended)
            axes[row, col].set_title(
                f"{m_name} Grad-CAM\nP(Wada) = {prob:.4f}",
                fontsize=9.5, fontweight="bold", color="#b91c1c"
            )
            axes[row, col].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_dir = "reports/figures"
    os.makedirs(out_dir, exist_ok=True)
    out1 = os.path.join(out_dir, "xai_gradcam_defects.png")
    fig.savefig(out1, dpi=200)
    plt.close(fig)
    print(f"Zapisano: {out1}")

    # Rysunek 2: Porównanie Grad-CAM i Saliency Map (TP vs TN vs FP)
    cases = [
        (def_samples[0], "Odlew WADLIWY (True Positive)", "#b91c1c"),
        (ok_samples[0], "Odlew POPRAWNY (True Negative)", "#15803d"),
        (fp_sample, "Fałszywy Alarm (False Positive)", "#d97706"),
    ]

    fig, axes = plt.subplots(3, 4, figsize=(13, 9.0))
    fig.suptitle(
        "XAI: Analiza porównawcza Grad-CAM oraz Saliency Map (TP vs TN vs False Positive)",
        fontsize=13, fontweight="bold", y=0.98
    )

    resnet_model, _ = loaded_models["resnet18"]
    mobilenet_model, _ = loaded_models["mobilenet_v2"]

    for row, (img_path, case_label, col_hex) in enumerate(cases):
        img_pil = Image.open(img_path).convert("RGB")
        inp = transform(img_pil).unsqueeze(0).to(device)
        fname = os.path.basename(img_path)

        cam_res, prob_res = compute_gradcam(resnet_model, "resnet18", inp)
        cam_mob, prob_mob = compute_gradcam(mobilenet_model, "mobilenet_v2", inp)
        sal_res = compute_saliency(resnet_model, inp)

        # Kol 0: Oryginał
        axes[row, 0].imshow(img_pil)
        axes[row, 0].set_title(f"{case_label}\n{fname}", fontsize=9.5, fontweight="bold", color=col_hex)
        axes[row, 0].axis("off")

        # Kol 1: ResNet18 Grad-CAM
        axes[row, 1].imshow(overlay_heatmap(img_pil, cam_res, alpha=0.45, cmap_name="jet"))
        axes[row, 1].set_title(f"ResNet18 Grad-CAM\nP(Wada) = {prob_res:.4f}", fontsize=9.5, fontweight="bold")
        axes[row, 1].axis("off")

        # Kol 2: MobileNetV2 Grad-CAM
        axes[row, 2].imshow(overlay_heatmap(img_pil, cam_mob, alpha=0.45, cmap_name="jet"))
        axes[row, 2].set_title(f"MobileNetV2 Grad-CAM\nP(Wada) = {prob_mob:.4f}", fontsize=9.5, fontweight="bold")
        axes[row, 2].axis("off")

        # Kol 3: Gradient Saliency Map
        axes[row, 3].imshow(sal_res, cmap="hot")
        axes[row, 3].set_title("Mapa wrażliwości pikseli\n(Gradient Saliency |∂z/∂x|)", fontsize=9.5, fontweight="bold")
        axes[row, 3].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out2 = os.path.join(out_dir, "xai_saliency_and_fp.png")
    fig.savefig(out2, dpi=200)
    plt.close(fig)
    print(f"Zapisano: {out2}")


if __name__ == "__main__":
    from typing import Tuple
    main()
