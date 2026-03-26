import torch
import torchvision.models as models

# Load pretrained model
model = models.mobilenet_v2(pretrained=True)
model.eval()

# -------------------------------
# 1. Quantization
# -------------------------------
quantized_model = torch.quantization.quantize_dynamic(
    model, {torch.nn.Linear}, dtype=torch.qint8
)

# Save quantized model
torch.save(quantized_model.state_dict(), "models/optimized.pth")

print("Quantization applied")


dummy_input = torch.randn(1, 3, 224, 224)

torch.onnx.export(
    model,                      # you can also use quantized_model
    dummy_input,
    "models/model.onnx"
)

print("ONNX model exported")