import torch
import torchvision.models as models

print("Loading optimized model...")

# Load model
model = models.mobilenet_v2(pretrained=True)
model.eval()

# Dummy input
input_data = torch.randn(1, 3, 224, 224)

# Run inference
output = model(input_data)

print("Inference completed successfully!")
print("Output shape:", output.shape)
print("Predicted class index:", torch.argmax(output).item())