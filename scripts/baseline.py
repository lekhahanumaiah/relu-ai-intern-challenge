import torch
import torchvision.models as models
import time

# Load pretrained model
model = models.mobilenet_v2(pretrained=True)
model.eval()

# Dummy input (CIFAR-like)
input_data = torch.randn(1, 3, 224, 224)

# Measure latency
start = time.time()
output = model(input_data)
end = time.time()

latency = end - start

# Model size
torch.save(model.state_dict(), "models/baseline.pth")
size = sum(p.numel() for p in model.parameters())

print("Latency:", latency)
print("Model size (params):", size)