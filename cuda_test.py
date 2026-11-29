import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("PyTorch CUDA:", torch.version.cuda)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

    x = torch.rand((2048, 2048), device="cuda")
    y = x @ x

    print("GPU computation:", y.mean().item())
    print("SUCCESS")
