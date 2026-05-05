from torchvision.models import resnet18, ResNet18_Weights
import bentoml
import torch

model = resnet18(weights=ResNet18_Weights.DEFAULT)

preprocessor = ResNet18_Weights.DEFAULT.transforms()

with bentoml.models.create("resnet18") as ref:
    model_path = ref.path_of("model.pt")
    torch.save(model, model_path)
    print(f"Model saved to {model_path}")
    
    preprocessor_path = ref.path_of("preprocessor.pt")
    torch.save(preprocessor, preprocessor_path)
    print(f"Preprocessor saved to {preprocessor_path}")