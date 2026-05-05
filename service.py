import bentoml
import torch
from torchvision.models import ResNet18_Weights
from PIL import Image

@bentoml.service(name="resnet18")
class ResNet18Service:
    model_ref = bentoml.models.BentoModel("resnet18:latest")

    def __init__(self):
        self.model = torch.load(self.model_ref.path_of("model.pt"), weights_only=False)
        self.preprocessor = torch.load(self.model_ref.path_of("preprocessor.pt"), weights_only=False)
        self.categories = ResNet18_Weights.DEFAULT.meta["categories"]

        self.model.eval()

    @bentoml.api
    @torch.no_grad()
    def predict(self, img: Image.Image) -> dict:
        input_tensor = self.preprocessor(img)
        input_batch = input_tensor.unsqueeze(0) # Dodanie wymiaru batcha

        output = self.model(input_batch)
        
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        class_id = torch.argmax(probabilities).item()
        label = self.categories[class_id]
        confidece = round(probabilities[class_id].item(), 4)

        return {
            "class_index": class_id,
            "label": label,
            "confidence": confidece
    }