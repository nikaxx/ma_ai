# code from https://github.com/google-research/scenic/issues/413
import requests
from PIL import Image
import torch

from transformers import OwlViTProcessor, OwlViTForObjectDetection

processor = OwlViTProcessor.from_pretrained("google/owlvit-base-patch32")
model = OwlViTForObjectDetection.from_pretrained("google/owlvit-base-patch32")
# model = model.to('cuda')

url = "http://images.cocodataset.org/val2017/000000039769.jpg"
image = Image.open(requests.get(url, stream=True).raw)
texts = [["a photo of a cat", "a photo of a remote"]]
inputs = processor(text=texts, images=image, return_tensors="pt")
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
# inputs = inputs.to('cuda')
inputs = inputs.to(device)
model.to(device)
outputs = model(**inputs)

# Target image sizes (height, width) to rescale box predictions [batch_size, 2]
target_sizes = torch.Tensor([image.size[::-1]])
# Convert outputs (bounding boxes and class logits) to COCO API
results = processor.post_process(outputs=outputs, target_sizes=target_sizes)

i = 0  # Retrieve predictions for the first image for the corresponding text queries
text = texts[i]
boxes, scores, labels = results[i]["boxes"], results[i]["scores"], results[i]["labels"]

score_threshold = 0.1
for box, score, label in zip(boxes, scores, labels):
	box = [round(i, 2) for i in box.tolist()]
	if score >= score_threshold:
		print(f"Detected {text[label]} with confidence {round(score.item(), 3)} at location {box}")