# Script for testing OWL-ViT
# transformer model
# according to tutorial
# with mosquito image
# https://towardsdatascience.com/object-detection-with-vision-transformer-for-open-world-localization-owl-vit-cb1ab6d4d7a9


import requests
from PIL import Image
import torch

from transformers import OwlViTProcessor, OwlViTForObjectDetection


# pip install transformers

processor = OwlViTProcessor.from_pretrained("google/owlvit-base-patch32")
model = OwlViTForObjectDetection.from_pretrained("google/owlvit-base-patch32")
#http://webserver.mosquitoalert.com/media/tigapics/f8b7575c-f497-450f-bd93-9c329b1d85e4.jpg
url = "http://webserver.mosquitoalert.com/media/tigapics/f8b7575c-f497-450f-bd93-9c329b1d85e4.jpg"
image = Image.open(requests.get(url, stream=True).raw)
texts = [["a photo of a mosquito", "a photo of a gazelle"]]
inputs = processor(text=texts, images=image, return_tensors="pt")
outputs = model(**inputs)

# target image sizes (height, width) to rescale box predictions [batch_size, 2]
target_sizes = torch.Tensor([image.size[::-1]])
# Convert outputs (bounding boxes and class logits) to COCO API
results = processor.post_process(outputs=outputs, target_sizes=target_sizes)

i = 0 # Retrieve predictions for the first image for the corresponding text queries
text = texts[i]
boxes, scores, labels = results[i]["boxes"], results[i]["scores"], results[i]["labels"]

score_treshold = 0.1
for box, score, label in zip(boxes, scores, labels):
    box = [round(i, 2) for i in box.tolist()]
    if score >= score_treshold:
        print(f"Detected {text[label]} with confidence {round(score.item(), 3)} at location {box}")