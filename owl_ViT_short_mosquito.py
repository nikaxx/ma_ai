# code from https://github.com/google-research/scenic/issues/413
# https://huggingface.co/google/owlvit-large-patch14
# documentation: https://huggingface.co/docs/transformers/model_doc/owlvit

import requests
from PIL import Image
import torch
from skimage.io import imread, imshow
from transformers import OwlViTProcessor, OwlViTForObjectDetection
import numpy as np

processor = OwlViTProcessor.from_pretrained("google/owlvit-base-patch32")
model = OwlViTForObjectDetection.from_pretrained("google/owlvit-base-patch32")
model.eval()

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
model.to(device)

#texts = [["a photo of a mosquito", "a photo of a hand", "a photo of a human nail", "a photo of an insect"]]
texts = [["a photo of a mosquito", "a photo of a hand", "a photo of a human nail", "a photo of an insect"]]

# url = "http://images.cocodataset.org/val2017/000000039769.jpg"
image = imread("/home/monika/datasets_not_sync/datasets_for_manipulations/challenge_phase1_owl_vit_testing/public_train/images/0a76be38-856f-4135-8011-5d022bd78ce8.jpeg")
image = Image.fromarray(np.uint8(image)).convert("RGB")
# image.show()
#image = Image.open(requests.get(url, stream=True).raw)

inputs = processor(text=texts, images=image, return_tensors="pt")
inputs = inputs.to(device)

with torch.no_grad():
	outputs = model(**inputs)

# Target image sizes (height, width) to rescale box predictions [batch_size, 2]
target_sizes = torch.Tensor([image.size[::-1]])
# Convert outputs (bounding boxes and class logits) to COCO API
results = processor.post_process(outputs=outputs, target_sizes=target_sizes)

i = 0 
text = texts[i]
boxes, scores, labels = results[i]["boxes"], results[i]["scores"], results[i]["labels"]


score_threshold = 0.1
for box, score, label in zip(boxes, scores, labels):
	box = [round(i, 2) for i in box.tolist()]
	if score >= score_threshold:
		print(f"Detected {text[label]} with confidence {round(score.item(), 3)} at location {box}")

# Results in a x_tl, y_tl, x_br, y_br notation (top, left, bottom, right)
# Detected a photo of a mosquito with confidence 0.132 at location [1761.37, 1621.68, 2135.12, 1972.87]
# Detected a photo of an insect with confidence 0.749 at location [1830.97, 1642.47, 2154.05, 1982.95]
# Detected a photo of a mosquito with confidence 0.139 at location [1829.39, 1667.0, 2107.84, 1979.99]
# Detected a photo of a human nail with confidence 0.101 at location [1133.39, 1648.22, 2098.72, 2502.43]
# Detected a photo of a human nail with confidence 0.1 at location [-2.59, 1223.22, 2301.28, 3318.67]
# Detected a photo of a human nail with confidence 0.121 at location [1619.19, 2361.08, 2253.64, 3146.21]
# Detected a photo of a human nail with confidence 0.114 at location [1635.76, 2484.57, 2153.14, 3140.59]
# Detected a photo of a hand with confidence 0.423 at location [1.18, 1101.93, 2414.49, 4018.54]
