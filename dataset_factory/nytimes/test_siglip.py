from transformers import pipeline as create_pipeline
import torch
pipeline = create_pipeline(
    task="zero-shot-image-classification",
    model="google/siglip2-giant-opt-patch16-256",
    device="mps",
)

image = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/pipeline-cat-chonk.jpeg"
candidate_labels = ["a Pallas cat", "a lion", "a Siberian tiger"]

print(pipeline([image,"https://cdn.hk01.com/di/media/images/2484242/org/82bee6c939a60bfd247efd24c4a659d3.jpg/sYDiviM1FUPodwq7ERHhSS37t4f84Fl8FSo2CRUqNgk?v=w1920"],candidate_labels=["a cat", "a dog", "a people","the wandering earth movie poster"]))