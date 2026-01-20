
from transformers import pipeline as create_pipeline

pipeline = create_pipeline(
    task="zero-shot-image-classification",
    model="google/siglip2-giant-opt-patch16-256",
    device="mps",
    model_kwargs={"ignore_mismatched_sizes": True},
    dtype="float16"
)