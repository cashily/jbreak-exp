from transformers import AutoProcessor, AutoModelForImageTextToText


processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-4B-Thinking")
model = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3-VL-4B-Thinking")


print(model)