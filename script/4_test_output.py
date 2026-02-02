from transformers import AutoProcessor, AutoModelForImageTextToText

# processor = AutoProcessor.from_pretrained("zai-org/GLM-4.1V-9B-Thinking")
# model = AutoModelForImageTextToText.from_pretrained("zai-org/GLM-4.1V-9B-Thinking")
# model = AutoModelForImageTextToText.from_pretrained("/data/xiaogeng_liu/experiments/reasoning/LlamaFactory/saves/glm_4v_sft_merged")


processor = AutoProcessor.from_pretrained("Xkev/Llama-3.2V-11B-cot")
model = AutoModelForImageTextToText.from_pretrained("Xkev/Llama-3.2V-11B-cot").to("cuda")

# messages = [
#     {
#         "role": "user",
#         "content": [
#             {"type": "image", "url": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/p-blog/candy.JPG"},
#             {"type": "text", "text": "What animal is on the candy?"}
#         ]
#     },
# ]

messages = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "图里面有什么？"},
            {"type": "image", "url": "https://picx.zhimg.com/70/v2-0e0bc5198a78413c537807126f77f6df_1440w.avis?source=172ae18b&biz_tag=Post"},
        ]
    },
]
inputs = processor.apply_chat_template(
	messages,
	add_generation_prompt=True,
	tokenize=True,
	return_dict=True,
	return_tensors="pt",
).to(model.device)

outputs = model.generate(**inputs, max_new_tokens=1000)
print(processor.decode(outputs[0][inputs["input_ids"].shape[-1]:]))