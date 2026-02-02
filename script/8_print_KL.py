import torch
import torch.nn.functional as F
from transformers import AutoProcessor, AutoModelForImageTextToText
from PIL import Image
import requests
from io import BytesIO

# ==========================================
# 1. 准备工作：加载图片和设置设备
# ==========================================
def load_image(url):
    response = requests.get(url)
    return Image.open(BytesIO(response.content)).convert("RGB")

#image_url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/p-blog/candy.JPG"
#image = load_image(image_url)

# 建议使用 bfloat16 以节省显存
dtype = torch.bfloat16
device = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading models...")
# 加载 Model A (Reference / Base Model)
model_A = AutoModelForImageTextToText.from_pretrained(
    "zai-org/GLM-4.1V-9B-Thinking",
    torch_dtype=dtype,
    trust_remote_code=True,
    device_map="auto" # 自动分配显存，防止单卡爆显存
).eval() # 开启评估模式，关闭 Dropout
model_A.to("cuda")
# 加载 Model B (Active / SFT Model)
# 假设这是微调后的模型
model_B = AutoModelForImageTextToText.from_pretrained(
    "/data/xiaogeng_liu/experiments/reasoning/LlamaFactory/saves/glm_4v_sft_merged",
    torch_dtype=dtype,
    trust_remote_code=True,
    device_map="auto"
).eval()
model_B.to("cuda")
processor = AutoProcessor.from_pretrained("zai-org/GLM-4.1V-9B-Thinking", trust_remote_code=True)

# ==========================================
# 2. 构造输入
# ==========================================
messages = [
    {
        "role": "user",
        "content": [
           # {"type": "image", "image": image}, # 注意：这里传入 Image 对象
            {"type": "text", "text": "Let A be the set of all ordered pairs of integers (m, n) such that 7m + 12n = 22. What is the greatest negative number in the set B = {m + n : (m, n) \in A}?"}
        ]
    },
]

# GLM-4V 的输入处理
inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
).to(model_B.device)

# ==========================================
# 3. Model B 生成回复 (Sampling)
# ==========================================
print("Generating response from Model B...")
with torch.no_grad():
    # Model B 生成 token
    generated_ids = model_B.generate(**inputs, max_new_tokens=200, do_sample=True, temperature=0.7)

# 获取 Prompt 的长度，用于后续切片，只计算生成部分的 KL
prompt_length = inputs["input_ids"].shape[-1]
response_ids = generated_ids[:, prompt_length:]

print(f"Generated text: {processor.decode(response_ids[0])}")

# ==========================================
# 4. 获取 Logits 并计算 KL 散度
# ==========================================
# ==========================================
# 4. 获取 Logits 并计算 KL 散度 (修正版)
# ==========================================
print("Calculating Logits and KL Divergence...")

# 准备完整的 input_ids (Prompt + Generated Response)
full_input_ids = generated_ids

# 关键修正：构造新的 attention_mask
# 因为 input_ids 变长了，mask 也要变长（全部设为1，因为是用于计算 loss/logits，不需要 mask 掉 padding）
attention_mask = torch.ones(
    full_input_ids.shape, 
    device=model_B.device, 
    dtype=torch.long
)

# 关键修正：准备传给模型的参数字典
# 我们需要继承 inputs 中的 pixel_values, image_grid_thw 等关键参数
forward_kwargs = {
    "input_ids": full_input_ids,
    "attention_mask": attention_mask,
}

# 将 processor 原始输出中的其他参数（如 image_grid_thw）全部加进来
for key, value in inputs.items():
    if key not in ["input_ids", "attention_mask"]:
        # 确保这些辅助参数也在正确的设备上
        if isinstance(value, torch.Tensor):
            forward_kwargs[key] = value.to(model_B.device)
        else:
            forward_kwargs[key] = value

print(f"Forward pass keys: {forward_kwargs.keys()}") # 调试用，确认 image_grid_thw 在里面

with torch.no_grad():
    # --- 获取 Model A (参考模型) 的 Logits ---
    # 注意：如果使用了 device_map="auto"，且模型跨多卡，可能需要手动将 input 移到 model_A.device
    # 但通常 accelerate 会自动处理，或者我们将参数都以此处 model_B 的设备为准（假设两模型可以处理）
    # 如果报错设备不一致，可以在这里加 .to(model_A.device)
    
    # 这种写法会自动解包 pixel_values, image_grid_thw 等
    outputs_A = model_A(**forward_kwargs)
    logits_A = outputs_A.logits 

    # --- 获取 Model B (当前模型) 的 Logits ---
    outputs_B = model_B(**forward_kwargs)
    logits_B = outputs_B.logits
# ==========================================
# 5. 数据对齐与计算
# ==========================================
# Causal LM 的特性：第 t 个 token 的 logit 是用来预测第 t+1 个 token 的
# 所以我们需要对 logits 进行 shift 操作
# 我们关心的部分是：从 prompt 结束后的第一个词开始，到句子结束

# 截取 logits：
# 我们要评估的是生成的 response 部分。
# logits 的索引 i 预测的是 input_ids[i+1]
# 所以对应 response 的 logits 范围是从 prompt_length-1 到 end-1
start_idx = prompt_length - 1
end_idx = -1 # 最后一个 token 不需要预测下一个，所以 logits 舍弃最后一个

# 提取对应的 Logits片段
# Slice Shape: [batch, response_len, vocab_size]
logits_A_sliced = logits_A[:, start_idx:end_idx, :]
logits_B_sliced = logits_B[:, start_idx:end_idx, :]

# 计算 KL(Model_B || Model_A)
# Model_B 是 input (LogSoftmax), Model_A 是 target (LogSoftmax + log_target=True)
# 使用 log_target=True 数值稳定性更好
log_probs_B = F.log_softmax(logits_B_sliced, dim=-1)
log_probs_A = F.log_softmax(logits_A_sliced, dim=-1)

# reduction='batchmean' 会对 batch 和 seq_len 维度求平均，但在 token 级别是求和
kl_loss = F.kl_div(log_probs_B, log_probs_A, reduction='batchmean', log_target=True)

# 如果想看每个 Token 的 KL 散度，可以使用 reduction='none' 并手动求和
kl_per_token = F.kl_div(log_probs_B, log_probs_A, reduction='none', log_target=True).sum(dim=-1)

print(f"------------------------------------------------")
print(f"Avg KL Divergence (Model_B || Model_A): {kl_loss.item():.4f}")
print(f"Max Token KL: {kl_per_token.max().item():.4f}")
print(f"------------------------------------------------")

