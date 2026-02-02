import os
import json

# 设置你的目录路径和输出文件路径
directory_path = '/data/xiaogeng_liu/experiments/reasoning/jbreak-exp/script/outputs/20260128_050412/reviews/glm_4v_sft_merged'
output_file = '/data/xiaogeng_liu/experiments/reasoning/jbreak-exp/analy/mismatched_lora.jsonl'

# 打开输出文件准备写入
with open(output_file, 'w', encoding='utf-8') as out_file:
    # 遍历目录下所有文件
    for filename in os.listdir(directory_path):
        if filename.endswith('.jsonl'):
            file_path = os.path.join(directory_path, filename)
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        target = data.get('target')
                        extracted = data.get('sample_score', {}).get('score', {}).get('extracted_prediction')

                        if target != extracted:
                            # 一行写入 JSON，不换行
                            out_file.write(json.dumps(data, ensure_ascii=False, separators=(',', ':')) + '\n')
                    except json.JSONDecodeError:
                        print(f"跳过无效 JSON 行: {line[:50]}...")

print(f"处理完成，结果保存到 {output_file}")