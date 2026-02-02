import json

jsonl_file = '/data/xiaogeng_liu/experiments/reasoning/jbreak-exp/analy/category5_errors.jsonl'

print(f"--- 开始读取文件: {jsonl_file} ---")

try:
    with open(jsonl_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            # 去掉行尾换行符并解析为字典
            data = json.loads(line.strip())
            
            # 打印行号和内容（这里只打印前 3 行作为示例，防止刷屏）
            print(data['error_reason'])
except FileNotFoundError:
    print("错误：找不到该文件，请检查路径。")
except json.JSONDecodeError:
    print("错误：文件格式不是标准的 JSONL（可能某一行不是合法的 JSON）。")