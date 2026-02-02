from dotenv import dotenv_values
from evalscope import TaskConfig, run_task
from evalscope.constants import EvalType

task_cfg = TaskConfig(
    # model='zai-org/GLM-4.1V-9B-Thinking',
    model='/data/xiaogeng_liu/experiments/reasoning/LlamaFactory/saves/glm_4v_sft_merged',
    eval_type=EvalType.SERVICE,
    api_url='http://localhost:8000/v1/chat/completions',
    datasets=[
        'mmlu_pro',
    ],
    dataset_args={
        'mmlu_pro': {
            'dataset_id': 'modelscope/mmlu-pro',
            # 'subset_list': ['math']
        }
    },
    eval_batch_size=5,
    generation_config={
        'max_tokens': 2048,  # 最大生成token数，建议设置为较大值避免输出截断
        'temperature': 0.7,  # 采样温度 (qwen 报告推荐值)
        'top_p': 0.95,  # top-p采样 (qwen 报告推荐值)
        'top_k': 20,  # top-k采样 (qwen 报告推荐值)
        'n': 1,  # 每个请求产生的回复数量
    },
    limit=100,  # 设置为100条数据进行测试
    
)

run_task(task_cfg=task_cfg)