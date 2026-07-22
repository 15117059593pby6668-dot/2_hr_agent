# 模型下载
from modelscope import snapshot_download

model_id = 'BAAI/bge-small-zh-v1.5'
model_dir = snapshot_download(
    model_id=model_id,
    cache_dir='./local_models',
    revision='master',
)

# model_id2 = 'BAAI/bge-reranker-base'
# model_dir2 = snapshot_download(
#     model_id=model_id2,
#     cache_dir='./local_models',
#     revision='master',
# )

print(f'模型下载成功:{model_dir}')

