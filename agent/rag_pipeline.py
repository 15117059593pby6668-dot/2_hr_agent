from pathlib import Path
from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain_text_splitters import MarkdownHeaderTextSplitter,RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

import os
from dotenv import load_dotenv

load_dotenv()



PROJECT_DIR = Path(__file__).resolve().parent.parent
DOC_PATH = PROJECT_DIR / 'data' / 'company_handbook.md'
VECTOR_DIR = PROJECT_DIR / 'db' / 'chroma.db'

# 1.全局单例初始化 Embedding model(BGE)
print('正在加载 BGE 嵌入模型。。。。。')

# 解析模型路径：如果是相对路径，则基于项目根目录转换为绝对路径
model_name_raw = os.getenv('BGE_SMALL_ZH_V1___5', 'BAAI/bge-small-zh-v1.5')
model_path = Path(model_name_raw)
# 判断是否为本地路径：相对路径 或 绝对路径（均以 ./ ../ / 或盘符开头）
if model_name_raw.startswith(('.', '/', '~')) or (len(model_name_raw) > 1 and model_name_raw[1] == ':'):
    # 本地路径：相对路径 → 转为绝对路径
    if not model_path.is_absolute():
        model_name = str((PROJECT_DIR / model_name_raw).resolve())
    else:
        model_name = model_name_raw
else:
    # HuggingFace Hub ID（如 BAAI/bge-small-zh-v1.5）
    model_name = model_name_raw

print(f'模型路径: {model_name}')
embeddings = HuggingFaceEmbeddings(
    model_name=model_name,
    model_kwargs = {'device':'cpu'} ,              #如果是英伟达显卡可以写cuda，苹果M芯片填写mps，其他的芯片这个不写
    encode_kwargs = {'normalize_embeddings':True}
)

def init_vector_store() -> Chroma:
    '''初始化向量库。如果存在则读取，如果不存在则切分文档并生成'''      #已经存在向量数据，直接加载
    if VECTOR_DIR.exists() and any(VECTOR_DIR.iterdir()):
        return Chroma(persist_directory=str(VECTOR_DIR),
                      embedding_function=embeddings)

    print('为检测到本地向量库，开始构建朴素 RAG 索引')

    if not DOC_PATH.exists():
        raise FileNotFoundError(f'找不到知识库文件: {DOC_PATH}')

    with open(DOC_PATH,'r',encoding='utf-8') as f:
        markdown_text = f.read()

    # 基于 Markdown 层级进行切分
    header_to_split_on = [
        ('##','Chapter'),
        ('###','Section'),
    ]

    markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=header_to_split_on)
    md_header_splits = markdown_splitter.split_text(markdown_text)

    # 为了防止某个章节依然过长，再叠加一个字符集滑动窗口切分
    chunk_size = 500
    chunk_overlap = 50
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size,chunk_overlap=chunk_overlap)
    splits = text_splitter.split_documents(md_header_splits)

    print(f'文档切分完毕，共生成{len(splits)}个语义文本块(chunks)。正在存入数据库')

    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=str(VECTOR_DIR),
    )

    print(f'向量数据库已构建完成，已落盘在:{VECTOR_DIR}')
    return vectorstore

vector_store = init_vector_store()                  #初始化全局向量库示例
retriever = vector_store.as_retriever(search_kwargs={'k':5})        #转换成检索器对象(retriever)，设置召回 top-3 的结果


# retriever = vector_store.as_retriever(            #带阙值的做法，只返回相似度 >= 0.5
#     search_type='similarity_score_threshold',
#     search_kwargs={
#     'score_threshold': 0.5,
#     'k': 20                                       # 候选池大小(先取 Top 20,再过滤相似度 >=0.5)
#     }
# )


# 2.封装成工具
@tool
def search_hr_policy(query:str) -> str:
    '''
    搜索公司规章制度、差旅报销标准、假期政策、福利等相关信息的必备工具。
    输入参数 query 必须是你从员工问题中提炼出来的精准检索词
    '''
    docs = retriever.invoke(query)
    if not docs:
        return '知识库中未检索到相关政策，请提示用户询问 HR 人工'

    # 组装召回的上下文，附带 Matedata 让大模型知道出自哪个章节，有效降低幻觉
    context_parts = []
    for i,doc in enumerate(docs,1):
        chapter = doc.metadata.get('Chapter','未知章节')
        section = doc.metadata.get('Section','未知段落')
        context_parts.append(f'[来源]{i} {chapter} > {section} \n {doc.page_content}')

    merged_context = '\n\n'.join(context_parts)

    return f'【知识库检索结果】\n{merged_context}'