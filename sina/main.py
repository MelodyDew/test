import sys
import os

# ==============================================================================
# 【核心修复】将当前目录的父目录加入 Python 路径
# 这样才能正确识别 'sina.models' 这种包结构
# 必须放在所有 'from sina...' 或 'from controller_module...' 导入之前
# ==============================================================================
current_dir = os.path.dirname(os.path.abspath(__file__)) # 获取 sina 目录的绝对路径
parent_dir = os.path.dirname(current_dir)                # 获取 Nspider 目录
sys.path.append(parent_dir)                              # 将 Nspider 加入搜索路径

# 下面是正常的业务导入
from mongoengine import connect
from gensim.models import KeyedVectors
from common_module import *
import numpy as np

# 注意：controller_module 内部引用了 sina.models，所以必须在 sys.path 修复后导入
from controller_module import app
from sina.models.newsEmbedding import NewsEmbedding
from sina.news_module import NewsUtils
from sina.rank_module import get_wide_deep_model

def load_word_embedding():
    print("加载word_embedding数据。。。。")
    word_embedding_path = get_val(WORD_EMBEDDING_PATH)
    assert os.path.exists(word_embedding_path), "{} is not exist".format(word_embedding_path)
    limit = None
    if config["embeddingConfig"]["limit"]:
        print("开启embedding限制")
        limit = config["embeddingConfig"]["wordLimit"]

    # 适配 Gensim 4.x
    wordVec = KeyedVectors.load_word2vec_format(fname=word_embedding_path, binary=False, limit=limit)
    
    index = 4
    # 生成embedding矩阵
    word_embedding_matrix = np.random.randn(len(wordVec.key_to_index) + index, 200)

    word2idx = {"<PAD>": 0, "<START>": 1, "<END>": 2, "<UNK>": 3}
    idx2word = {v: k for (k, v) in word2idx.items()}

    for word in wordVec.key_to_index:
        word_embedding_matrix[index] = wordVec[word]
        word2idx[word] = index
        idx2word[index] = word
        index += 1

    print("word_embedding加载完成。。。。")
    return word_embedding_matrix, word2idx, idx2word


def load_news_embedding():
    print("加载新闻Embedding数据")
    news_embedding_list = list(NewsEmbedding.objects())
    # 初始化矩阵，第0行是PAD，设为全0
    news_embedding_matrix = [np.zeros(200).tolist()]
    news_id2idx = {}
    idx2news_id = {}
    idx = 1
    for news_embedding in news_embedding_list:
        news_embedding_matrix.append(news_embedding["embedding"])
        news_id2idx[news_embedding["doc_id"]] = idx
        idx2news_id[idx] = news_embedding["doc_id"]
        idx += 1
    print(f"新闻Embedding数据加载完成，共 {len(news_id2idx)} 条")
    # 转为 numpy 数组以便模型使用
    return np.array(news_embedding_matrix), news_id2idx, idx2news_id


def load_embeddings(load_embedding):
    """加载词向量以及新闻向量"""
    print("开始加载Embedding数据")
    if load_embedding:
        word_embedding_matrix, word2idx, idx2word = load_word_embedding()
        # 真正加载新闻向量
        news_embedding_matrix, news_id2idx, idx2news_id = load_news_embedding()
    else:
        print("取消加载embedding")
        word_embedding_matrix, word2idx, idx2word = None, {}, {}
        news_embedding_matrix, news_id2idx, idx2news_id = None, {}, {}

    set_val(WORD_EMBEDDING_MATRIX, word_embedding_matrix)
    set_val(WORD2IDX, word2idx)
    set_val(IDX2WORD, idx2word)
    # 设置全局变量供 rank_module 使用
    set_val("NEWS_EMBEDDING_MATRIX", news_embedding_matrix)
    set_val("NEWS_ID2IDX", news_id2idx)
    set_val("IDX2NEWS_ID", idx2news_id)
    
    print("Embedding数据加载完成")


def load_models(load_model):
    print("开始加载模型。。。")
    news_utils = NewsUtils(load_model)
    set_val(NEWS_UTILS, news_utils)
    
    # 加载 Wide&Deep 排序模型
    if load_model:
        try:
            print("初始化排序模型 (Wide&Deep)...")
            news_matrix = get_val("NEWS_EMBEDDING_MATRIX")
            word_matrix = get_val(WORD_EMBEDDING_MATRIX)
            # 定义模型参数
            h_params = {
                "user_history_size": 50,
                "user_label_size": 10,
                "news_size": 1,
                "news_embedding_dim": 200,
                "user_label_dim": 200,
                "gru_units": [128], 
                "label_dense_units": [128],
                "user_embedding": 200,
                "click_dense_units": [100, 50]
            }
            if news_matrix is not None:
                rank_model = get_wide_deep_model(h_params, news_matrix, word_matrix)
                # rank_model.load_weights("path/to/rank_weights.h5") # 如果有权重文件
                set_val("RANK_MODEL", rank_model)
                print("排序模型加载完成")
            else:
                print("警告：缺少新闻向量，跳过排序模型加载")
        except Exception as e:
            print(f"排序模型加载失败: {e}")


def init_all(load_embedding=True, load_model=True):
    # 连接数据库
    connect("news_db", alias="source")
    connect("news_recommender", alias="default")
    print("数据库连接成功！")

    print("开始初始化。。。")
    init_common()

    # 加载路径
    word_embedding_path = config["dataPath"]["WORD_EMBEDDING_PATH"]
    model_weights_path = config["dataPath"]["MODEL_WEIGHTS_PATH"]
    dict_path = config["dataPath"]["DICT_PATH"]
    set_val(WORD_EMBEDDING_PATH, word_embedding_path)
    set_val(MODEL_WEIGHTS_PATH, model_weights_path)
    set_val(DICT_PATH, dict_path)

    # 加载embedding数据
    load_embeddings(load_embedding)
    # 加载模型数据
    load_models(load_model)
    print("初始化完成")


if __name__ == '__main__':
    # 确保开启 load_model 和 load_embedding
    init_all(load_model=True, load_embedding=True)
    app.run(port=config["hostPort"])