from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
import os
import pymongo  # 用于读取新闻embedding数据
from main import init_all
from common_module import get_val, NEWS_UTILS

app = Flask(__name__)

# 初始化所有资源（embedding、模型等）
# 这会在内部重建模型结构并通过 save_weights 保存的 h5 文件加载权重
init_all(load_embedding=True, load_model=True)
# 从全局获取已加载的 NewsUtils（其中包含 encoder_model）
news_utils = get_val(NEWS_UTILS)
model = getattr(news_utils, "news_model", None)

# 2. 连接MongoDB读取news_embedding（新闻向量）
client = pymongo.MongoClient("mongodb://localhost:27017/")
db = client["news_recommender"]
news_embedding_col = db["news_embedding"]  # 对应数据库中的新闻向量集合


def get_news_embedding(news_id):
    """根据新闻ID获取对应的embedding向量"""
    news = news_embedding_col.find_one({"_id": news_id})
    return np.array(news["embedding"]) if news else None


@app.route("/recommend", methods=["POST"])
def recommend():
    # 接收后端传递的参数：用户ID、用户历史浏览新闻ID列表
    data = request.json
    user_id = data.get("user_id")
    history_news_ids = data.get("history_news_ids")  # 如 ["comos-nhcipuf5745858", ...]
    
    # 3. 构造用户兴趣向量（示例：历史新闻embedding的平均值）
    history_embeddings = [get_news_embedding(nid) for nid in history_news_ids if get_news_embedding(nid)]
    if not history_embeddings:
        # 无历史行为时返回热门新闻
        hot_news = list(db["news"].find().sort("viewCount", -1).limit(10))
        return jsonify({"recommended_news_ids": [news["_id"] for news in hot_news]})
    
    user_embedding = np.mean(history_embeddings, axis=0).reshape(1, -1)
    
    # 4. 调用模型预测相似新闻
    # （根据你的模型逻辑调整，示例是“用户向量→新闻相似度排序”）
    all_news = list(news_embedding_col.find())
    news_ids = [news["_id"] for news in all_news]
    news_embeddings = np.array([news["embedding"] for news in all_news])
    
    # 计算用户向量与所有新闻的相似度（余弦相似度）
    similarities = np.dot(news_embeddings, user_embedding.T).flatten()
    # 按相似度排序，排除历史浏览过的新闻
    sorted_indices = np.argsort(similarities)[::-1]
    recommended_news_ids = [
        news_ids[i] for i in sorted_indices 
        if news_ids[i] not in history_news_ids
    ][:10]  # 取前10条推荐
    
    return jsonify({"recommended_news_ids": recommended_news_ids})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)  # 启动模型服务，端口5000