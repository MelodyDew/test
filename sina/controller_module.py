# -*- utf-8 -*-
import sys
import os
import json
import time
from flask import Flask, request
from multiprocessing import Process
from mongoengine import DynamicDocument, LongField, ListField, StringField

# ==============================================================================
# 1. 路径修复
# ==============================================================================
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from sina.common_module import *
from sina.spider_service import start_spider, SPIDER_INFO
from sina.news_service import generate_user_recommender_list, similar_news_list
from sina.models.news import News
from sina.models.newsEmbedding import NewsEmbedding

app = Flask(__name__)

# ==============================================================================
# 2. 定义映射 Java 端数据的临时模型
#    使用 DynamicDocument 可以忽略不用字段，防止字段不匹配报错
# ==============================================================================
class JavaRecUser(DynamicDocument):
    """映射 Java 端的 rec_user 集合"""
    uid = LongField(primary_key=True)
    labels = ListField(StringField())
    meta = {'collection': 'rec_user', 'strict': False}

class JavaUserHistory(DynamicDocument):
    """映射 Java 端的 user_history 集合"""
    userId = LongField()
    newsIdList = ListField(StringField())
    meta = {'collection': 'user_history', 'strict': False}

def success(data=None):
    return json.dumps({"code": 200, "data": data, "msg": "success"})

def error(msg=None):
    return json.dumps({"code": 500, "data": None, "msg": msg})

# ==============================================================================
# 3. 新增：批量生成所有用户的推荐列表
# ==============================================================================
@app.route("/generateAll", methods=["GET"])
def generate_all_recommendations():
    print("开始批量生成所有用户的推荐列表...")
    
    # 1. 获取所有注册用户
    all_users = JavaRecUser.objects.all()
    count = 0
    
    for user in all_users:
        user_id = str(user.uid)
        
        # 2. 获取该用户的历史记录
        # 注意：Java存的字段通常是 camelCase (userId, newsIdList)
        # DynamicDocument 会自动匹配库里的字段
        history_obj = JavaUserHistory.objects(userId=user.uid).first()
        
        history_list = []
        if history_obj and history_obj.newsIdList:
            history_list = history_obj.newsIdList
            
        # 3. 构造 info 字典
        user_info = {
            "userId": user_id,
            "history": history_list,
            "labels": user.labels or [], # 如果没有标签给空
            "highNews": []               # 暂时给空
        }
        
        print(f"[{count+1}] 正在处理用户 {user_id} (历史数: {len(history_list)})...")
        
        try:
            # 4. 调用核心推荐逻辑
            generate_user_recommender_list(user_info)
            count += 1
        except Exception as e:
            print(f"用户 {user_id} 生成失败: {e}")
            
    print(f"批量处理完成！共处理 {count} 个用户。")
    return success(f"已为 {count} 个用户生成推荐列表")

# ==============================================================================
# 4. 原有接口保持不变
# ==============================================================================
@app.route("/runSpider")
def run_spider_controller():
    spider_name = request.args.get("spiderName", "sina") 
    crawl_num = request.args.get("crawlNum")
    if crawl_num is not None:
        crawl_num = int(crawl_num)
    p = Process(target=start_spider, args=(spider_name, crawl_num))
    p.start()
    return success()

@app.route("/spiderStatus")
def get_spider_status():
    spider_name = request.args.get("spiderName", "sina")
    info_str = rd.get(SPIDER_INFO(spider_name))
    if info_str:
        spider_info = json.loads(info_str)
        return success(spider_info)
    return success(None)

@app.route("/setUserRecommenderList", methods=["GET", "POST"])
def set_user_recommender_list():
    if request.method == "GET":
        print("收到浏览器 GET 请求，使用默认测试用户...")
        user_info = {
            "userId": "1",
            "history": [], 
            "labels": ["体育", "科技"],
            "highNews": []
        }
    else:
        try:
            user_info = json.loads(request.get_data(), encoding="utf-8")
        except:
            user_info = request.get_json(force=True)
            
    user_info.setdefault("history", [])
    user_info.setdefault("labels", [])
    user_info.setdefault("highNews", [])
    user_info.setdefault("userId", "1")

    generate_user_recommender_list(user_info)
    return success()

@app.route('/setNewsEmbedding', methods=['GET', 'POST'])
def set_news_embedding():
    print("收到向量化请求，开始处理...")
    news_utils = get_val(NEWS_UTILS)
    if not news_utils:
        return error("NewsUtils 未初始化")

    news_list = News.objects.all()
    titles = []
    doc_ids = []
    for news in news_list:
        if news.title and len(news.title.strip()) > 0:
            titles.append(news.title)
            doc_ids.append(news.doc_id)

    if not titles:
        return success("数据库中没有新闻")

    try:
        embedding_list = news_utils.generate_title_embedding(titles)
    except Exception as e:
        return error(f"模型计算出错: {e}")

    saved_count = 0
    existing_ids = set(NewsEmbedding.objects.scalar('doc_id'))
    
    for i, doc_id in enumerate(doc_ids):
        if doc_id not in existing_ids:
            NewsEmbedding(doc_id=doc_id, embedding=embedding_list[i], create_time=int(time.time())).save()
            saved_count += 1

    return success(f"处理完成，新入库 {saved_count} 条向量")

@app.route("/getSimilarNewsList")
def get_similar_news_list_controller():
    doc_id = request.args.get("docId")
    res = similar_news_list(doc_id)
    return success({"similarNews": res})