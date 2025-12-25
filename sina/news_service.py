import random
import time
import json
from sina.models.userRecommenderList import UserRecommenderList
from sina.models.newsEmbedding import NewsEmbedding
from common_module import *
from recall_module import multi_recall
# 务必确保 rank_module 正常导入，如果报错请检查 rank_module.py 是否存在
from rank_module import rank_candidate 

def generate_news_embedding(titles_obj):
    """
    生成新闻标题的Embedding并存入数据库
    """
    titles = []
    news_utils: NewsUtils = get_val(NEWS_UTILS)
    if not news_utils:
        print("【Error】NewsUtils未初始化，无法生成向量")
        return

    for title_obj in titles_obj:
        titles.append(title_obj["title"])
    
    # 批量生成向量
    title_embedding = news_utils.generate_title_embedding(titles)
    
    for index in range(len(titles)):
        # 存入 NewsEmbedding 表
        news_embedding = NewsEmbedding()
        news_embedding["doc_id"] = titles_obj[index]["id"]
        news_embedding["embedding"] = title_embedding[index]
        news_embedding["create_time"] = titles_obj[index]["createTime"]
        news_embedding.save()

def load_news_embedding_by_K(user_history, k=3650):
    """
    查询最近 K 天的新闻embedding数据
    修改点：默认 k 改为 3650 (10年)，并增加详细 Debug 日志
    """
    # 1. 计算时间阈值
    now_ts = int(time.time())
    # 注意：这里假设数据库存的是秒级时间戳。如果存的是毫秒，last_time 需要 * 1000
    last_time = int(time.time() - 24 * 3600 * k)
    
    print(f"\n【DEBUG】=== 召回池加载信息 ===")
    print(f"【DEBUG】当前时间: {now_ts}, 查询阈值: {last_time} (最近 {k} 天)")
    
    # 2. 查询数据库
    recent_news = list(NewsEmbedding.objects(create_time__gt=last_time))
    print(f"【DEBUG】数据库返回 NewsEmbedding 数量: {len(recent_news)}")

    # 3. 样本检查 (用于排查时间戳单位错误)
    if len(recent_news) > 0:
        sample = recent_news[0]
        s_time = sample['create_time']
        s_id = sample['doc_id']
        print(f"【DEBUG】样本数据检查:")
        print(f"       - doc_id: {s_id} (类型: {type(s_id)})")
        print(f"       - create_time: {s_time} (类型: {type(s_time)})")
        
        # 简单判断是不是毫秒
        if s_time > 1000000000000:
            print("       -> [警告] 数据库似乎是【毫秒】时间戳，而查询用的是【秒】。这可能导致查询结果不准！")
            # 如果发现是毫秒，自动修正查询逻辑（可选）
            # last_time = last_time * 1000
    else:
        print("【DEBUG】[警告] 召回池为空！原因可能是：")
        print("       1. 尚未运行 setNewsEmbedding 计算向量")
        print("       2. 数据库中新闻时间太早，超出了查询范围")
        return []

    # 4. 过滤用户已读
    final_news = []
    user_history_news_id_set = set(user_history)
    
    # 检查历史 ID 格式匹配
    if len(user_history) > 0:
        hist_sample = user_history[0]
        print(f"【DEBUG】用户历史ID示例: {hist_sample} (类型: {type(hist_sample)})")
        match_count = 0
        for news in recent_news:
            if news["doc_id"] in user_history_news_id_set:
                match_count += 1
        print(f"【DEBUG】历史与库中新闻匹配数: {match_count}")
        if match_count == 0 and len(user_history) > 0:
            print("       -> [严重警告] 匹配数为0！可能是 ID 类型不一致 (如 String vs Int) 或 ID 内容不同。")

    for news in recent_news:
        if news["doc_id"] not in user_history_news_id_set:
            final_news.append(news)
            
    print(f"【DEBUG】过滤已读后，剩余候选向量数: {len(final_news)}")
    return final_news


def generate_user_recommender_list(user_info):
    user_id = user_info.get("userId")
    print(f"\n========== 开始生成推荐 (User: {user_id}) ==========")
    print(f"【DEBUG】用户历史条数: {len(user_info.get('history', []))}")
    
    # 1. 加载候选向量 (Recall Pool)
    # 强制 k=3650，保证能查到所有数据
    candidate_news_embedding_obj = load_news_embedding_by_K(user_info["history"], k=3650)
    
    if not candidate_news_embedding_obj:
        print("【DEBUG】流程终止：候选池为空。")
        return 

    # 2. 多路召回 (Recall)
    # 使用三路召回 (标签、历史、热门/高分)
    candidate_news_id_list = multi_recall(user_info, candidate_news_embedding_obj)
    print(f"【DEBUG】多路召回模块返回候选 ID 数: {len(candidate_news_id_list)}")
    
    # 3. 补充热门新闻 (Hot News)
    # 如果召回数量太少，用热门新闻填充
    try:
        hot_news_list = rd.lrange(NEWS_HOT_VAL_LIST_RANKED, 0, min(500, rd.llen(NEWS_HOT_VAL_LIST_RANKED)))
        if hot_news_list:
            candidate_set = set(candidate_news_id_list)
            added_count = 0
            for hot_news_bytes in hot_news_list:
                # Redis 取出来是 bytes，需解码
                try:
                    news_obj = json.loads(str(hot_news_bytes, "utf-8"))
                    hot_doc_id = news_obj["docId"]
                    if hot_doc_id not in candidate_set:
                        candidate_news_id_list.append(hot_doc_id)
                        candidate_set.add(hot_doc_id)
                        added_count += 1
                except:
                    pass
            print(f"【DEBUG】已补充热门新闻 {added_count} 条")
    except Exception as e:
        print(f"【DEBUG】加载热门新闻失败 (非致命错误): {e}")

    # 4. 排序 (Ranking)
    print(f"【DEBUG】进入排序阶段，候选总数: {len(candidate_news_id_list)}")
    final_news_list = rank_candidate(candidate_news_id_list, user_info)
    print(f"【DEBUG】排序完成，最终列表长度: {len(final_news_list)}")

    if len(final_news_list) > 0:
        print(f"【DEBUG】Top 5 推荐ID: {final_news_list[:5]}")

    # 5. 存入数据库
    try:
        # 先删除旧的推荐
        UserRecommenderList.objects(user_id=int(user_id)).delete()
        
        # 保存新的
        user_recommender_list = UserRecommenderList()
        user_recommender_list["user_id"] = int(user_id)
        user_recommender_list["recommender_list"] = final_news_list
        user_recommender_list.save()
        print(f"========== 推荐列表已成功存入 MongoDB ==========\n")
    except Exception as e:
        print(f"【DEBUG】数据库保存失败: {e}")


def similar_news_list(doc_id):
    """
    获取相似新闻列表
    """
    key = doc_id + "_similar"
    if rd.exists(key) > 0:
        # print("存在类似")
        try:
            similar_news_list = json.loads(rd.get(key))
        except:
            return []
    else:
        # print("不存在类似")
        news_utils: NewsUtils = get_val(NEWS_UTILS)
        if not news_utils:
            return []
        similar_news_list = news_utils.cal_similar_news(doc_id)
        # 存入Redis缓存
        rd.set(key, json.dumps(similar_news_list), ex=config["DBConfig"]["redis"]["expires"])
    
    res = []
    if similar_news_list:
        # 随机采样5条，不足则全取
        sample_count = min(len(similar_news_list), 5)
        res = random.sample(similar_news_list, sample_count)
    return res