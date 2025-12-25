import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, GRU, Dense, BatchNormalization, Concatenate, Average
from tensorflow.keras.preprocessing.sequence import pad_sequences
import tensorflow.keras.initializers as initializers
import numpy as np
from common_module import get_val, WORD2IDX

# -----------------------------------------------------------------------------
# 用户浏览历史特征提取层
# -----------------------------------------------------------------------------
class UserEmbedding(Model):
    def __init__(self, h_param, news_embedding_matrix, labels_embedding, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 使用 tf.keras.layers.Embedding
        self.news_embedding = Embedding(
            len(news_embedding_matrix),
            output_dim=h_param["news_embedding_dim"],
            trainable=False,
            mask_zero=True,
            weights=[news_embedding_matrix])
        
        self.history_layer = GRU(units=h_param["gru_units"][0], dropout=0.2, return_sequences=True)
        self.high_score_layer = Dense(units=400, activation="selu",
                                      kernel_initializer=initializers.lecun_uniform())
        self.merge_news_layer = Dense(units=200, activation="selu",
                                      kernel_initializer=initializers.lecun_uniform())
        
        self.label_embedding = Embedding(
            len(labels_embedding),
            output_dim=h_param["user_label_dim"],
            trainable=False,
            mask_zero=True,
            weights=[labels_embedding])
            
        self.label_layer = Dense(units=h_param["label_dense_units"][0], activation="selu",
                                 kernel_initializer=initializers.lecun_uniform())
        self.mean_layer = Average()
        
        self.user_feature_layer = Dense(units=h_param["user_embedding"], activation="selu",
                                        kernel_initializer=initializers.lecun_uniform())

        self.bn = BatchNormalization()
        self.connect = Concatenate()

    def call(self, history_inputs, label_inputs):
        # 1. 处理浏览历史
        history_emb = self.news_embedding(history_inputs)
        history_bn = self.bn(history_emb)
        # 使用 tf.reduce_mean 替代复杂的 Average/GRU 逻辑做演示
        # 如果你原来是用 history_layer(GRU)，也可以换回 self.history_layer(history_bn)
        # 这里为了稳健性，先用 mean
        history_feature = tf.reduce_mean(history_bn, axis=1)

        # 2. 处理兴趣标签
        interesting_emb = self.label_embedding(label_inputs)
        interesting_bn = self.bn(interesting_emb)
        interesting_mean_out = self.mean_layer(interesting_bn)
        interesting_mean_out = tf.squeeze(interesting_mean_out, axis=1)
        
        # 3. 拼接
        connect_out2 = self.connect([history_feature, interesting_mean_out])
        user_feature_out = self.user_feature_layer(connect_out2)
        return user_feature_out

# -----------------------------------------------------------------------------
# 点击率预测模型
# -----------------------------------------------------------------------------
class UserClickProbModel(Model):
    def __init__(self, h_param, news_embedding_matrix, label_embedding_matrix, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.news_embedding = Embedding(
            len(news_embedding_matrix),
            output_dim=h_param["news_embedding_dim"],
            trainable=False,
            mask_zero=True,
            weights=[news_embedding_matrix])
        self.bn = BatchNormalization()
        
        h_param_fixed = h_param.copy()
        h_param_fixed["news_size"] = len(news_embedding_matrix)
        h_param_fixed["label_size"] = len(label_embedding_matrix)
        
        self.user_embedding = UserEmbedding(h_param_fixed, news_embedding_matrix, label_embedding_matrix)
        self.connect = Concatenate()
        self.dense_1 = Dense(units=h_param["click_dense_units"][0], activation="selu")
        self.dense_2 = Dense(units=h_param["click_dense_units"][1], activation="selu")

    def call(self, inputs):
        # inputs: [history, label, candidate]
        history_inputs, label_inputs, candidate_news = inputs[0], inputs[1], inputs[2]
        
        candidate_emb = self.news_embedding(candidate_news)
        candidate_emb = tf.squeeze(candidate_emb, axis=1)
        
        user_emb = self.user_embedding(history_inputs, label_inputs)
        
        candidate_bn = self.bn(candidate_emb)
        user_bn = self.bn(user_emb)
        
        connect_out = self.connect([candidate_bn, user_bn])
        dense_out = self.dense_1(connect_out)
        bn = self.bn(dense_out)
        dense_out = self.dense_2(bn)
        bn = self.bn(dense_out)
        return bn

# -----------------------------------------------------------------------------
# 构建模型
# -----------------------------------------------------------------------------
def get_wide_deep_model(h_params, news_embedding_matrix, labels_embedding_matrix):
    history_input = Input(shape=(h_params["user_history_size"],), name="history_input")
    label_input = Input(shape=(h_params["user_label_size"],), name="label_input")
    candidate_input = Input(shape=(1,), name="candidate_news_input")
    
    userClickProbModel = UserClickProbModel(h_params, news_embedding_matrix, labels_embedding_matrix)
    
    prob_out = userClickProbModel([history_input, label_input, candidate_input])
    output = Dense(units=1, activation="sigmoid", name="output")(prob_out)
    
    model = Model(inputs=[history_input, label_input, candidate_input], outputs=[output])
    model.compile(optimizer='adam', loss='binary_crossentropy')
    return model

# -----------------------------------------------------------------------------
# 排序入口函数
# -----------------------------------------------------------------------------
def rank_candidate(candidate_news_list, user_info):
    news_id2idx = get_val("NEWS_ID2IDX")
    word2idx = get_val(WORD2IDX)
    model = get_val("RANK_MODEL")
    
    # 1. 检查模型是否就绪
    if model is None:
        # 如果 main.py 加载模型失败，这里就会是 None
        print("【Warning】排序模型未就绪 (RANK_MODEL is None)，跳过排序，直接返回召回结果。")
        return candidate_news_list
        
    if not candidate_news_list or news_id2idx is None:
        return candidate_news_list

    # 2. 准备数据
    valid_candidates_ids = []
    candidate_indices = []
    for doc_id in candidate_news_list:
        if doc_id in news_id2idx:
            valid_candidates_ids.append(doc_id)
            candidate_indices.append(news_id2idx[doc_id])
    
    if not candidate_indices:
        return []
    
    batch_size = len(candidate_indices)
    
    # 构造 Input Tensor
    history_ids = user_info.get("history", [])
    history_indices = [news_id2idx.get(nid, 0) for nid in history_ids if nid in news_id2idx]
    history_indices = pad_sequences([history_indices], maxlen=50, padding='post')[0]
    batch_history = np.tile(history_indices, (batch_size, 1))
    
    labels = user_info.get("labels", [])
    label_indices = [word2idx.get(lbl, 0) for lbl in labels if lbl in word2idx]
    label_indices = pad_sequences([label_indices], maxlen=10, padding='post')[0]
    batch_labels = np.tile(label_indices, (batch_size, 1))
    
    batch_candidates = np.array(candidate_indices).reshape(-1, 1)
    
    # 3. 预测
    try:
        scores = model.predict([batch_history, batch_labels, batch_candidates], batch_size=64, verbose=0)
        scores = scores.flatten()
        
        # 4. 排序
        sorted_indices = np.argsort(-scores)
        ranked_ids = [valid_candidates_ids[i] for i in sorted_indices]
        return ranked_ids
    except Exception as e:
        print(f"排序预测出错: {e}")
        return candidate_news_list