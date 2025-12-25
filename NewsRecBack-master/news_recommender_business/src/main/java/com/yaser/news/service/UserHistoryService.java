package com.yaser.news.service;

import com.yaser.news.dataEntity.UserHistory;
import com.yaser.news.repository.UserHistoryRepository;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;
import org.springframework.web.client.RestTemplate;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpHeaders;
import org.springframework.http.MediaType;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.stream.Collectors;

@Slf4j
@Service
public class UserHistoryService {
    private final UserHistoryRepository userHistoryRepository;
    private final ExecutorService executorService = Executors.newFixedThreadPool(5);
    private final RestTemplate restTemplate = new RestTemplate();

    @Autowired
    public UserHistoryService(UserHistoryRepository userHistoryRepository) {
        this.userHistoryRepository = userHistoryRepository;
    }

    /**
     * 添加浏览历史，并触发实时推荐更新
     */
    public void addUserHistory(long uid, String newsId) {
        // 1. 保存历史到 MongoDB (对应你的 UserHistory 结构：一条浏览记录是一行数据)
        // 只有当该条历史不存在时才插入（防止刷新页面重复记录）
        if (!userHistoryRepository.existsByUidAndNewsId(uid, newsId)) {
            UserHistory history = new UserHistory();
            history.setUid(uid);
            history.setNewsId(newsId);
            history.setBrowseTime(System.currentTimeMillis());
            userHistoryRepository.save(history);

            // 2. 异步触发 Python 推荐
            triggerRealTimeRecommendation(uid);
        }
    }

    private void triggerRealTimeRecommendation(long uid) {
        executorService.submit(() -> {
            try {
                // 1. 从数据库查出该用户的所有浏览历史 ID
                List<UserHistory> allHistory = userHistoryRepository.findAllByUid(uid);
                
                // 提取 newsId 列表
                List<String> historyIds = allHistory.stream()
                        .map(UserHistory::getNewsId)
                        .collect(Collectors.toList());

                // 2. 构造请求参数
                String pythonApiUrl = "http://127.0.0.1:5000/setUserRecommenderList";
                
                Map<String, Object> requestMap = new HashMap<>();
                requestMap.put("userId", String.valueOf(uid));
                requestMap.put("history", historyIds); // 发送完整的历史ID列表
                requestMap.put("labels", new ArrayList<>()); 
                requestMap.put("highNews", new ArrayList<>());

                HttpHeaders headers = new HttpHeaders();
                headers.setContentType(MediaType.APPLICATION_JSON);

                HttpEntity<Map<String, Object>> request = new HttpEntity<>(requestMap, headers);

                // 3. 发送请求
                log.info("触发用户 {} 的实时推荐更新 (历史数: {})...", uid, historyIds.size());
                restTemplate.postForEntity(pythonApiUrl, request, String.class);

            } catch (Exception e) {
                log.error("实时推荐触发失败: " + e.getMessage());
            }
        });
    }
}