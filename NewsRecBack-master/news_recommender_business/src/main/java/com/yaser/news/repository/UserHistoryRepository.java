package com.yaser.news.repository;

import com.yaser.news.dataEntity.UserHistory;
import org.springframework.data.mongodb.repository.MongoRepository;
import java.util.List;

public interface UserHistoryRepository extends MongoRepository<UserHistory, Long> {

    void deleteAllByUidAndNewsId(long uid, String newsId);

    boolean existsByUidAndNewsId(long uid, String newsId);

    int countByUid(long uid);

    // 【新增】根据uid查询所有历史记录，用于发给Python做推荐
    List<UserHistory> findAllByUid(long uid);
}