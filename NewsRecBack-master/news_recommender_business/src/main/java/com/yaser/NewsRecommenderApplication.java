package com.yaser;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.boot.autoconfigure.jdbc.DataSourceAutoConfiguration; // 新增导入

// 排除数据源自动配置，避免Spring Boot找关系型数据库
@SpringBootApplication(exclude = {DataSourceAutoConfiguration.class})
public class NewsRecommenderApplication {
    public static void main(String[] args) {
        SpringApplication.run(NewsRecommenderApplication.class, args);
    }
}