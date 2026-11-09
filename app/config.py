"""全局配置类"""

from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # 必填,故意不给默认值。模型名是跟着账号走的,给一个默认值等于替学员猜:猜错不会在
    # 启动时报错,而是在第一次调模型时抛一个看不懂的上游 401。没有默认值,缺了就在启动
    # 时报 chat_model Field required,直接指向 .env。调优常量(top_k、步数、阈值这些)
    # 是另一类,它们该留在代码里带默认值。
    chat_model: str
    # 三组上游各自直连,不经网关。base_url 和 key 跟着账号走,所以和 chat_model 一样必填;
    # 嵌入和重排都在硅基流动、地址固定,给了默认值,只有 key 要填。
    chat_base_url: str
    chat_api_key: str
    embed_base_url: str = "https://api.siliconflow.cn/v1"
    embed_api_key: str
    rerank_base_url: str = "https://api.siliconflow.cn/v1"
    rerank_api_key: str

    # ch03 知识库检索
    embed_model_provider = "openai"
    embed_model: str = "BAAI/bge-m3"  # 上游真实名(无网关别名可用)
    milvus_uri: str = "http://134.175.135.230:19530"  # ch04: Lite → Standalone

    database_url: str = "mysql+asyncmy://root:Wjh1113@@localhost:3306/MewHelp-Agent"
    # ch04 混合检索 + 重排
    rerank_model: str = "BAAI/bge-reranker-v2-m3"  # 上游真实名
    recall_top_k: int = 50  # dense/BM25 各召回 Top-50
    rerank_top_k: int = 10  # 精排出 Top-10
    subquery_split: bool = True  # 一问多意图时按子句拆开各检索一遍再轮转合并(见 retrieval)
    rerank_min_score: float = 0.3  # 重排最高分低于此 → 检索证据低,拒答
    # ch06 意图识别模型配置(先求准:默认大模型;降级路仅种子,本章不实现运行时)
    intent_model: str = ""  # 意图识别模型名;空=回落 chat_model
    intent_small_model: str = ""  # 降级路小模型(种子,未接运行时)
    intent_mode: str = "accuracy"  # accuracy=只用大模型;cost=小模型判→低置信升级大模型(未实现)
    intent_conf_threshold: float = 0.6  # cost 模式升级阈值(种子)
    # ch07 会话上下文管理(滑窗 + 异步摘要)
    summary_trigger_messages: int = 30  # 距上次摘要新增满多少条触发后台任务
    context_window_turns: int = 8  # 摘要后保留原文的最近轮数(需求 5-10 取中)
    context_window_max_tokens: int = 3000  # 滑窗 token 上限(trim_messages 兜底)
    summary_model: str = ""  # 摘要模型,空=回落 chat_model

    evidence_confidence_threshold: float = 0.26
settings = Settings()