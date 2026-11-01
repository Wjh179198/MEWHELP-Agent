"""全局配置类"""

from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ch03 知识库检索
    embed_model_provider = "openai"
    embed_model: str = "BAAI/bge-m3"  # 上游真实名(无网关别名可用)
    milvus_uri: str = "http://134.175.135.230:19530"  # ch04: Lite → Standalone


settings = Settings()