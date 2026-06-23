"""
配置中心 —— Agent 所有行为的控制参数集中在这里。

Agent 开发的第一个难点：参数调优。
同样的代码，chunk_size 从 500 改成 1000，Agent 的回答质量可能天差地别。
把所有可调参数集中在此，方便你后期实验对照。
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# 加载 .env 文件中的环境变量
load_dotenv()

# ============================================================
# 项目路径
# ============================================================
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
VECTOR_DB_DIR = PROJECT_ROOT / "vector_db"

# ============================================================
# DeepSeek API 配置（兼容 OpenAI 格式）
# ============================================================
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

def get_api_key():
    """延迟检查 API Key，只在真正需要时才报错"""
    if not DEEPSEEK_API_KEY:
        raise ValueError(
            "未找到 DEEPSEEK_API_KEY！\n"
            "请在 .env 文件中设置: DEEPSEEK_API_KEY=sk-..."
        )
    return DEEPSEEK_API_KEY

# 模型选择：
# - deepseek-chat:     DeepSeek-V3，性价比最高的日常模型
# - deepseek-reasoner: DeepSeek-R1，深度推理，适合复杂任务
MODEL_NAME = os.getenv("MODEL_NAME", "deepseek-v4-flash")

# LLM 参数
TEMPERATURE = 0.5          # 0=确定性，1=创造性。Agent 需要一定确定性来正确调用工具
MAX_TOKENS = 4096          # 单次回复最大 token 数

# ============================================================
# Embedding 模型配置
# ============================================================
# all-MiniLM-L6-v2: 384维，轻量快速，免费本地运行
# 首次运行会自动下载模型（约 80MB）
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# HuggingFace 镜像（国内用户需要）
# sentence-transformers 底层从 huggingface.co 下载模型
# 设置此变量可使用国内镜像加速
HF_ENDPOINT = os.getenv("HF_ENDPOINT", "https://hf-mirror.com")
if HF_ENDPOINT:
    os.environ["HF_ENDPOINT"] = HF_ENDPOINT

# ============================================================
# 文档分块参数
# ============================================================
# 这是 RAG 最关键的超参数之一：
# - 太小（200）：语义碎片化，检索到的片段缺乏上下文
# - 太大（2000）：一个 chunk 包含太多无关内容，降低检索精度
# - 1000 + 200 overlap 是经过大量实践验证的平衡点
CHUNK_SIZE = 1000            # 每个文本块的最大字符数
CHUNK_OVERLAP = 200          # 相邻块之间的重叠字符数（保留上下文连续性）

# ============================================================
# 检索参数
# ============================================================
RETRIEVAL_K = 4              # 每次检索返回的最相关片段数
# 为什么是 4？
# - 太少（1-2）：可能漏掉关键信息
# - 太多（8-10）：噪声增加，且消耗大量 token
# - 4 是实践中常用的默认值，适合 Claude 的上下文窗口

# ============================================================
# Agent 参数
# ============================================================
MAX_AGENT_ITERATIONS = 10    # Agent 最多执行多少轮"思考-行动"
# 这个参数直接体现 Agent 的核心难点：
# 设太小 → 复杂问题没推理完就被截断
# 设太大 → Agent 可能陷入循环（反复调同一个工具却得不到满意结果）
# 10 是 LangChain 的默认值，对学习阶段合适

AGENT_VERBOSE = True         # 是否打印 Agent 思考过程（学习期强烈建议 True）

# ============================================================
# 角色扮演 Agent 参数 (Phase 7)
# ============================================================
RP_TEMPERATURE = 0.8          # 角色扮演需要更高创造性（QA 用 0.5）
RP_MAX_TOKENS = 2048          # 角色单次回复最大 token
RP_MAX_TOKEN_LIMIT = 6000     # RP 对话 token 预算（比 QA 宽松，无工具调用）
RP_MEMORY_K = 4               # 每轮检索的角色记忆条数
RP_MIN_INPUT_FOR_MEMORY = 4   # 用户输入少于这个字数时跳过记忆检索
RP_MAX_CONTEXT_CHARS = 800    # dynamic_context 最大字符数

# ============================================================
# 对话记忆参数
# ============================================================
MAX_TOKEN_LIMIT = 4000       # 记忆缓冲区的最大 token 数
# 这是记忆管理的核心难点：
# Claude 上下文窗口有限（Sonnet 约 200K），但每轮对话、检索结果、
# 工具输出都在消耗 token。必须控制记忆大小，否则几轮对话后 agent 就"忘"了

# ============================================================
# Web 搜索参数
# ============================================================
WEB_SEARCH_RESULTS = 3       # 每次网页搜索返回的结果数

# 确保必要目录存在
DATA_DIR.mkdir(exist_ok=True)
VECTOR_DB_DIR.mkdir(exist_ok=True)
