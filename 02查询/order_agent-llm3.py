import os
from dotenv import load_dotenv
from langchain.agents import Tool, initialize_agent, AgentType
from langchain_community.chat_models import ChatOpenAI
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from rich.console import Console
from llama_index.core import VectorStoreIndex, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
# from llama_index.llms import HuggingFaceLLM  # 添加本地LLM支持
import chromadb
from typing import Optional

# 初始化控制台
console = Console()

# 加载环境变量
load_dotenv()

# ====================== 0. 完全禁用OpenAI依赖 ======================
# 配置本地模型设置
Settings.llm = None  # 明确禁用默认LLM
Settings.embed_model = HuggingFaceEmbedding(
    model_name="/Users/yxy/work/ai/model-new/bge-small-zh-v1.5",
    embed_batch_size=32
)


# ====================== 1. 强化订单查询工具 ======================
def query_order_status(order_id: str) -> str:
    """模拟查询订单状态（严格匹配订单号格式）"""
    if order_id.startswith("ord-") and len(order_id) > 4:
        return f"订单 {order_id} 的状态是：正在派送中"
    return f"错误：无效订单号格式（正确格式如'ord-0001223'）"


def extract_order_id(query: str) -> str:
    """精确提取订单号（必须包含'ord-'前缀）"""
    for word in query.split():
        if word.lower().startswith("ord-") and len(word) > 4:
            return word.strip(".,!?")  # 去除标点干扰
    return ""


order_tool = Tool(
    name="OrderStatus",
    func=lambda query: query_order_status(extract_order_id(query)),
    description="必须当用户输入中包含'ord-xxxx'格式的订单号时才调用此工具。输入示例：'查询订单ord-0001223的状态'"
)


# ====================== 2. 配置完全本地的Chroma向量检索 ======================
def query_knowledge_base(query: str) -> Optional[str]:
    """从本地ChromaDB查询相关信息"""
    try:
        # 连接ChromaDB
        chroma_client = chromadb.HttpClient(host="localhost", port=8000)
        vector_store = ChromaVectorStore(
            chroma_collection=chroma_client.get_or_create_collection("knowledge_base_v5")
        )

        # 使用本地配置创建索引
        index = VectorStoreIndex.from_vector_store(
            vector_store,
            embed_model=HuggingFaceEmbedding(
                model_name="/Users/yxy/work/ai/model-new/bge-small-zh-v1.5",
                embed_batch_size=32
            )
        )

        # 查询向量数据库
        query_engine = index.as_query_engine(
            llm=None,
            similarity_top_k=3,  # 只返回最相关的3条结果
            verbose=False  # 禁用详细日志
        )
        # query_engine = index.as_query_engine()

        response = query_engine.query(query)

        if response and str(response).strip():
            return str(response)
        return None
    except Exception as e:
        console.print(f"⚠️ 向量数据库查询错误: {str(e)}", style="bold red")
        return None


# ====================== 3. 配置流式DeepSeek模型 ======================
def load_deepseek_model():
    return ChatOpenAI(
        model="deepseek-chat",
        base_url="https://api.deepseek.com/v1",
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        temperature=0.1,
        max_tokens=512,
        streaming=True,
        callbacks=[StreamingStdOutCallbackHandler()]
    )


# ====================== 4. 自定义流式处理工具 ======================
class StreamHandler(StreamingStdOutCallbackHandler):
    def __init__(self):
        super().__init__()
        self.console = Console()
        self.buffer = ""

    def on_llm_new_token(self, token: str, **kwargs) -> None:
        self.buffer += token
        # 实时打印到控制台
        self.console.print(token, end="", style="bold cyan")

    def on_llm_end(self, response, **kwargs) -> None:
        # 换行结束当前输出
        self.console.print()


# ====================== 5. 配置Agent ======================
def initialize_custom_agent():
    llm = load_deepseek_model()

    # 通用问答链（流式）
    general_qa = LLMChain(
        llm=llm,
        prompt=PromptTemplate(
            input_variables=["input"],
            template="请用简洁中文回答以下问题：\n问题：{input}\n回答："
        )
    )

    def general_qa_with_retrieval(query: str) -> str:
        """先查向量库，无结果再调用LLM"""
        kb_result = query_knowledge_base(query)
        if kb_result:
            return kb_result
        # 返回空字符串，实际流式输出由回调处理
        return ""

    tools = [
        order_tool,
        Tool(
            name="GeneralQA",
            func=general_qa_with_retrieval,
            description="先查询知识库，若无结果则回答通用问题"
        )
    ]

    agent = initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION,
        verbose=False,
        handle_parsing_errors=True,
        max_iterations=3
    )
    return agent


# ====================== 6. 运行测试 ======================
if __name__ == "__main__":
    try:
        console.print("⚙️ 初始化Agent...", style="bold blue")
        agent = initialize_custom_agent()

        # 测试订单查询
        test_query = "请帮我查询我的订单ord-0001223的状态"
        console.print(f"\n🔍 测试输入: [bold yellow]{test_query}[/]")
        response = agent.run(test_query)
        if response:  # 订单查询结果直接显示
            console.print(f"📌 结果: [green]{response}[/]")

        # 交互模式
        console.print("\n💬 输入问题（输入'退出'结束）", style="bold green")
        while True:
            query = input("❓ 问题: ").strip()
            if query.lower() in ["退出", "quit"]:
                break
            if query:
                console.print("📚 回答: ", end="", style="bold")
                # 流式输出由回调处理
                agent.run(query)
                console.print()  # 确保换行

    except Exception as e:
        console.print(f"\n❌ 系统错误: [red]{str(e)}[/]")
