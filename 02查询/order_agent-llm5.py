import os
from dotenv import load_dotenv
from langchain.agents import Tool, initialize_agent, AgentType
from langchain_community.chat_models import ChatOpenAI
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from rich.console import Console
from llama_index.core import VectorStoreIndex, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import chromadb
from typing import Optional, Dict, Any
from pprint import pformat

# 初始化控制台
console = Console()

# 加载环境变量
load_dotenv()

# ====================== 配置设置 ======================
Settings.llm = None
Settings.embed_model = HuggingFaceEmbedding(
    model_name="/Users/yxy/work/ai/model-new/bge-small-zh-v1.5",
    embed_batch_size=32
)


# ====================== 强化订单查询工具 ======================
def query_order_status(order_id: str) -> str:
    if order_id.startswith("ord-") and len(order_id) > 4:
        return f"订单 {order_id} 的状态是：正在派送中"
    return f"错误：无效订单号格式（正确格式如'ord-0001223'）"


def extract_order_id(query: str) -> str:
    for word in query.split():
        if word.lower().startswith("ord-") and len(word) > 4:
            return word.strip(".,!?")
    return ""


order_tool = Tool(
    name="OrderStatus",
    func=lambda query: query_order_status(extract_order_id(query)),
    description="必须当用户输入中包含'ord-xxxx'格式的订单号时才调用此工具"
)


# ====================== 优化后的知识库查询 ======================
def query_knowledge_base(query: str) -> Optional[Dict[str, Any]]:
    try:
        chroma_client = chromadb.HttpClient(host="localhost", port=8000)
        vector_store = ChromaVectorStore(
            chroma_collection=chroma_client.get_or_create_collection("knowledge_base_v5")
        )

        index = VectorStoreIndex.from_vector_store(
            vector_store,
            embed_model=HuggingFaceEmbedding(
                model_name="/Users/yxy/work/ai/model-new/bge-small-zh-v1.5",
                embed_batch_size=32
            )
        )

        query_engine = index.as_query_engine(
            llm=None,
            similarity_top_k=3,
            verbose=False,
            response_mode="no_text"
        )

        response = query_engine.query(query)

        # 检查是否有有效响应内容
        if response and hasattr(response, 'source_nodes') and response.source_nodes:
            best_match = response.source_nodes[0]
            result = {
                "content": best_match.node.get_content(),
                "metadata": best_match.node.metadata or {},
                "score": best_match.score,
                "source": best_match.node.metadata.get("file_name", "未知文件") if hasattr(best_match.node,
                                                                                       'metadata') else "未知文件"
            }
            return result
        return None
    except Exception as e:
        console.print(f"⚠️ 向量数据库查询错误: {str(e)}", style="bold red")
        return None


# ====================== 配置DeepSeek模型 ======================
def load_deepseek_model():
    return ChatOpenAI(
        model="deepseek-chat",
        base_url="https://api.deepseek.com/v1",
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        temperature=0.1,
        streaming=True,
        callbacks=[StreamingStdOutCallbackHandler()]
    )


# ====================== 自定义流式处理工具 ======================
class StreamHandler(StreamingStdOutCallbackHandler):
    def __init__(self):
        super().__init__()
        self.console = Console()
        self.buffer = ""

    def on_llm_new_token(self, token: str, **kwargs) -> None:
        self.buffer += token
        self.console.print(token, end="", style="bold cyan")

    def on_llm_end(self, response, **kwargs) -> None:
        self.console.print()


# ====================== 配置Agent ======================
def initialize_custom_agent():
    llm = load_deepseek_model()

    def general_qa_with_retrieval(query: str) -> str:
        kb_result = query_knowledge_base(query)
        if kb_result:
            # 格式化输出检索信息
            source_info = (
                f"\n\n[来源文件]: {kb_result['source']}\n"
                f"[相似度]: {kb_result['score']:.4f}\n"
                f"[相关度最高的内容]:\n{kb_result['content']}"
            )
            return source_info
        return "暂无相关信息"

    tools = [
        order_tool,
        Tool(
            name="GeneralQA",
            func=general_qa_with_retrieval,
            description="查询知识库，若无结果则返回'暂无相关信息'"
        )
    ]

    agent = initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION,
        verbose=False,
        handle_parsing_errors=True,
        max_iterations=3,
        early_stopping_method="generate"
    )
    return agent


# ====================== 运行测试 ======================
if __name__ == "__main__":
    try:
        console.print("⚙️ 初始化Agent...", style="bold blue")
        agent = initialize_custom_agent()

        # 测试订单查询
        test_query = "请帮我查询我的订单ord-0001223的状态"
        console.print(f"\n🔍 测试输入: [bold yellow]{test_query}[/]")
        response = agent.run(test_query)
        if response:
            console.print(f"📌 结果: [green]{response}[/]")

        # 测试知识库查询 - 阿马尔球鞋
        test_query = "阿马尔球鞋有什么特点？"
        console.print(f"\n🔍 测试输入: [bold yellow]{test_query}[/]")
        response = agent.run(test_query)
        if response:
            console.print(f"📌 结果: [green]{response}[/]")

        # 测试知识库查询 - 已知不存在的内容
        test_query = "哈哇滋滋滋的产品特性是什么？"
        console.print(f"\n🔍 测试输入: [bold yellow]{test_query}[/]")
        response = agent.run(test_query)
        if response:
            console.print(f"📌 结果: [green]{response}[/]")

        # 交互模式
        console.print("\n💬 输入问题（输入'退出'结束）", style="bold green")
        while True:
            query = input("❓ 问题: ").strip()
            if query.lower() in ["退出", "quit"]:
                break
            if query:
                console.print("📚 回答: ", end="", style="bold")
                agent.run(query)
                console.print()

    except Exception as e:
        console.print(f"\n❌ 系统错误: [red]{str(e)}[/]")
