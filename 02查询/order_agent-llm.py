import os
from dotenv import load_dotenv
from langchain.agents import Tool, initialize_agent, AgentType
from langchain_community.chat_models import ChatOpenAI  # 替换为DeepSeek API
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from rich.console import Console

# 初始化控制台
console = Console()

# 加载环境变量
load_dotenv()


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


# ====================== 2. 配置远程DeepSeek模型 ======================
def load_deepseek_model():
    return ChatOpenAI(
        model="deepseek-chat",  # 或具体模型名称
        base_url="https://api.deepseek.com/v1",  # DeepSeek API 地址
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        temperature=0.1,
        max_tokens=512
    )



# ====================== 3. 配置Agent ======================
def initialize_custom_agent():
    llm = load_deepseek_model()

    general_qa = LLMChain(
        llm=llm,
        prompt=PromptTemplate(
            input_variables=["input"],
            template="请用简洁中文回答以下问题：\n问题：{input}\n回答："
        )
    )

    tools = [
        order_tool,
        Tool(
            name="GeneralQA",
            func=general_qa.run,
            description="用于回答所有不包含'ord-xxxx'订单号的通用问题"
        )
    ]

    agent = initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=3
    )
    return agent


# ====================== 4. 运行测试 ======================
if __name__ == "__main__":
    try:
        console.print("⚙️ 初始化Agent...", style="bold blue")
        agent = initialize_custom_agent()

        # 测试订单查询
        test_query = "请帮我查询我的订单ord-0001223的状态"
        console.print(f"\n🔍 测试输入: [bold yellow]{test_query}[/]")
        response = agent.run(test_query)
        console.print(f"📌 结果: [green]{response}[/]")

        # 交互模式
        console.print("\n💬 输入问题（输入'退出'结束）", style="bold green")
        while True:
            query = input("❓ 问题: ").strip()
            if query.lower() in ["退出", "quit"]:
                break
            if query:
                console.print(f"📚 回答: [bold cyan]{agent.run(query)}[/]")

    except Exception as e:
        console.print(f"❌ 系统错误: [red]{str(e)}[/]")
