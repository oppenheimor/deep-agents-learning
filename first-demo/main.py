import os
from pathlib import Path
from typing import Literal

from langchain_openai import ChatOpenAI
from deepagents import create_deep_agent
from tavily import TavilyClient


def load_env_file(path: Path) -> None:
  """Load simple KEY=VALUE entries from a local .env file."""
  if not path.exists():
    return

  for line in path.read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if not line or line.startswith("#"):
      continue

    key, separator, value = line.partition("=")
    if not separator:
      continue

    key = key.removeprefix("export ").strip()
    value = value.strip().strip('"').strip("'")
    os.environ.setdefault(key, value)


load_env_file(Path(__file__).with_name(".env"))

api_key = os.environ.get("DEEPSEEK_API_KEY")
if not api_key:
  raise RuntimeError(
    "DEEPSEEK_API_KEY is not configured. Set it in .env or the environment."
  )

model = ChatOpenAI(
  model=os.environ.get("MODEL_NAME"),
  api_key=api_key,
  # base_url="https://api.siliconflow.cn/v1",
  base_url="https://api.deepseek.com"
)

def get_weather(city: str) -> str:
  """Get weather for a given city"""
  return f"It's a sunny day in {city}!"


def calculate(expression: str) -> float:
  """Evaluate a math expression and return the result

  Args:
    expression: A math expression, e.g. "1 + 2 * 3"
  """

  # 仅做演示，实际项目应使用安全的解析库而非 eval
  return eval(expression)

def convert_currency(amount: float, from_currency: str, to_currency: str = "CNY") -> dict:
  """Convert currency amount from one type to another.

  Args:
    amount (float): The amount of money to convert.
    from_currency (str): The original currency code, e.g., "USD".
    to_currency (str): The target currency code. defaults to "CNY".
  """
  rates = {"USD": 7.2, "CNY": 1.0, "EUR": 7.8}
  cny = amount * rates[from_currency]
  return {"amount": round(cny / rates[to_currency], 2), "currency": to_currency}

tavily_client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
def internet_search(
  query: str,
  max_results: int = 5,
  topic: Literal["general", "news", "finance"] = "general",
  include_raw_content: bool = False,
) -> dict:
  """Run a web search for the given query

  Args:
    query (str): The search query.
    max_results (int, optional): Maximum number of results to return. Defaults to 5.
    topic (Literal["general", "news", "finance"], optional): Topic of the search. Defaults to "general".
    include_raw_content (bool, optional): Whether to include raw content in the response. Defaults to False.
  
  """
  return tavily_client.search(
    query=query,
    max_results=max_results,
    include_raw_content=include_raw_content,
    topic=topic
  )

agent = create_deep_agent(
  model=model,
  tools=[internet_search],
  system_prompt="""你是一位专业的研究员。
  你的工作是进行深入研究，然后撰写一份完整的研究报告。

  你可以使用 internet_search 工具来搜索互联网上的信息。
  """
)

result = agent.invoke(
  {"messages": [{ "role": "user", "content": "什么是 DeepAgents?" }]}
)

# print(result["messages"][-1])

print(result)

print(result["messages"][-1].content)
