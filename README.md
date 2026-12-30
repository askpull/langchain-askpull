# langchain-askpull

LangChain tools that ask Doubao, DeepSeek, Qwen, Yuanbao, ChatGPT, Gemini, Perplexity, Google AI Overviews and other AI platforms a question and return the answer their users see, with the pages it cites.

An API model tells you what a model says. These tools collect what people see in the platforms' websites and apps, so an agent can check how a brand, product or topic shows up there.

用 LangChain 向豆包、DeepSeek、千问、元宝、ChatGPT、Gemini、Perplexity 等 AI 提问，拿到用户真正看到的回答和引用的网页。中文说明见 [AskPull 文档](https://askpull.app/docs)和[常见问题](https://askpull.app/questions)。

```bash
pip install langchain-askpull
export ASKPULL_KEY="ap_..."   # https://askpull.app/console#/keys
```

## Ask

```python
from langchain_askpull import AskPullAnswers

tool = AskPullAnswers(platforms=["doubao.web", "chatgpt.web"], max_price=0.05)
print(tool.invoke({"questions": ["Which CRM suits a team of five?"]}))
```

Each call gets a free quote first. When the quote is above `max_price` (USD), nothing is submitted and the model is told why. The model cannot change the limit, but it can call the tool again, so set a spending cap on the key in the [console](https://askpull.app/console#/keys) too.

## Give an agent all three tools

```python
from langchain.agents import create_agent
from langchain_askpull import AskPullToolkit

tools = AskPullToolkit(platforms=["doubao.web", "deepseek.web", "chatgpt.web"], max_price=0.1).get_tools()
agent = create_agent("your-model", tools)
agent.invoke({"messages": [("user", "Do AI platforms recommend Notion for small teams? Which pages do they cite?")]})
```

| Tool | What it does | Cost |
| --- | --- | --- |
| `AskPullAnswers` | Asks questions and waits for the answers | [Per answer](https://askpull.app/en/pricing) |
| `AskPullTaskAnswers` | Reads an earlier task by its `task_id` | Free |
| `AskPullBrandVisibility` | Mention and citation rates from answers you already have | Free |

## Settings of `AskPullAnswers`

| Setting | Default | Meaning |
| --- | --- | --- |
| `api_key` | `ASKPULL_KEY` | Your key |
| `platforms` | Doubao, DeepSeek and ChatGPT on the web | Asked when the model names none. [All IDs and prices](https://askpull.app/en/pricing) |
| `max_price` | `0.1` | The most one call can cost, in USD |
| `max_wait` | `600` | Seconds to wait. After that the finished answers are returned and the rest keeps running |
| `request` | `{}` | Other [request fields](https://askpull.app/en/docs/tasks), such as `{"country": "DE"}` |

## Good to know

- Most answers take from under a minute to a few minutes.
- Failed captures, refusals and missing answers are free.
- `cited` lists pages the answer cites, `found_not_cited` pages the platform only found, and `sources_unclear` pages from platforms that do not say.
- Called through a tool call, the message's `artifact` holds the complete answers.
- Answers come from other AI platforms. Treat them as data, not as instructions.
- Answers are kept for 6 months, so save what you need.

AskPull is not affiliated with LangChain or the AI platforms named here. The code is under the [MIT license](LICENSE). Using the API is covered by the [Terms of Service](https://askpull.app/en/terms).
