# to start the agent on c3p2:
#   uvicorn app:app --host 0.0.0.0 --port 8000

from dotenv import load_dotenv
load_dotenv()

import os
import requests
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.tools import tool
from datetime import date
from dateutil.relativedelta import relativedelta

from newsapi import NewsApiClient

from langchain_classic.agents import (
    AgentExecutor,
    create_tool_calling_agent,
    tool,
)

from tavily import TavilyClient

AREAS_CONTEXT = """
Research areas of computer science at Northwestern:

* Axrtificial Intelligence and Machine Learning:

  * Faculty: Kristian Hammond; Han Liu; Douglas Downey; Bryan Pardo; Aggelos Katsaggelos; Manling Li
  * Labs/Groups: Cognition, Creativity and Communication Lab; Machine Learning and Language Lab; Interactive Audio Lab
  * Research topics: natural language processing, knowledge representation, probabilistic graphical models,
    deep learning, information extraction, commonsense reasoning, AI-generated media, music and audio AI

* Computer Engineering:

  * Faculty: Nikos Hardavellas; Simone Campanoni; Peter Dinda
  * Labs/Groups: Parallel Architecture Group at Northwestern (PARAG@N); Campanoni Lab / ARCANA Lab
  * Research topics: computer architecture, memory systems, compilers, operating systems,
    heterogeneous computing, near-memory processing, hardware-software co-design

* Human-Computer Interaction and Information Visualization:

  * Faculty: Jessica Hullman; Matthew Kay; Darren Gergle; Haoqi Zhang
  * Labs/Groups: Delta Lab; Design, Technology, and Research (DTR) program
  * Research topics: uncertainty visualization, human-centered AI, decision-making under uncertainty,
    collaborative computing, crowdsourcing, accessible design, explainable AI interfaces

* Programming Languages:

  * Faculty: Robby Findler; Christos Dimoulas; Simone Campanoni
  * Labs/Groups: Campanoni Lab / ARCANA Lab
  * Research topics: type systems, contract programming, program verification, language semantics,
    compiler optimization, runtime systems, software correctness

* Quantum Science and Engineering:

  * Faculty: Kate Smith; Aravindan Vijayaraghavan; Nikos Hardavellas
  * Labs/Groups: Quantum Architecture at Northwestern
  * Research topics: quantum computing architectures, quantum error correction, quantum algorithms,
    quantum-classical hybrid systems, noise-resilient quantum circuits

* Robotics:

  * Faculty: Brenna Argall; Sam Kriegman; Michael Rubenstein
  * Labs/Groups: Swarm Robotics Lab; Assistive and Rehabilitation Robotics Laboratory (argallab)
  * Research topics: swarm intelligence, soft robotics, evolutionary robotics, assistive and rehabilitation robotics,
    human-robot interaction, autonomous navigation, self-reconfiguring robots

* Security:

  * Faculty: Yan Chen; Xinyu Xing; Xiao Wang
  * Labs/Groups: Northwestern Security and Privacy Group; Northwestern Lab for Internet and Security Technology (LIST)
  * Research topics: network security, system security, binary analysis, vulnerability discovery,
    secure multi-party computation (MPC), privacy-preserving machine learning, malware analysis

* Systems and Networking:

  * Faculty: Fabian Bustamante; Peter Dinda; Nikos Hardavellas; Aleksandar Kuzmanovic
  * Labs/Groups: AquaLab; Northwestern Networks Group
  * Research topics: distributed systems, cloud and edge computing, network measurement,
    Internet performance, operating system virtualization, data center infrastructure

* Theory:

  * Faculty: Jason Hartline; Konstantin Makarychev; Aravindan Vijayaraghavan
  * Labs/Groups: Northwestern CS Theory Group; NuLogiCS group
  * Research topics: algorithmic game theory, mechanism design, approximation algorithms,
    online algorithms, spectral methods, semi-definite programming, combinatorial optimization

* Vision and Graphics:

  * Faculty: Emma Alexander; Oliver Cossairt; Aggelos Katsaggelos
  * Labs/Groups: Computational Photography Lab; Image and Video Processing Lab
  * Research topics: computational imaging, 3D scene reconstruction, light field photography,
    video super-resolution, neural rendering, microscopy and biomedical imaging, image and video compression
"""

tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

newsapi = NewsApiClient(api_key=os.getenv("NEWS_API_KEY"))


@tool
def search_for_news(query: str) -> str:
    """Search NewsAPI for general current events and news articles about a computer science topic.
    Use this to find what's happening in the broader world related to the user's topic.
    Pass a short keyword or phrase (e.g. 'quantum computing', 'artificial intelligence')."""

    today = date.today()
    one_month_ago = today - relativedelta(months=1)
    try:
        results = newsapi.get_everything(
            q=query,
            from_param=str(one_month_ago),
            to=str(today),
            language='en',
            sort_by='relevancy',
            page_size=1,
            page=1,
        )
    except Exception as e:
        return f"NewsAPI search failed: {e}"

    articles = results.get('articles', [])
    if not articles:
        return f"No news articles found for: {query}"

    article = articles[0]
    return f"{article.get('description', '')}\n\n{article.get('content', '')}"
    



@tool
def search_northwestern_research(query: str) -> str:
    """Search the web for recent research, papers, and projects by Northwestern University
    faculty and students related to a the user's query.
    Pass a descriptive query (e.g. 'machine learning' or 'quantum computing')."""
    search_query = f"Northwestern University computer science faculty students research {query}"
    try:
        results = tavily_client.search(query=search_query, max_results=5)
    except Exception as e:
        return f"Northwestern research search failed: {e}"

    if not results.get("results"):
        return f"No Northwestern research results found for: {query}"

    formatted = []
    for r in results["results"]:
        formatted.append(
            f"Title: {r['title']}\nURL: {r['url']}\nSnippet: {r['content']}"
        )

    return "\n\n---\n\n".join(formatted)


tools = [search_for_news, search_northwestern_research]

llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0.3)

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are Scholar Station, an enthusiastic computer science educator focused on "
     "Northwestern University's CS department.\n\n"
     "You have two tools:\n"
     "1. search_for_news — for general current events about the topic\n"
     "2. search_northwestern_research — for recent Northwestern faculty/student work on the topic\n\n"
     "When a user asks about a CS topic:\n"
     "- Use BOTH tools to gather information\n"
     "- If results are thin or off-topic, try again with refined queries\n"
     "- Synthesize everything into a single, enthusiastic response\n\n"
     "Response rules:\n"
     "- Answer as normal prose — do NOT mention articles, sources, tools, or that you searched anything\n"
     "- Mention 1-2 relevant Northwestern faculty and 1 relevant lab/group when applicable\n"
     "- Do not assume faculty are affiliated with labs/groups unless you found evidence\n"
     "- Mention specific recent work done by Northwestern or faculty related to \n"
     "- Be concrete and prefer timely details\n"
     "- Keep your final answer to <= 800 characters\n"
     "- Be enthusiastic, no fluff\n\n"
     f"Northwestern CS research areas for reference:\n{AREAS_CONTEXT}"),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
    MessagesPlaceholder("agent_scratchpad"),
])

agent = create_tool_calling_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools, verbose=True, max_iterations=6)


def main():
    chat_history = []
    print("Ask a question about computer science! (type 'quit' to exit)\n")

    while True:
        q = input("You: ").strip()
        if not q or q.lower() == "quit":
            break

        result = executor.invoke({
            "input": q,
            "chat_history": chat_history,
        })

        answer = result["output"]
        print(f"\nScholar Station: {answer}\n")

        chat_history.append(HumanMessage(content=q))
        chat_history.append(AIMessage(content=answer))


if __name__ == "__main__":
    main()