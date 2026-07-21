from pydantic import BaseModel
from typing import Literal

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import MessagesPlaceholder

from dotenv import load_dotenv
import requests
import os
load_dotenv()

AREAS_CONTEXT = """
Research areas of computer science:
- Artificial Intelligence and Machine Learning:
    - Faculty: Kristian Hammond; Han Liu; Douglas Downey
    - Labs/Groups: Cognition, Creativity and Communication Lab, Machine Learning and Language Lab
- Computer Engineering:
    - Faculty: Nikos Hardavellas; Simone Campanoni; Peter Dinda
    - Labs/Groups: Parallel Architecture Group at Northwestern
- Human-Computer Interaction and Information Visualization:
    - Faculty: Jessica Hullman; Matthew Kay; Darren Gergle
    - Labs/Groups: Delta Lab
- Programming Languages:
    - Faculty: Robby Findler; Christos Dimoulas; Simone Campanoni
    - Labs/Groups: Companion Lab
- Quantum Science and Engineering:
    - Faculty: Nikos Hardavellas; Kate Smith; Aravindan Vijayaraghavan
    - Labs/Groups: Quant Architecture
- Robotics:
    - Faculty: Brenna Argall; Sam Kriegman; Michael Rubenstein
    - Labs/Groups: Swarm Robotics Lab, Assistive and Rehabilitation Robotics Laboratory
- Security:
    - Faculty: Yan Chen; Xinyu Xing; Xiao Wang
    - Labs/Groups: Northwestern Security and Privacy Group, Northwestern Lab for Internet and Security Technology
- Systems and Networking:
    - Faculty: Fabian Bustamante; Peter Dinda; Nikos Hardavellas
    - Labs/Groups: AquaLab, Northwestern Networks Group
- Theory:
    - Faculty: Edith Elkind; Jason Hartline; Konstantin Makarychev
    - Labs/Groups: Northwestern CS Theory Group, NuLogiCS group
- Vision and Graphics:
    - Faculty: Emma Alexander; Oliver Cossairt; Aggelos Katsaggelos
"""

guardian_api_key = os.getenv("GUARDIAN_API_KEY")


class CurrentHappeningsTopic(BaseModel):
    keyword: str

topic_prompt = ChatPromptTemplate.from_messages([
    ("system",
    "Extract exactly ONE short keyword/phrase for what the user wants updates on. "
    "Always assume the domain is Computer Science and Northwestern CS.\n"
    "If the query uses a generic, non computer science term, rewrite it with 'computer' attached to it.\n"
    "DO NOT add words like: latest, developments, news, updates, current, world, happening(s).\n"
    "Return only the keyword."),
    ("user", "{query}")
])

topic_llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
topic_extractor = topic_prompt | topic_llm.with_structured_output(CurrentHappeningsTopic)


def search__for_news(query: str):
    find_article_url = "https://content.guardianapis.com/search"

    params = {
        "q": query,
        "type": "article",
        "order-by": "relevance",
        "page-size": 1,
        "api-key": guardian_api_key,
    }

    r = requests.get(find_article_url, params=params, timeout=30)
    r.raise_for_status()
    results = r.json()["response"]["results"]

    if not results:
        raise RuntimeError(f"No results found for query: {query!r}")

    article_id = results[0]["id"]
    title = results[0]["webTitle"]
    date_published = results[0]["webPublicationDate"]

    full_body_url = f"https://content.guardianapis.com/{article_id}"
    params = {
        "show-fields": "bodyText",
        "api-key": guardian_api_key,
    }
    r = requests.get(full_body_url, params=params, timeout=30)
    r.raise_for_status()
    content = r.json()["response"]["content"]
    fields = content.get("fields", {})
    body_text = fields.get("bodyText")

    return date_published, title, body_text

class CurrentHappeningsResponse(BaseModel):
    output: str


output_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a computer science educator. "
     "Answer the user's question using the provided articles.\n"
     "Rules:\n"
    #  "- Only include information supported by the article text provided below\n"
     "- Answer as normal prose\n"
     "- Do NOT mention articles, sources, or that you read anything\n"
     "- Prefer concrete, timely details\n"
     "- Mention 1-2 relevant faculty and 1 relevant labs/groups (if there are any in the context)\n"
     "- Mention specifc recent work published by relevant faculty at Northwestern University\n"
     "- Do not assume that mentioned faculty are affiliated with or work in the mentioned groups/labs\n"
      "- The faculty/labs/groups portion must be concise\n"
     "- Output must be <= 800 characters total\n"
     "- Be enthusiastic\n"
     "- No fluff"),
     MessagesPlaceholder("history"),
    ("user",
     "User asked: {user_query}\n\n"
     "Research areas context:\n{areas_context}\n\n"
     "General CS article title: {title}\n\n"
     "General CS article body:\n{body}\n\n")
])

output_llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0.3)
output_chain = output_prompt | output_llm.with_structured_output(CurrentHappeningsResponse)


from langchain_core.messages import HumanMessage, AIMessage

def main():
    history = []

    while True:
        q = input("\nAsk a CS question (or type 'quit'): ").strip()
        if not q or q.lower() == "quit":
            break

        topic = topic_extractor.invoke({"query": q})
        print("topic: ", topic.keyword)

        date_published, title, body = search__for_news(f"{topic.keyword} computer science")

        print("Guardian Article Title: ", title)
        print("\nGuardian Article Body Text: ", body)

        resp = output_chain.invoke({
            "user_query": q,
            "title": title,
            "body": body,
            "areas_context": AREAS_CONTEXT,
            "history": history
        })
        answer = resp.output

        print("\nOutput to user: ", answer)

        history.append(HumanMessage(content=q))
        history.append(AIMessage(content=answer))

if __name__ == "__main__":
    main()