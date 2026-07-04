import os
import requests
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.prebuilt import create_react_agent 

load_dotenv()

WEATHERSTACK_API_KEY = os.getenv("WEATHERSTACK_API_KEY")


@tool
def get_weather_data(city: str) -> str:
    """Get the current weather data for a given city."""
    url = f'https://api.weatherstack.com/current?access_key={WEATHERSTACK_API_KEY}&query={city}'
    response = requests.get(url)
    return str(response.json())


class SmartAgent:
    def __init__(self):
        print("Initializing Agent....")
        self.groq_key = os.getenv("GROQ_API_KEY")
        self.search_tool = DuckDuckGoSearchRun()

        # ✅ valid Groq model name (openai/gpt-oss-20b does NOT exist on Groq)
        self.llm = ChatGroq(
            model="openai/gpt-oss-20b",
            temperature=0,
            api_key=self.groq_key,
        )

        # ✅ plain string system prompt — compatible with langgraph's create_react_agent
        system_prompt = (
            "You are a helpful AI assistant with access to a web search tool "
            "and a weather tool. Use them to answer user questions accurately. "
            "Always reason step by step before giving a final answer."
        )

        # ✅ create_react_agent from langgraph.prebuilt — correct function & args
        self.agent = create_react_agent(
            model=self.llm,
            tools=[self.search_tool, get_weather_data],
            prompt=system_prompt,
        )
        print("Agent is ready!")

    def run_query(self, user_input: str) -> str:
        print(f"Thinking about: '{user_input}'....")
        response = self.agent.invoke(
            {"messages": [{"role": "user", "content": user_input}]}
        )
        return response["messages"][-1].content


if __name__ == "__main__":
    my_agent = SmartAgent()
    answer = my_agent.run_query("Find the capital of Uttar Pradesh, and its current weather.")
    print("\nFinal Answer:", answer)