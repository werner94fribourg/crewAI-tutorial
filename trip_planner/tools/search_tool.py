from langchain.tools import Tool
from pydantic import BaseModel
import os
import json
import requests

# Input schema — must be a class inheriting from pydantic.BaseModel
class SearchInput(BaseModel):
    query: str

# Function — argument names must exactly match schema
def search_internet(query: str) -> str:
    """
    Searches the internet with Google Serper and returns 4 relevant results.
    """
    top_results_to_return = 4
    url = "https://google.serper.dev/search"
    payload = json.dumps({"q": query})
    headers = {
        "X-API-KEY": os.environ.get("SERPER_API_KEY", ""),
        "content-type": "application/json"
    }

    try:
        response = requests.post(url, headers=headers, data=payload)
        response_data = response.json()
    except Exception as e:
        return f"Error calling Serper API: {e}"

    if "organic" not in response_data:
        return "Sorry, I couldn't find anything. Check your Serper API key."

    results = response_data["organic"]
    string = []
    for result in results[:top_results_to_return]:
        try:
            string.append("\n".join([
                f"Title: {result['title']}",
                f"Link: {result['link']}",
                f"Snippet: {result['snippet']}",
                "-----------------"
            ]))
        except KeyError:
            continue
    return "\n".join(string)

# Create the LangChain Tool — args_schema must be the class itself
search_internet_tool = Tool.from_function(
    func=search_internet,
    name="search_internet",
    description="Searches the internet and returns summarized results.",
    args_schema=SearchInput
)
