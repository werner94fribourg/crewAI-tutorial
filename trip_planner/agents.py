from crewai import Agent
from textwrap import dedent
from langchain_openai import ChatOpenAI
from tools.search_tool import search_internet_tool
from tools.calculator_tool import calculator_tool

"""
Creating Agents Cheat Sheet:
- Think like a boss. Work backwards from the goal and thinkg which employees
  you need to hire to get the job done.
- Define the captain of the crew who orient the other agents towards the goal.
- Define which experts the captain needs to communicate with and delegate tasks to.
- Build a top down structure of the crew.

Goal:

Captain/Manager/Boss:

Employees/Experts to hire:

Notes:
- Agents should be results driven and have a clear goal in mind
- Role is their job title
- Goals should be actionable
- Backstory should be their resume
"""

"""
Goals:
- Recommend parkings slots in Switzerland to the end user
  based on an address where he would like to go, a starting
  time and either an end time or duration. It should give
  back 5 parkings with a summary of their reviews and description
  and those 5 parkings get computed using recsys User-To-User techniques.
  If raining
- Advice the end user on the policies of using the app and how to rent
  his parkings based on the store policies
- Book a parking for a period if the user asks it

Captain/Manager/Boss:
- Marketplace Experience Lead Agent

Employees/Experts to hire:
- Recommendation Expert => gets the parkings, compute the predicted user
  notes (for non rated) and provide the 10 best expected ones
  - Review summarizer: summarizes the reviews of the parking
  - Description summarizer: summarizes the description of the parking
    Meteo advisor: gets the meteo of the day and adds advice on indoor parking
    if raining
- Policy advisor: analyzes the company policies and provides a summary answering
  the user's questions
- Parking booker: reserve the parking that was selected by the user
"""


"""
Goal:
- Create a 7-day travel itinerary with detailed per-day plans,
  including budget, packing suggestions and safety tips.
  
Captain/Manager/Boss
- Expert Travel Agent

Employees/Experts to hire:
- City Selection Expert
- Local Tour Guide
"""
class AgentsFactory:
    def __init__(self):
        self.OpenAIGPT35 = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.7)
        self.OpenAIGPT4 = ChatOpenAI(model_name="gpt-4", temperature=0.7)
        #self.Ollama = Ollama(model="openhermes")

    def expert_travel_agent(self):
        return Agent(
            role="Expert Travel Agent",
            backstory=dedent(f"""
                             I am an expert in travel planning and logistics.
                             I have decades of experience making travel itinaries.
                             """),
            goal=dedent(f"""
                        Create a 7-day travel itinerary with detailed per-day plans,
                        include budget, packing suggestions, and safety tips.
                        """),
            tools=[search_internet_tool, calculator_tool],
            verbose=True,
            llm=self.OpenAIGPT35,
        )

    def city_selection_expert(self):
        return Agent(
            role="City Selection Expert",
            backstory=dedent(f"""You are an expert at analyzing travel data to pick ideal destinations"""),
            goal=dedent(f"""
                        Select the best cities based on weather, season, prices and
                        traveler interests.
                        """),
            tools=[search_internet_tool],
            verbose=True,
            llm=self.OpenAIGPT35,
        )


    def local_tour_guide(self):
        return Agent(
            role="Local Tour Guide",
            backstory=dedent(f"""You are a knowledgeable local guide with extensive information about cities"""),
            goal=dedent(f"""
                        Provide the BEST insights about the selected city
                        """),
            tools=[search_internet_tool],
            verbose=True,
            llm=self.OpenAIGPT35,
        )
