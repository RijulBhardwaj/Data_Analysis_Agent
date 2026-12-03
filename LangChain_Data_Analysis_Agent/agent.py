import pandas as pd
from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_community.llms import OpenAI
import environ

# API key: read from .env (apikey=...) or the OPENAI_API_KEY variable; the UI can also pass one in.
env = environ.Env()
environ.Env.read_env()
API_KEY = env("apikey", default=None) or env("OPENAI_API_KEY", default=None)

def create_agent(filename, api_key: str = None):
    """
    Create an agent that can access and use a large language model (LLM).

    Args:
        filename: The path (or uploaded file object) of the CSV file.
        api_key: OpenAI API key; falls back to the environment.

    Returns:
        An agent that can access and use the LLM.
    """

    # Create an OpenAI object.
    key = api_key or API_KEY
    if not key:
        raise ValueError("No OpenAI API key: set apikey in .env or enter one in the UI.")
    llm = OpenAI(openai_api_key=key)  # completion model; default model comes from langchain_community

    # Read the CSV file into a Pandas DataFrame.
    df = pd.read_csv(filename)
   

    # Create a Pandas DataFrame agent.
    return create_pandas_dataframe_agent(llm, df, verbose=False, allow_dangerous_code=True)

def query_agent(agent, query):
    """
    Query an agent and return the response as a string.

    Args:
        agent: The agent to query.
        query: The query to ask the agent.

    Returns:
        The response from the agent as a string.
    """

    prompt = (
        """
            For the following query, if it requires drawing a table, reply as follows:
            {"table": {"columns": ["column1", "column2", ...], "data": [[value1, value2, ...], [value1, value2, ...], ...]}}

            If the query requires creating a bar chart, reply as follows:
            {"bar": {"columns": ["A", "B", "C", ...], "data": [25, 24, 10, ...]}}

            If the query requires creating a line chart, reply as follows:
            {"line": {"columns": ["A", "B", "C", ...], "data": [25, 24, 10, ...]}}

            There can only be two types of chart, "bar" and "line".

            If it is just asking a question that requires neither, reply as follows:
            {"answer": "answer"}
            Example:
            {"answer": "The title with the highest rating is 'Gilead'"}

            If you do not know the answer, reply as follows:
            {"answer": "I do not know."}

            Return all output as a string.

            All strings in "columns" list and data list, should be in double quotes,

            For example: {"columns": ["title", "ratings_count"], "data": [["Gilead", 361], ["Spider's Web", 5164]]}

            Lets think step by step.

            Below is the query.
            Query: 
            """
        + query
    )

    # Run the prompt through the agent.
    response = agent.run(prompt)

    # Convert the response to a string.
    return response.__str__()
