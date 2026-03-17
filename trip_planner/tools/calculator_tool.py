from langchain.tools import Tool
from pydantic import BaseModel, Field

# Input schema
class CalculationInput(BaseModel):
    operation: str = Field(..., description="The mathematical operation to perform, e.g., '10 + 5'")
    factor: float = Field(..., description="A factor by which to multiply the result of the operation")

# Function — argument names must exactly match schema
def perform_calculation(operation: str, factor: float) -> str:
    """
    Performs a specified mathematical operation and multiplies the result by a given factor.
    """
    try:
        # ⚠️ eval() executes arbitrary code — only use in controlled environments
        result = eval(operation) * factor
        return f"The result of '{operation}' multiplied by {factor} is {result}."
    except Exception as e:
        return f"Error performing calculation: {e}"

# Create the LangChain Tool
calculator_tool = Tool.from_function(
    func=perform_calculation,
    name="perform_calculation",
    description="Performs a mathematical operation (like '10 + 5') and multiplies the result by a given factor.",
    args_schema=CalculationInput
)
