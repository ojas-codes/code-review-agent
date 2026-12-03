import json
from dotenv import load_dotenv
from google import genai

# Load GEMINI_API_KEY from .env file
load_dotenv()

# Create a client instance using the GEMINI_API_KEY from the .env file
client = genai.Client()

MODEL = "gemini-3.5-flash-lite"

#1Python function to read a file from a fake repository
FAKE_REPO = {
    "utils.py": "def average(numbers):\n return sum(numbers)/len(numbers)\n",
    "main.py": "from utils import average\nprint(average([]))\n",
}

def read_file(filename: str) -> dict:
    #Look up the file; return an error if it doesn't exist
    if filename in FAKE_REPO:
        return {"filename": filename, "content": FAKE_REPO[filename]}
    return {"error": f"File '{filename}' not found"}

#2Descibe the tool to LLM (LLM only reads the description, so the description must clearly say what the tool does and what input it needs)
read_file_tool = {
    "type": "function",
    "name": "read_file",
    "description": "Reads the content of a file from the code repisotory. Provide the filename as input to get the file content.",
    "parameters":{
        "type": "object",
        "properties": {
            "filename": {"type":"string", "description": "Name of the file, eg utils.py"},
        },
        "required": ["filename"],
    },
} 

#3.Ask a Q and give the LLM the tool description so it can use it to answer the Q
interaction = client.interactions.create(
    model = MODEL,
    input = "Review the file utils.py and tell me if it has any bugs.",
    tools=[read_file_tool],  #Giving tool description to LLM so it can use it to answer the Q
)

#4.Check if the LLM want to use the tool
#Response  is made of "steps" .We keep only fucntion_call steps, which are the steps where the LLM wants to use a tool

#using list to collect all the function_call steps from the interaction steps
fc_steps = [s for s in interaction.steps if s.type =="function_call"]

for step in fc_steps:
    print("LLM wants to call:", step.name, "with", step.arguments)

    #We run the tool , then send the result back 
    if step.name == "read_file":
        result = read_file(**step.arguments) #** unpacks ("filename":"utils.py") into filename="utils.py"

        final = client.interactions.create(
            model = MODEL,
            previous_interaction_id = interaction.id,
            tools = [read_file_tool],  #Giving tool description to LLM so it can use it to answer the Q
            input =[{
                "type": "function_result",
                "name": step.name,
                "call_id": step.id, #tells LLM which request this answers
                "result": [{"type":"text", "text": json.dumps(result)}],
            }],
        )
        print("LLM final answer:", final.output_text)