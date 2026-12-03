import json
from dotenv import load_dotenv
from google import genai



load_dotenv()
client = genai.Client()

MODEL ="gemini-3.5-flash-lite"
MAX_STEPS = 10 #Safety limit to avoid infinite loops only 10

#FAKE REPO
FAKE_REPO = {
    "utils.py": "def average(numbers):\n return sum(numbers)/len(numbers)\n",
    "main.py": "from utils import average\nprint(average([]))\n",
}

#TOOLS(Real Python functions)
def list_files() -> dict:
    #Returns the names of all files so agent knows what exiists
    return {"files": list(FAKE_REPO.keys())}

def read_file(filename: str) -> dict:
    #Returns one file's content or an error if it doesn't exist
    if filename in FAKE_REPO:
        return {"filename": filename, "content": FAKE_REPO[filename]}
    return {"error": f"File not found: {filename}"}


#Map tool NAMES (what the LLM says) to FUNCTIONS (what we run)
#This replaces a long chain of if/elif .Adding a new tool is just adding a new entry to the dict
AVAILABLE_TOOLS = {
    "list_files" :list_files,
    "read_file" : read_file,
}


#TOOL DESCRIPTIONS (what the LLM sees)
TOOL_DESCRIPTIONS = [
    {
        "type": "function",
        "name": "list_files",
        "description": "Lists all file names in the code repository.",
        "parameters": {"type": "object", "properties": {}},   # takes no inputs
    },
    {
        "type": "function",
        "name": "read_file",
        "description": "Reads the content of one file from the code repository.",
        "parameters": {
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the file, e.g. utils.py"},
            },
            "required": ["filename"],
        },
    },
]

SYSTEM_INSTRUCTION = (
    "You are a strict senior code reviewer. "
    "Use the tools to explore the repository before answering. "
    "Report each bug with the file name and a one-line explanation."
)

#step1 : give agent its task
interaction = client.interactions.create(
    model = MODEL,
    system_interaction = SYSTEM_INSTRUCTION,
    input="Review all files in the repository and report any bugs you find.",
    tools = TOOL_DESCRIPTIONS,
)

#step2 : AGENT LOOP
for step_number in range(1, MAX_STEPS+1): #10 rounds of interaction
    #find every tool LLM asked  for in this reply
    fc_steps = [s for s in interaction.steps if s.type == "function_call"]
    #STOP Condition : if LLM did not ask for any tools, we are done
    if not fc_steps:
        print("\n===== FINAL REVIEW =====")
        print(interaction.output_text) # print final answer
        break

    #Otherwise, run each tool the LLM asked for and send the results 
    results =[]
    for step in fc_steps:
        print(f"[Round{step_number}] Agent calls: {step.name} {step.arguments}")

        tool_function = AVAILABLE_TOOLS.get(step.name) #look up the Python function by name
        if tool_function is None :
            output = {"error" :f"Unknown tool: '{step.name}"} #LLM asked for a tool we don't have
        else:
            output = tool_function(**(step.arguments) or{}) # ' or {}' handles tools with no inputs

        #Package the result in the format the LLM expects
        results.append({
            "type" : "function_result",
            "name" : step.name,
            "call_id" : step.id, #matches result to its request
            "result": [{"type":"text", "text": json.dumps(output)}],
        })

    #Send the results back in one call, linked to the conversation so far
    interaction = client.interactions.create(
        model = MODEL,
        system_interaction = SYSTEM_INSTRUCTION,
        previous_interaction_id = interaction.id,  #keeps the memory of everything so fa
        
    )
