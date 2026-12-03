from dotenv import load_dotenv
from google import genai #

#Load GEMINI_API_KEY from .env file
load_dotenv()

client = genai.Client() # Create a client instance using the GEMINI_API_KEY from the .env file

MODEL = "gemini-3.5-flash-lite"

print("\n===== 4.1 Full response object =====")
result = client.interactions.create(
    model = MODEL,
    input = "Explain what an API is in simple terms for a 10 year old."
)
print(result.output_text) # Print the output text from the response
 # Print the full response object

print("\n===== 4.2 Without system instruction =====")
plain = client.interactions.create(
    model = MODEL,
    input = "You are a strict senior code reviewer. Answer in one short sentence."
)
print(plain.output_text)

print("\n===== 4.2 With system instruction =====")
reviewer = client.interactions.create(
    model = MODEL,
    system_instruction = "You are a helpful assistant that explains complex concepts in simple terms.",
    input = "Explain what an API is in simple terms for a 10 year old."
)

print(reviewer.output_text) # Print the output text from the response   

print("\n===== 4.3 Memory test =====")
first_interaction = client.interactions.create(
    model = MODEL,
    input ="My name is Ojas"
)
print(first_interaction.output_text) # Print the output text from the response

# Second call: a completely NEW call, not linked to the first one
second_interaction = client.interactions.create(
    model = MODEL,
    input = "What is my name?"
)
print(second_interaction.output_text)  # It won't know your name, because each call starts fresh

