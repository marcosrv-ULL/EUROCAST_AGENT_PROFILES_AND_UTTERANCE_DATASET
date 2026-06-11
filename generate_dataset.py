import os
import json
import random
import csv
from openai import OpenAI

# Initialize the DeepSeek client using the standard OpenAI library
# You must set the DEEPSEEK_API_KEY environment variable before running
client = OpenAI(
    api_key="sk-50a1b4c59ccd4aff8b70641a5039eff5",
    base_url="https://api.deepseek.com/v1"
)

# Define the base pool of diverse agents
AGENTS = [
    {
        "id": "<ALEX>",
        "names": ["Alex", "Alexander"],
        "roles": ["Cybersecurity Expert", "Security Advisor"],
        "description": "Specialist in cryptography, post-quantum migration, and network security.",
        "keywords": ["encryption", "firewall", "post-quantum", "malware", "vulnerability"]
    },
    {
        "id": "<ANDREA>",
        "names": ["Andrea", "Andy"],
        "roles": ["HR Assistant", "Human Resources"],
        "description": "Handles employee relations, payroll, corporate policies, and onboarding.",
        "keywords": ["payroll", "holidays", "onboarding", "contract", "salary"]
    },
    {
        "id": "<SAM>",
        "names": ["Sam", "Samuel"],
        "roles": ["Travel Coordinator", "Booking Agent"],
        "description": "Manages flight bookings, hotel reservations, and travel itineraries.",
        "keywords": ["flight", "hotel", "booking", "ticket", "itinerary"]
    },
    {
        "id": "<MORGAN>",
        "names": ["Morgan"],
        "roles": ["IT Support", "Tech Support"],
        "description": "Resolves hardware issues, software bugs, and network connectivity problems.",
        "keywords": ["router", "reboot", "crash", "screen", "password"]
    }
]

TRIGGERS = ["Vocatives", "Role", "Description", "Keywords", "Continuity"]
LANGUAGES = ["English", "Spanish"]

def generate_samples(agent_target, trigger, language, num_samples=5):
    # Construct the system prompt to guide the generation
    system_prompt = (
        "You are a synthetic dataset generator for a multi-agent conversational routing system.\n"
        "Generate realistic user utterances.\n"
        "Return ONLY a valid JSON array of strings, with no markdown formatting or explanations."
    )
    
    # Construct the contextual prompt with the agent profiles and specific constraints
    agents_json = json.dumps(AGENTS, indent=2)
    user_prompt = (
        f"Here is the pool of available agents:\n{agents_json}\n\n"
        f"Generate {num_samples} user utterances in {language} addressing the agent '{agent_target['id']}'.\n"
        f"The user must address this agent using the trigger type: '{trigger}'.\n\n"
        "Trigger definitions:\n"
        "- Vocatives: Use the agent's name explicitly.\n"
        "- Role: Mention their job or function.\n"
        "- Description: Refer to their background or general duties.\n"
        "- Keywords: Use specific technical jargon from their keyword list.\n"
        "- Continuity: Write an utterance that lacks names or roles, assuming the agent was addressed in the previous turn.\n\n"
        "Output format: [\"utterance 1\", \"utterance 2\", ...]"
    )

    try:
        # Execute the API call
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.7
        )
        
        # Parse the JSON response
        content = response.choices[0].message.content.strip()
        
        # Clean up potential markdown code blocks returned by the model
        if content.startswith("```json"):
            content = content[7:-3]
        elif content.startswith("```"):
            content = content[3:-3]
            
        return json.loads(content)
        
    except Exception as e:
        # Handle exceptions during API call or JSON parsing
        print(f"Error generating samples for {agent_target['id']} - {trigger}: {e}")
        return []

def main():
    dataset = []
    samples_per_combination = 3
    
    # Iterate over all combinations of language, trigger, and agent
    for lang in LANGUAGES:
        for trigger in TRIGGERS:
            for agent in AGENTS:
                print(f"Generating: {lang} | {trigger} | target: {agent['id']}")
                utterances = generate_samples(agent, trigger, lang, samples_per_combination)
                
                # Append successfully generated utterances to the dataset list
                for text in utterances:
                    dataset.append({
                        "Language": lang,
                        "Type": trigger,
                        "Target_Avatar": agent["id"],
                        "Utterance": text
                    })
                    
    # Export the compiled dataset to a CSV file
    csv_file = "synthetic_routing_dataset.csv"
    with open(csv_file, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Language", "Type", "Target_Avatar", "Utterance"])
        writer.writeheader()
        writer.writerows(dataset)
        
    print(f"Dataset generated successfully: {csv_file}")

if __name__ == "__main__":
    main()