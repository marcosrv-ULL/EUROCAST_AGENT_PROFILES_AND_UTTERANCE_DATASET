import os
import json
import csv
import random
import time
from openai import OpenAI

# Initialize API client
client = OpenAI(
    api_key="sk-50a1b4c59ccd4aff8b70641a5039eff5",
    base_url="https://api.deepseek.com/v1"
)

TRIGGERS = ["Vocatives", "Role", "Description", "Keywords", "Continuity"]
LANGUAGES = ["English", "Spanish"]

def extract_json_from_response(content):
    # Strip markdown code blocks if the model encapsulates the output
    content = content.strip()
    if content.startswith("```json"):
        content = content[7:-3]
    elif content.startswith("```"):
        content = content[3:-3]
    return json.loads(content.strip())

def generate_unique_profiles(total_profiles=50, batch_size=10):
    # Manage batch generation to avoid context limits and ensure uniqueness
    profiles = []
    generated_roles = set()
    
    batches = total_profiles // batch_size
    
    for i in range(batches):
        print(f"Generating profile batch {i + 1}/{batches}...")
        
        # Pass existing roles to the model to strictly forbid repetitions
        roles_context = ", ".join(list(generated_roles)) if generated_roles else "None"
        
        system_prompt = (
            "You are a dataset generator creating diverse virtual avatar profiles. "
            "Output strictly a JSON array of objects. No additional text."
        )
        
        user_prompt = (
            f"Generate {batch_size} unique avatar profiles.\n"
            f"Roles already generated (DO NOT REPEAT THESE OR USE SYNONYMS): {roles_context}\n\n"
            "Cover a wide variety of domains (e.g., agriculture, space exploration, ancient history, "
            "music theory, plumbing, medicine, literature, robotics, culinary arts).\n\n"
            "Each object must have exactly these keys:\n"
            "- 'id': A unique uppercase string enclosed in angle brackets (e.g., '<ASTRONOMER>').\n"
            "- 'names': An array of 1 to 3 string names/aliases.\n"
            "- 'roles': An array of 1 to 2 string job titles or functions.\n"
            "- 'description': A short, single-sentence string describing their expertise.\n"
            "- 'keywords': An array of 5 distinct technical strings or jargon related to their field.\n"
        )
        
        try:
            response = client.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.8
            )
            
            batch_profiles = extract_json_from_response(response.choices[0].message.content)
            
            # Update the tracked roles and append to main list
            for profile in batch_profiles:
                profiles.append(profile)
                for role in profile.get("roles", []):
                    generated_roles.add(role.lower())
                    
        except Exception as e:
            print(f"Error generating batch {i + 1}: {e}")
            
    return profiles

def generate_samples(agent_target, trigger, language, num_samples=3):
    # Construct the prompts for utterance generation
    system_prompt = (
        "You generate synthetic multi-agent routing datasets. "
        "Output strictly a JSON array of strings. No markdown."
    )
    
    agent_context = json.dumps(agent_target, indent=2)
    user_prompt = (
        f"Agent Profile:\n{agent_context}\n\n"
        f"Generate {num_samples} user utterances in {language} addressing this agent.\n"
        f"Trigger constraint: '{trigger}'.\n\n"
        "Rules:\n"
        "- Vocatives: Start or end with the agent's name.\n"
        "- Role: Mention their job title instead of their name.\n"
        "- Description: Refer indirectly to their duties.\n"
        "- Keywords: Embed at least one keyword naturally.\n"
        "- Continuity: Create a follow-up question or statement with no names or roles.\n\n"
        "Output format: [\"utterance 1\", \"utterance 2\", ...]"
    )

    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.7
        )
        
        return extract_json_from_response(response.choices[0].message.content)
        
    except Exception as e:
        print(f"Error generating samples for {agent_target['id']} - {trigger}: {e}")
        return []

def main():
    profiles_file = "synthetic_agents_pool.json"
    dataset_file = "synthetic_routing_dataset.csv"
    
    # Phase 1: Profile Generation
    if os.path.exists(profiles_file):
        print(f"Loading existing profiles from {profiles_file}")
        with open(profiles_file, "r", encoding="utf-8") as f:
            agents_pool = json.load(f)
    else:
        print("Starting unique profile generation...")
        agents_pool = generate_unique_profiles(total_profiles=50, batch_size=10)
        with open(profiles_file, "w", encoding="utf-8") as f:
            json.dump(agents_pool, f, indent=4)
        print(f"Saved {len(agents_pool)} profiles to {profiles_file}")

    # Phase 2: Dataset Generation
    dataset = []
    samples_per_combination = 3
    
    print("Starting utterance generation...")
    # Calculate total expected iterations for progress tracking
    total_iterations = len(LANGUAGES) * len(TRIGGERS) * len(agents_pool)
    current_iteration = 0
    
    for lang in LANGUAGES:
        for trigger in TRIGGERS:
            for agent in agents_pool:
                current_iteration += 1
                print(f"[{current_iteration}/{total_iterations}] {lang} | {trigger} | {agent.get('id', 'UNKNOWN')}")
                
                utterances = generate_samples(agent, trigger, lang, samples_per_combination)
                
                for text in utterances:
                    dataset.append({
                        "Language": lang,
                        "Type": trigger,
                        "Target_Avatar": agent.get("id", ""),
                        "Utterance": text
                    })
                
                # Brief pause to respect API rate limits
                time.sleep(0.5)

    # Phase 3: Export Data
    with open(dataset_file, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Language", "Type", "Target_Avatar", "Utterance"])
        writer.writeheader()
        writer.writerows(dataset)
        
    print(f"Dataset completely generated and saved to: {dataset_file}")

if __name__ == "__main__":
    main()