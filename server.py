import time
import torch
from typing import List, Optional, Dict
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import uvicorn
from contextlib import asynccontextmanager
import re

# --- 1. Pydantic Models for API Validation ---

class AvatarCardModel(BaseModel):
    id: str
    names: List[str]
    roles: List[str]
    keywords: List[str] = Field(default_factory=list)
    description: Optional[str] = None

class RankRequestModel(BaseModel):
    utterance: str
    previous_speaker_id: Optional[str] = None
    # continuity_bonus removed

class ReactionRequestModel(BaseModel):
    utterance: str
    target_avatar_id: str

# --- 2. Unified NLI Engine ---

def is_direct_address(utterance: str, name: str) -> bool:
    """
    Evaluates if a name is being used as a vocative (direct address)
    rather than a third-person mention.
    """
    text = utterance.lower().strip()
    name_esc = re.escape(name.lower())
    
    # 1. Name at the start of the utterance or a new sentence
    if re.search(r'(?:^|[.?!]\s+)' + name_esc + r'\b', text):
        return True
        
    # 2. Name at the end, strictly preceded by a comma
    if re.search(r',\s*' + name_esc + r'[^\w]*$', text):
        return True
        
    # 3. Name isolated by commas in the middle of a sentence
    if re.search(r',\s*' + name_esc + r'\s*,', text):
        return True
        
    # 4. Following explicit conversational greetings
    if re.search(r'\b(hey|hi|hola|oye)\s+' + name_esc + r'\b', text):
        return True
        
    return False

class UnifiedNLIEngine:
    def __init__(self):
        self.model_name = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"--- Initializing Unified NLI Engine on {self.device} ---")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()

        self.intent_hypotheses = {
            "thinking": "The listener needs time to think about this.",
            "agreeing": "The listener agrees with or approves of this.",
            "disagreeing": "The listener disagrees with or rejects this.",
            "surprised": "The listener is surprised or shocked by this.",
            "confused": "The listener is confused by this statement.",
            "realization": "The listener just realized or understood something.",
            "disgusted": "The listener finds this disgusting or unpleasant.",
            "amused": "The listener finds this funny or amusing.",
            "sympathy": "The listener feels sympathy or pity.",
            "neutral_filler": "The listener is just acknowledging the statement."
        }

    def rank_who(self, utterance: str, avatars: List[AvatarCardModel], previous_speaker_id: Optional[str] = None):
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        start_time = time.perf_counter()

        pairs = []
        map_indices = []
        weights = [] 
        
        template_name = "This message is explicitly addressed to {}."
        template_role = "This message is directed to a {}."
        
        for i, avatar in enumerate(avatars):
            for name in avatar.names:
                pairs.append([utterance, template_name.format(name)])
                map_indices.append(i)
                weights.append(1.0)
            
            for role in avatar.roles:
                pairs.append([utterance, template_role.format(role)])
                map_indices.append(i)
                weights.append(0.90)
                
            if avatar.keywords:
                kw_str = ", ".join(avatar.keywords)
                pairs.append([utterance, f"The core themes discussed in this text relate to: {kw_str}."])
                map_indices.append(i)
                weights.append(0.85)
                
            if avatar.description:
                pairs.append([utterance, f"This message requires someone who {avatar.description}."])
                map_indices.append(i)
                weights.append(0.70)

        if not pairs:
            return {}, 0.0

        inputs = self.tokenizer(
            pairs, padding=True, truncation=True, return_tensors="pt", max_length=128
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)[:, 0] 

        weights_tensor = torch.tensor(weights, device=self.device)
        weighted_probs = probs * weights_tensor

        final_scores = {avatar.id: 0.0 for avatar in avatars}
        temp_scores = {avatar.id: [] for avatar in avatars}
        
        for idx, score in enumerate(weighted_probs):
            avatar_idx = map_indices[idx]
            avatar_id = avatars[avatar_idx].id
            temp_scores[avatar_id].append(score.item())
            
        for aid, s_list in temp_scores.items():
            final_scores[aid] = max(s_list) if s_list else 0.0

        # --- SMART VOCATIVE OVERRIDE ---
        direct_address_detected = False
        for avatar in avatars:
            for name in avatar.names:
                if is_direct_address(utterance, name):
                    final_scores[avatar.id] += 1.5
                    direct_address_detected = True
                    break 

        # --- ANTI-MONOLOGUE CONTEXT INJECTION ---
        # If no explicit name was called, and the previous speaker won the NLI ranking,
        # we eliminate the previous speaker to force the debate to bounce to the next highest ranked avatar.
        if previous_speaker_id and previous_speaker_id in final_scores and not direct_address_detected:
            # Check if the previous speaker is currently the winner
            current_winner = max(final_scores, key=final_scores.get)
            
            if current_winner == previous_speaker_id:
                # Force turn-jumping: Zero out the previous speaker so they cannot chain monologues
                final_scores[previous_speaker_id] = 0.0

        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        end_time = time.perf_counter()
        
        latency_ms = (end_time - start_time) * 1000
        return final_scores, latency_ms

    def predict_reaction(self, utterance: str, avatar: AvatarCardModel):
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        start_time = time.perf_counter()

        persona_context = ""
        if avatar.roles:
            persona_context += f"is a {avatar.roles[0]} "
        if avatar.description:
            persona_context += f"who is {avatar.description}. "
        
        if persona_context:
            premise = f"A person who {persona_context}hears the following: '{utterance}'"
        else:
            premise = f"A person hears the following: '{utterance}'"

        pairs = []
        intents_order = []

        for intent, hypothesis in self.intent_hypotheses.items():
            pairs.append([premise, hypothesis])
            intents_order.append(intent)

        inputs = self.tokenizer(
            pairs, padding=True, truncation=True, return_tensors="pt", max_length=256
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)[:, 0] 

        scores = {intents_order[i]: probs[i].item() for i in range(len(intents_order))}

        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        end_time = time.perf_counter()
        
        latency_ms = (end_time - start_time) * 1000
        return scores, latency_ms

# --- 3. FastAPI Application Setup ---

global_engine = None
active_avatars: Dict[str, AvatarCardModel] = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    global global_engine
    global_engine = UnifiedNLIEngine()
    print("Running model warm-up...")
    dummy_avatar = AvatarCardModel(id="dummy", names=["Dummy"], roles=["tester"])
    global_engine.rank_who("warmup", [dummy_avatar])
    global_engine.predict_reaction("warmup", dummy_avatar)
    print("Server ready to receive requests.")
    yield

app = FastAPI(title="Unified Avatar Context & Reaction Router", lifespan=lifespan)

# --- 4. Endpoints ---

@app.post("/set_avatars")
def set_avatars(avatars: List[AvatarCardModel]):
    global active_avatars
    active_avatars = {avatar.id: avatar for avatar in avatars}
    return {
        "status": "success", 
        "message": f"{len(active_avatars)} avatars registered successfully."
    }

@app.get("/avatars")
def get_avatars():
    return {"active_avatars": list(active_avatars.values())}

@app.post("/rank")
def rank_text(req: RankRequestModel):
    if not req.utterance:
        return {"target_id": None, "scores": {}, "latency_ms": 0}
        
    if not active_avatars:
        raise HTTPException(
            status_code=400, 
            detail="No avatars registered. Send a POST request to /set_avatars first."
        )

    avatar_list = list(active_avatars.values())
    prev_id_log = req.previous_speaker_id if req.previous_speaker_id else "NONE"
    
    scores, latency_ms = global_engine.rank_who(
        utterance=req.utterance,
        avatars=avatar_list,
        previous_speaker_id=req.previous_speaker_id
    )
    
    target_id = None
    if scores:
        target_id = max(scores, key=scores.get)
    
    scores_str = ", ".join([f"{k}: {v:.2f}" for k, v in scores.items()])
    print(f"[WHO] Input: '{req.utterance[:40]}...' [Prev: {prev_id_log}] -> Winner: {target_id} | Latency: {latency_ms:.2f}ms | Scores: [{scores_str}]")
    
    return {
        "target_id": target_id,
        "scores": scores,
        "latency_ms": round(latency_ms, 2)
    }

@app.post("/reaction")
def get_reaction(req: ReactionRequestModel):
    if not req.utterance:
        return {"intent": "neutral_filler", "scores": {}, "latency_ms": 0}
        
    if not active_avatars:
        raise HTTPException(
            status_code=400, 
            detail="No avatars registered. Send a POST request to /set_avatars first."
        )
        
    if req.target_avatar_id not in active_avatars:
         raise HTTPException(
            status_code=404, 
            detail=f"Avatar ID '{req.target_avatar_id}' not found."
        )

    target_avatar = active_avatars[req.target_avatar_id]

    scores, latency_ms = global_engine.predict_reaction(
        utterance=req.utterance,
        avatar=target_avatar
    )
    
    best_intent = max(scores, key=scores.get)
    
    print(f"[HOW] Utterance: '{req.utterance}' -> Avatar: {target_avatar.names[0]} -> Reaction: {best_intent} | Latency: {latency_ms:.2f}ms")
    
    return {
        "intent": best_intent,
        "scores": scores,
        "latency_ms": round(latency_ms, 2)
    }

if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=5000, reload=False)