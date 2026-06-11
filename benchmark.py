import json
import csv
import random
import time
import requests
import numpy as np
from collections import defaultdict
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import re
import os

NLI_SERVER_URL = "http://localhost:5000"

class CustomRankerPipeline:
    def __init__(self):
        self.encoder = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        self.avatar_cache = {}
        
        self.alpha = 0.50  
        self.beta = 1.0    
        self.gamma = 0.20  
        self.delta = 0.30  
        self.broadcast_threshold = 0.40

    def _is_direct_address(self, utterance, name):
        text = utterance.lower().strip()
        name_esc = re.escape(name.lower())
        patterns = [
            r'(?:^|[.?!]\s+)' + name_esc + r'\b',
            r',\s*' + name_esc + r'[^\w]*$',
            r',\s*' + name_esc + r'\s*,',
            r'\b(hey|hi|hola|oye)\s+' + name_esc + r'\b'
        ]
        for pattern in patterns:
            if re.search(pattern, text):
                return True
        return False

    def _is_question(self, utterance):
        text = utterance.lower().strip()
        has_question_mark = '?' in text
        starts_with_wh = re.match(r'^(who|what|where|when|why|how|can|could|would|do|does|is|are|qué|quién|cómo|cuándo|dónde)\b', text)
        return bool(has_question_mark or starts_with_wh)

    def precompute_embeddings(self, avatars):
        for avatar in avatars:
            avatar_id = avatar["id"]
            if avatar_id not in self.avatar_cache:
                names_str = " ".join(avatar.get("names", []))
                roles_str = " ".join(avatar.get("roles", []))
                desc_str = avatar.get("description", "")
                kw_str = " ".join(avatar.get("keywords", []))
                
                embeddings = self.encoder.encode([names_str, roles_str, desc_str, kw_str])
                
                self.avatar_cache[avatar_id] = {
                    "embeddings": embeddings,
                    "names": avatar.get("names", [])
                }

    def rank_who(self, utterance, avatars, previous_speaker_id=None):
        start_time = time.perf_counter()
        
        self.precompute_embeddings(avatars)
        e_u = self.encoder.encode([utterance])
        
        scores = {}
        vocative_count = 0
        is_interrogative = self._is_question(utterance)
        
        for avatar in avatars:
            avatar_id = avatar["id"]
            cache_data = self.avatar_cache[avatar_id]
            E_i = cache_data["embeddings"]
            
            similarities = cosine_similarity(e_u, E_i)[0]
            sim_i = float(np.max(similarities))
            
            v_i = 0.0
            for name in cache_data["names"]:
                if self._is_direct_address(utterance, name):
                    v_i = 1.0
                    vocative_count += 1
                    break
                    
            q_i = 1.0 if (is_interrogative and sim_i > 0.35) else 0.0
            c_i = 1.0 if avatar_id == previous_speaker_id else 0.0
            
            score_i = (self.alpha * sim_i) + (self.beta * v_i) + (self.gamma * q_i) + (self.delta * c_i)
            scores[avatar_id] = score_i

        end_time = time.perf_counter()
        latency_ms = (end_time - start_time) * 1000

        if vocative_count > 1:
            return "BROADCAST", latency_ms

        if scores:
            best_avatar_id = max(scores, key=scores.get)
            if scores[best_avatar_id] < self.broadcast_threshold:
                return "BROADCAST", latency_ms
            return best_avatar_id, latency_ms
            
        return "BROADCAST", latency_ms

def load_data(profiles_path, dataset_path):
    with open(profiles_path, "r", encoding="utf-8") as f:
        profiles = json.load(f)
        
    dataset = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            dataset.append(row)
            
    return profiles, dataset

def evaluate_nli(utterance, scene_avatars):
    try:
        requests.post(f"{NLI_SERVER_URL}/set_avatars", json=scene_avatars)
        payload = {"utterance": utterance, "previous_speaker_id": None}
        response = requests.post(f"{NLI_SERVER_URL}/rank", json=payload)
        
        if response.status_code == 200:
            data = response.json()
            return data.get("target_id"), data.get("latency_ms", 0)
    except Exception as e:
        pass
    return None, 0

def format_and_extract_results(metrics, overall_latencies, model_name, scene_size):
    output_lines = []
    output_lines.append(f"\n{'='*50}")
    output_lines.append(f" RESULTS: {model_name} | SCENE SIZE: {scene_size} ")
    output_lines.append(f"{'='*50}")
    
    total_correct = 0
    total_samples = 0
    
    for category, data in metrics.items():
        correct = data["correct"]
        count = data["count"]
        accuracy = (correct / count) * 100 if count > 0 else 0
        
        total_correct += correct
        total_samples += count
        
        output_lines.append(f"[{category}] Accuracy: {accuracy:>5.1f}% | Samples: {count}")

    overall_accuracy = (total_correct / total_samples) * 100 if total_samples > 0 else 0
    
    # Calculate percentiles safely
    if overall_latencies:
        mean_lat = np.mean(overall_latencies)
        p50 = np.percentile(overall_latencies, 50)
        p90 = np.percentile(overall_latencies, 90)
        p99 = np.percentile(overall_latencies, 99)
    else:
        mean_lat = p50 = p90 = p99 = 0.0
    
    output_lines.append("-" * 50)
    output_lines.append(f"OVERALL Accuracy : {overall_accuracy:.1f}%")
    output_lines.append(f"OVERALL Latency  : Mean: {mean_lat:.2f} ms")
    output_lines.append(f"                   p50:  {p50:.2f} ms")
    output_lines.append(f"                   p90:  {p90:.2f} ms")
    output_lines.append(f"                   p99:  {p99:.2f} ms")
    output_lines.append("=" * 50)
    
    formatted_string = "\n".join(output_lines)
    
    summary_data = {
        "Model": model_name,
        "Scene_Size": scene_size,
        "Accuracy": round(overall_accuracy, 2),
        "Mean_Latency": round(mean_lat, 2),
        "P50_Latency": round(p50, 2),
        "P90_Latency": round(p90, 2),
        "P99_Latency": round(p99, 2)
    }
    
    return formatted_string, summary_data

def main():
    profiles_path = "synthetic_agents_pool.json"
    dataset_path = "synthetic_routing_dataset.csv"
    report_path = "benchmark_report.txt"
    csv_summary_path = "benchmark_summary.csv"
    
    profiles, dataset = load_data(profiles_path, dataset_path)
    profiles_dict = {p["id"]: p for p in profiles}
    
    custom_ranker = CustomRankerPipeline()
    
    # Define the scene sizes to evaluate
    scene_sizes_to_test = [3, 5, 10, 20]
    all_summary_data = []
    
    # Open the report file in write mode to clear previous runs
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("CONVERSATIONAL RANKER BENCHMARK REPORT\n")
        f.write("======================================\n")

    for current_scene_size in scene_sizes_to_test:
        print(f"\n>>> Starting benchmark for Scene Size: {current_scene_size} <<<")
        
        # Ensure we do not request more distractors than available
        actual_scene_size = min(current_scene_size, len(profiles))
        
        nli_metrics = defaultdict(lambda: {"correct": 0, "count": 0})
        custom_metrics = defaultdict(lambda: {"correct": 0, "count": 0})
        
        nli_latencies = []
        custom_latencies = []
        
        for idx, sample in enumerate(dataset):
            target_id = sample["Target_Avatar"]
            utterance = sample["Utterance"]
            trigger_type = sample["Type"]
            language = sample["Language"]
            
            category = f"{language} - {trigger_type}"
            
            scene_avatars = [profiles_dict[target_id]]
            distractors = [p for p in profiles if p["id"] != target_id]
            scene_avatars.extend(random.sample(distractors, actual_scene_size - 1))
            
            # 1. Test NLI Model
            nli_pred, nli_lat = evaluate_nli(utterance, scene_avatars)
            nli_metrics[category]["count"] += 1
            nli_latencies.append(nli_lat)
            if nli_pred == target_id:
                nli_metrics[category]["correct"] += 1
                
            # 2. Test Custom Ranker
            custom_pred, custom_lat = custom_ranker.rank_who(utterance, scene_avatars)
            custom_metrics[category]["count"] += 1
            custom_latencies.append(custom_lat)
            if custom_pred == target_id:
                custom_metrics[category]["correct"] += 1

            if (idx + 1) % 100 == 0:
                print(f"    Processed {idx + 1}/{len(dataset)} samples...")

        # Process results for current scene size
        nli_text, nli_summary = format_and_extract_results(nli_metrics, nli_latencies, "Zero-Shot NLI", actual_scene_size)
        custom_text, custom_summary = format_and_extract_results(custom_metrics, custom_latencies, "Custom Ranker", actual_scene_size)
        
        all_summary_data.extend([nli_summary, custom_summary])
        
        # Print to console
        print(nli_text)
        print(custom_text)
        
        # Append to report file
        with open(report_path, "a", encoding="utf-8") as f:
            f.write(nli_text + "\n")
            f.write(custom_text + "\n")

    # Write summary CSV for easy plotting
    with open(csv_summary_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["Model", "Scene_Size", "Accuracy", "Mean_Latency", "P50_Latency", "P90_Latency", "P99_Latency"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_summary_data)
        
    print(f"\nBenchmark complete. Results saved to '{report_path}' and '{csv_summary_path}'.")

if __name__ == "__main__":
    main()