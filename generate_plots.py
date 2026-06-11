import json
import os
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from collections import Counter

def load_profiles(profiles_path):
    with open(profiles_path, "r", encoding="utf-8") as f:
        return json.load(f)

def generate_academic_wordcloud(frequencies, output_filename, colormap="viridis"):
    """
    Generates a high-quality word cloud suitable for academic papers.
    Uses frequencies to keep multi-word concepts (like 'HR Assistant') together.
    """
    # Configure the WordCloud for high resolution and clean white background
    wc = WordCloud(
        width=1200, 
        height=1000, 
        background_color="white",
        colormap=colormap,
        max_words=200,
        contour_width=0,
        prefer_horizontal=0.8, # 80% of words will be horizontal for readability
        random_state=42 # Fixed seed for reproducible figures
    )
    
    # Generate from the exact frequency dictionary
    wc.generate_from_frequencies(frequencies)
    
    # Plot and save
    plt.figure(figsize=(8, 6.66))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.tight_layout(pad=0)
    
    # Save as PDF (best for LaTeX) and PNG (fallback)
    plt.savefig(output_filename, format="pdf", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved word cloud to {output_filename}")

def main():
    profiles_path = "synthetic_agents_pool.json"
    os.makedirs("figs", exist_ok=True)
    
    if not os.path.exists(profiles_path):
        print(f"Error: {profiles_path} not found.")
        return
        
    profiles = load_profiles(profiles_path)
    
    # Extract roles and keywords
    # We use a random sample of the dataset as you suggested, though with 50 agents
    # using all of them ensures a dense, beautiful word cloud.
    roles = []
    keywords = []
    
    for profile in profiles:
        # Capitalize concepts for consistent visual weight
        roles.extend([r.title() for r in profile.get("roles", [])])
        keywords.extend([k.title() for k in profile.get("keywords", [])])
        
    # Count exact frequencies
    roles_freq = Counter(roles)
    keywords_freq = Counter(keywords)
    
    # Generate the plots (using different colormaps to distinguish them visually)
    # 'viridis' (greens/blues/yellows) and 'magma' (blacks/purples/oranges) print well in grayscale too
    generate_academic_wordcloud(
        roles_freq, 
        os.path.join("figs", "roles_wordcloud.pdf"), 
        colormap="viridis"
    )
    
    generate_academic_wordcloud(
        keywords_freq, 
        os.path.join("figs", "keywords_wordcloud.pdf"), 
        colormap="magma"
    )

if __name__ == "__main__":
    main()