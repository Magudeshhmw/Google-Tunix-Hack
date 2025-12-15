import re
import keras_nlp
import collections
from model_config import Config, setup_environment

setup_environment()

def extract_xml_section(text, tag):
    pattern = f"<{tag}>(.*?)</{tag}>"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None

def run_advanced_inference():
    print("Loading Aletheia Model (Advanced Mode)...")
    # In real usage: load_weights("aletheia_dpo.weights.h5")
    model = keras_nlp.models.GemmaCausalLM.from_preset(
        Config.PRESET,
        dtype="bfloat16" if Config.USE_MIXED_PRECISION else "float32"
    )
    
    # Self-Consistency Configuration
    NUM_PATHS = 4
    
    question = "Solve for x: 5x - 10 = 35"
    prompt = f"<instruction>\n{question}\n</instruction>\n<reasoning>\n"
    
    print(f"\n--- Advanced Query: {question} ---")
    print(f"Generating {NUM_PATHS} reasoning paths (Self-Consistency)...")
    
    # Generate multiple paths 
    # (Note: In KerasNLP generate(), we can just call it in a loop for stochastic decoding)
    # We turn up temperature slightly to get diverse reasoning
    model.compile(sampler=keras_nlp.samplers.TopPSampler(p=0.9))
    
    candidates = []
    
    for i in range(NUM_PATHS):
        print(f"  > Thinking path {i+1}...")
        output = model.generate(prompt, max_length=1024)
        
        # Parse
        ans = extract_xml_section(output, "answer")
        ver = extract_xml_section(output, "verification")
        
        # Filtering: If verification says "Correction:", it's a corrected path.
        # If verification detects error, we trust the correction in <answer>
        if ans:
            candidates.append(ans)
            
    # Majority Vote
    if not candidates:
        print("Model failed to produce valid answers.")
        return

    vote_counts = collections.Counter(candidates)
    best_answer, count = vote_counts.most_common(1)[0]
    
    print(f"\n[CONSENSUS REASONED]")
    print(f"Winner: {best_answer} (Votes: {count}/{NUM_PATHS})")
    print("\nFull Candidates detected:")
    for c in candidates:
        print(f" - {c}")

if __name__ == "__main__":
    run_advanced_inference()
