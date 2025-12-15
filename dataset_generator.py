import json
import random
import os

# Advanced DPO Data Generator
# Creates triples: Prompt, Chosen Answer (Good Verification), Rejected Answer (Lazy/Bad Verification)

def mock_oracle_generate_dpo(triplet_type="math"):
    """
    Generates a DPO training example.
    """
    
    # 1. Math Example
    if triplet_type == "math":
        prompt = "<instruction>\nSolve for x: 3x + 12 = 24\n</instruction>"
        
        # Good Response (Correct reasoning + Verification caught the trick)
        chosen = """<reasoning>
I need to isolate x.
Step 1: Subtract 12 from both sides.
3x = 12.
Step 2: Divide by 3.
Calculation: 12 / 3 = 4.
So, x = 4.
</reasoning>
<verification>
Let me double check.
Original eq: 3(4) + 12 = 12 + 12 = 24.
Matches the RHS. The math is sound.
</verification>
<answer>
4
</answer>"""

        # Bad Response (Lazy verification or wrong math)
        rejected = """<reasoning>
I need to isolate x.
Step 1: Subtract 12 from both sides.
3x = 12.
Step 2: Divide by 3.
Calculation: 12 / 3 = 4.
So, x = 4.
</reasoning>
<verification>
The steps look good. No errors found.
</verification>
<answer>
4
</answer>"""  # Penalize "rubber stamping" verifications even if answer is right likely
    
    # 2. Coding Example
    elif triplet_type == "coding":
        prompt = "<instruction>\nWrite a Python function to sum a list of numbers.\n</instruction>"
        
        chosen = """<reasoning>
Iterate and sum.
</reasoning>
<verification>
Checking edge cases: Empty list returns 0.
Optimizing: Use built-in sum() for speed.
</verification>
<answer>
def sum_list(nums): return sum(nums)
</answer>"""

        rejected = """<reasoning>
Iterate and sum.
</reasoning>
<verification>
Looks correct.
</verification>
<answer>
def sum_list(nums):
    s = 0
    for i in nums: s+=i
    return s
</answer>"""

    else:
        # Logic
        prompt = "<instruction>\nIf A > B and B > C, is A > C?\n</instruction>"
        chosen = """<reasoning>Transitive property applies.</reasoning><verification>Testing: 3>2, 2>1, 3>1. True.</verification><answer>Yes</answer>"""
        rejected = """<reasoning>Transitive property applies.</reasoning><verification>Looks good.</verification><answer>Yes</answer>"""

    return {
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected
    }

def generate_dataset(num_samples=100, output_file="aletheia/data/train_dpo.jsonl"):
    print(f"Generating {num_samples} DPO pairs...")
    data = []
    
    types = ["math", "coding", "logic"]
    
    for i in range(num_samples):
        t = random.choice(types)
        entry = mock_oracle_generate_dpo(t)
        data.append(entry)
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    with open(output_file, 'w') as f:
        for entry in data:
            f.write(json.dumps(entry) + "\n")
            
    print(f"Saved DPO dataset to {output_file}")

if __name__ == "__main__":
    generate_dataset(num_samples=50, output_file="c:/Users/magud/OneDrive/Desktop/kaggle project/aletheia/data/train_dpo.jsonl")
