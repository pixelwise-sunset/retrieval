import os
import json
import csv
import time
from openai import OpenAI
import random

# ===== Config =====
folder_path = "datasets/commercial_extracted"
model = ["qwen3-vl:32b", "gemma3:27b", "llava:13b", "llama3.2-vision:90b", "llama4:16x17b"]
csv_file = "_".join([m.replace(":", "_") for m in model]) + "_1summary_results.csv"

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

def read_caption(file_path):
    with open(file_path, 'r') as f:
        return f.read()

def read_image(file_path):
    with open(file_path, 'rb') as f:
        return f.read()

def read_reference_phases(file_path):
    with open(file_path, 'r') as f:
        full_json = json.load(f)
    image_id = full_json.get('image_cluster_id', '')
    contexts = full_json.get('image_context', {})
    return "\n".join(contexts.get(image_id, []))

# ===== Prepare CSV file =====
write_header = not os.path.exists(csv_file)
out = open(csv_file, "w", newline='', encoding="utf-8")
writer = csv.writer(out)

if write_header:
    writer.writerow(["file_prefix","model","summary_length","caption_summary","error_message","response_time_seconds"])

# ===== Find prefixes =====
all_files = os.listdir(folder_path)
prefixes = [os.path.splitext(f)[0] for f in all_files if f.endswith(".txt")]

# ===== Randomly select 1000 samples =====
num_samples = 1000
if len(prefixes) > num_samples:
    prefixes = random.sample(prefixes, num_samples)
print(f"Randomly selected {len(prefixes)} samples for processing.")

# ===== Processing Loop =====
for i, prefix in enumerate(prefixes, start=1):
    txt = os.path.join(folder_path, prefix + ".txt")
    jsn = os.path.join(folder_path, prefix + ".json")
    img = os.path.join(folder_path, prefix + ".jpg")
    if not (os.path.exists(txt) and os.path.exists(jsn) and os.path.exists(img)):
        print(f"Skipping {prefix} because file missing.")
        continue

    txt_content = read_caption(txt)
    ref_text = read_reference_phases(jsn)
    img_content = read_image(img)

    for m in model:
        for length in summary_lengths:
            print(f"[{i}/{len(prefixes)}] Processing {prefix} | Model: {m} | Length: {length} words...")
            summary, errmsg, rt = "", "", ""

            try:
                input_content = (
                    "You are given two pieces of information about a biomedical figure:\n\n"
                    f"1. Description:\n{txt_content}\n\n"
                    f"2. Context:\n{ref_text}\n\n"
                    f"Write a single short academic summary (~{length} words) starting with 'This figure'."
                )

                start = time.perf_counter()
                res = client.chat.completions.create(
                    model=m,
                    messages=[{"role":"user","content":input_content}]
                )
                rt = round(time.perf_counter() - start, 4)
                summary = res.choices[0].message.content.strip()

            except Exception as e:
                errmsg = str(e)

            writer.writerow([prefix, m, length, summary, errmsg, rt])
            out.flush()

out.close()
print("🔥 Processing done! CSV saved.")
