import os
import json
import csv
import time
from openai import OpenAI
import random
import base64
from mimetypes import guess_type

# ===== Config =====
folder_path = "datasets/commercial_extracted"
# model_list = ["qwen3-vl:32b", "gemma3:27b", "llava:13b", "llama3.2-vision:90b", "llama4:16x17b", "qwen2.5vl:72b"]
model_list = ["qwen2.5vl:72b", "gemma3:27b", "llava:13b", "llama3.2-vision:90b", "llama4:16x17b"]
csv_file = "_".join([m.replace(":", "_") for m in model_list]) + "_1summary_results.csv"

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

# ===============================
# ------- CACHE DICTIONARIES ----
# ===============================
image_cache = {}
text_cache = {}
json_cache = {}

# ===============================
# --------- LOADERS -------------
# ===============================

def load_text(path):
    """Cache .txt content"""
    if path not in text_cache:
        with open(path, "r") as f:
            text_cache[path] = f.read()
    return text_cache[path]

def load_json_context(path):
    """Cache contextual JSON content"""
    if path not in json_cache:
        with open(path, "r") as f:
            d = json.load(f)
        image_id = d.get("image_cluster_id", "")
        contexts = d.get("image_context", {})
        json_cache[path] = "\n".join(contexts.get(image_id, []))
    return json_cache[path]

def load_image_base64(path):
    """Cache image base64 data URL"""
    if path not in image_cache:
        mime, _ = guess_type(path)
        mime = mime or "application/octet-stream"
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        image_cache[path] = f"data:{mime};base64,{b64}"
    return image_cache[path]

# ===============================
# ------- PREPARE CSV -----------
# ===============================
write_header = not os.path.exists(csv_file)
out = open(csv_file, "w", newline='', encoding="utf-8")
writer = csv.writer(out)

if write_header:
    writer.writerow(["file_prefix","model","length","caption_summary","error_message","response_time_seconds"])

# ===============================
# ------- FIND PREFIXES ---------
# ===============================
all_files = os.listdir(folder_path)
prefixes = [os.path.splitext(f)[0] for f in all_files if f.endswith(".txt")]

num_samples = 1000
if len(prefixes) > num_samples:
    prefixes = random.sample(prefixes, num_samples)

print(f"Randomly selected {len(prefixes)} samples for processing.")

# ===============================
# ------- PER-MODEL LOOP --------
# ===============================
for m in model_list:
    print(f"\n====================")
    print(f"🚀 Running model: {m}")
    print(f"====================")

    for i, prefix in enumerate(prefixes, start=1):

        txt_path = os.path.join(folder_path, prefix + ".txt")
        json_path = os.path.join(folder_path, prefix + ".json")
        img_path = os.path.join(folder_path, prefix + ".jpg")

        # missing files
        if not (os.path.exists(txt_path) and os.path.exists(json_path) and os.path.exists(img_path)):
            print(f"Skipping {prefix} because file missing.")
            continue

        # ======== LOAD CACHED CONTENT ========
        txt_content = load_text(txt_path)
        ref_text = load_json_context(json_path)
        img_b64 = load_image_base64(img_path)

        summary, errmsg, rt = "", "", ""

        try:
            prompt = (
                "You are provided with THREE sources of information regarding a biomedical figure: "
                "an image, a descriptive text, and contextual background. "
                "Your goal is to synthesize all available information into a concise, single-sentence academic summary. "
                "The summary MUST start with 'This figure' and should not exceed 200 words. "
                "Provide the summary as a continuous string without any line breaks.\n\n"
                f"1. Description:\n{txt_content}\n\n"
                f"2. Context:\n{ref_text}"
            )

            multimodal_content = [
                {"type": "image_url", "image_url": {"url": img_b64}},
                {"type": "text", "text": prompt}
            ]

            start = time.perf_counter()
            res = client.chat.completions.create(
                model=m,
                messages=[{"role": "user", "content": multimodal_content}]
            )
            rt = round(time.perf_counter() - start, 4)

            summary = res.choices[0].message.content.strip()
            length = len(summary.split())

        except Exception as e:
            errmsg = str(e)
            length = 0

        writer.writerow([prefix, m, length, summary, errmsg, rt])
        out.flush()

out.close()
print("🔥 Processing done with CACHE! CSV saved.")
