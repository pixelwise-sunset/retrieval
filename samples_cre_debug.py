import os
import json
import csv
import time
import random
import base64
from ollama import chat

# ===== Config =====
folder_path = "/data/liyuan/datasets/retrieval/commercial_extracted"
model_list = ["llava:13b", "gemma3:27b", "qwen2.5vl:72b", "llama3.2-vision:90b", "llama4:16x17b"]
csv_file = "profiling_test_5samples.csv"
TEST_COUNT = 5

# ============== CACHES ==============
text_cache = {}
json_cache = {}

# ============== LOADERS WITH PROFILING ==============
def timed(label, func, *args, **kwargs):
    """Run a function and return (result, elapsed_time)"""
    start = time.perf_counter()
    out = func(*args, **kwargs)
    return out, round(time.perf_counter() - start, 4)

def load_text(path):
    if path in text_cache:
        return text_cache[path], 0.0
    with open(path, "r") as f:
        text_cache[path] = f.read()
    return text_cache[path], None  # load time measured externally

def load_json_context(path):
    if path in json_cache:
        return json_cache[path], 0.0
    with open(path, "r") as f:
        d = json.load(f)
    image_id = d.get("image_cluster_id", "")
    contexts = d.get("image_context", {})
    json_cache[path] = "\n".join(contexts.get(image_id, []))
    return json_cache[path], None

def encode_image(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


# ============== PREPARE CSV ==============
out = open(csv_file, "w", newline='', encoding="utf-8")
writer = csv.writer(out)

writer.writerow([
    "file", "model",
    "t_text_read", "t_json_read",
    "t_prompt_build", "t_api_call", "t_write_csv",
    "summary_length"
])


# ============== PREFIXES ==============
all_files = os.listdir(folder_path)
prefixes = [os.path.splitext(f)[0] for f in all_files if f.endswith(".txt")]

prefixes = random.sample(prefixes, min(TEST_COUNT, len(prefixes)))
print(f"🧪 Profiling mode: {len(prefixes)} samples.\n")


# ============== MAIN LOOP ==============
for m in model_list:
    print(f"\n====================")
    print(f"🚀 Running model: {m}")
    print(f"====================")

    # 触发第一次加载模型
    print("⏳ Forcing model warm-up...")
    warm_start = time.perf_counter()
    _ = chat(
        model=m,
        messages=[{"role": "user",
                    "content": "Warm up", 
                    "images": [encode_image('/home/liyuan/projects/server_code/filelist_commercial_batch_14_102-PMC3647279-5-jah3-2-e000078-g6.jpg')]
                    }],
    )
    print("")
    model_warmup = round(time.perf_counter() - warm_start, 2)
    print(f"🔥 Model warm-up (loading) took: {model_warmup}s\n")

    for idx, prefix in enumerate(prefixes, start=1):
        print(f"\n[{idx}/{len(prefixes)}] Processing {prefix}")

        # --- step 1: read .txt ---
        (txt_content, t1) = timed("txt", load_text, os.path.join(folder_path, prefix + ".txt"))

        # --- read .json ---
        (json_content, t2) = timed("json", load_json_context, os.path.join(folder_path, prefix + ".json"))

        # --- build prompt ---
        start = time.perf_counter()
        prompt = (
            "You are provided with THREE sources of information regarding a biomedical figure: "
            "an image, a descriptive text, and contextual background. "
            "Your goal is to synthesize all available information into a concise, single-sentence academic summary. "
            "The summary MUST start with 'This figure'. "
            "No line breaks.\n\n"
            f"1. Description:\n{txt_content}\n\n"
            f"2. Context:\n{json_content}"
        )
        t3 = round(time.perf_counter() - start, 4)

        # --- run LLM ---
        start = time.perf_counter()
        res = chat(
            model=m,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                    "images": [encode_image(os.path.join(folder_path, prefix + ".jpg"))]
                }
            ]
        )
        t4 = round(time.perf_counter() - start, 4)

        summary = res.message.content.strip()
        length = len(summary.split())

        # --- write CSV ---
        start = time.perf_counter()
        writer.writerow([
            prefix, m,
            t1, t2, t3, t4,
            round(time.perf_counter() - start, 4),
            length
        ])
        out.flush()

        print(f"   txt={t1}s | json={t2}s | prompt={t3}s | API={t4}s | len={length}")

out.close()
print("\n🎉 PROFILING DONE! CSV saved:", csv_file)
