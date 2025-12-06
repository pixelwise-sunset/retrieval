# from openai import OpenAI

# client = OpenAI(
#     api_key="sk-R8zHK3lvCBsuAkZo42Cc8116F96e4bC1B4723e1502B6E5Df",
#     base_url="https://api.apiyi.com/v1"
# )

# response = client.chat.completions.create(
#     model="gpt-5.1",
#     messages=[
#         {"role": "user", "content": "Hello!"}
#     ]
# )

# print(response.choices[0].message.content)

import csv
import json
import time
from openai import OpenAI

# ==== 配置 ====
INPUT_CSV = "origin_summary.csv"      # 原始 summary CSV
OUTPUT_CSV = "summary_scored.csv"
TEACHER_MODEL = "gpt-5.1"            # 用作评分的 LLM
TEMPERATURE = 0.0                    # 确保稳定评分
WEIGHTS = {"informative": 0.45, "coverage":0.30, "fluency":0.15, "conciseness":0.10}

client = OpenAI(
    api_key="sk-R8zHK3lvCBsuAkZo42Cc8116F96e4bC1B4723e1502B6E5Df",
    base_url="https://api.apiyi.com/v1"
)

# ==== Teacher 调用函数 ====
def score_summary(summary_text, target_len):
    system_prompt = "你是一个学术摘要评分专家，仅根据 summary 内容评分。请返回严格 JSON，不要额外文本。"
    user_prompt = f"""
请根据以下 summary 评分，0-100 分整数：
1. informative: 信息量，越详细越高。
2. coverage: 逻辑和结构完整性，越完整越高。
3. fluency: 语言流畅性，语法通顺越高。
4. conciseness: 是否接近目标长度 {target_len} 词，±15% 高分。
返回 JSON 格式：
{{"informative":<int>,"coverage":<int>,"fluency":<int>,"conciseness":<int>,"notes":""}}
Summary:
{summary_text}
"""
    try:
        start = time.perf_counter()
        res = client.chat.completions.create(
            model=TEACHER_MODEL,
            messages=[
                {"role":"system","content":system_prompt},
                {"role":"user","content":user_prompt}
            ],
            max_tokens=512
        )
        rt = time.perf_counter() - start
        raw = res.choices[0].message.content.strip()

        # 提取 JSON
        first = raw.find('{')
        last = raw.rfind('}')
        jtext = raw[first:last+1] if first!=-1 and last!=-1 else raw
        j = json.loads(jtext)

        # 强制整数范围
        for k in ["informative","coverage","fluency","conciseness"]:
            j[k] = max(0, min(100, int(round(j[k]))))

        # 计算 composite
        composite = sum(j[k]*WEIGHTS[k] for k in WEIGHTS)
        j["composite"] = round(composite,2)
        j["rt"] = round(rt,3)
        j["raw"] = raw
        return j
    except Exception as e:
        return {"informative":None,"coverage":None,"fluency":None,"conciseness":None,"composite":None,"error":str(e)}

# ==== 批量处理 CSV ====
with open(INPUT_CSV,"r",encoding="utf-8") as f_in, open(OUTPUT_CSV,"w",newline="",encoding="utf-8") as f_out:
    reader = csv.reader(f_in)
    writer = csv.writer(f_out)
    header = next(reader)
    # 评分列
    writer.writerow(header + ["informative","coverage","fluency","conciseness","composite","notes","teacher_raw","response_time"])
    
    for row in reader:
        file_prefix, model, length_str, summary, error_message, resp_time = row[:6]
        target_len = int(length_str)
        result = score_summary(summary, target_len)
        writer.writerow(row + [
            result.get("informative"),
            result.get("coverage"),
            result.get("fluency"),
            result.get("conciseness"),
            result.get("composite"),
            result.get("notes",""),
            result.get("raw",""),
            result.get("rt")
        ])
        print(f"Scored: {file_prefix} | {model} | {length_str} words -> Composite: {result.get('composite')}")
