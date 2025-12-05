from ollama import chat


for i in range(1000):
    response = chat(
        model="gemma3:27b",
        messages=[
            {
            'role': 'user',
            'content': 'can u see the image?',
            'images': ['/workspace/retrieval/datasets/commercial_extracted/filelist_commercial_batch_14_102-PMC3647279-5-jah3-2-e000078-g6.jpg'],
            }
        ],
    )

    print(response.message.content)


# from ollama import chat
# import time

# model_list = ["llava:13b", "qwen2.5vl:72b", "gemma3:27b", "llama3.2-vision:90b", "llama4:16x17b"]

# for m in model_list:
#     response = chat(
#         model=m,
#         messages=[
#             {
#             'role': 'user',
#             'content': 'can u see the image?',
#             'images': ['/workspace/retrieval/datasets/commercial_extracted/filelist_commercial_batch_14_102-PMC3647279-5-jah3-2-e000078-g6.jpg'],
#             }
#         ],
#     )

#     print(response.message.content)
#     time.sleep(2)
