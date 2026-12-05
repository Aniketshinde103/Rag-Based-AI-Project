import requests
import json
import os
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def create_embedding(text_list):
  r = requests.post("http://localhost:11434/api/embed", json={
    "model" : "bge-m3",
    "input" : text_list
  })

  embedding = r.json()["embeddings"]
  return embedding

jsons = os.listdir("jsons")
my_dict = []
chunk_id = 0

for json_file in jsons:

  with open(f"jsons/{json_file}", 'r') as f:
    content = json.load(f)
  print(f"Creating Embeddings for {json_file}")
  embeddings = create_embedding([c["text"] for c in content["chunks"]])

  for i, chunk in enumerate(content["chunks"]):
    chunk["chunk_id"] = chunk_id
    chunk["embedding"] = embeddings[i]
    chunk_id += 1
    my_dict.append(chunk)
    if i==5:
      break
  break

df = pd.DataFrame(my_dict)
print(df)

question = input("Ask a question :")
question_embedding = create_embedding([question])[0]
# print(question_embedding)

# Find similarities of question embaddings with other embeddings
similarities = cosine_similarity(np.vstack(df["embedding"]), [question_embedding]).flatten()
print(similarities)
top_results = 3
max_indx = similarities.argsort()[::-1][0:top_results]
print(max_indx)
new_df = df.loc[max_indx]
print(new_df[["title", "number", "text"]])