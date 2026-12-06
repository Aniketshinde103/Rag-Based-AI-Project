import pandas as pd
import numpy as np
import joblib
import requests
from sklearn.metrics.pairwise import cosine_similarity

def create_embedding(text_list):
  r = requests.post("http://localhost:11434/api/embed", json={
    "model" : "bge-m3",
    "input" : text_list
  })

  embedding = r.json()["embeddings"]
  return embedding

df = joblib.load('embeddings.joblib')

question = input("Ask a question :")
question_embedding = create_embedding([question])[0]
# print(question_embedding)

# Find similarities of question embaddings with other embeddings
similarities = cosine_similarity(np.vstack(df["embedding"]), [question_embedding]).flatten()
print(similarities)
top_results = 15
max_indx = similarities.argsort()[::-1][0:top_results]
# print(max_indx)
new_df = df.loc[max_indx]
# print(new_df[["title", "number", "text"]])

for index, row in new_df.iterrows():
  print(index, row["title"], row["number"], row["text"])