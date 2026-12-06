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

def inferance(prompt):
  r = requests.post("http://localhost:11434/api/generate", json={
    "model" : "llama3.2",
    "prompt" : prompt,
    "stream" : False  
  }) 

  response = r.json()
  return response

df = joblib.load('embeddings.joblib')

question = input("Ask a question :")
question_embedding = create_embedding([question])[0]
# print(question_embedding)

# Find similarities of question embaddings with other embeddings
similarities = cosine_similarity(np.vstack(df["embedding"]), [question_embedding]).flatten()
print(similarities)
top_results = 5
max_indx = similarities.argsort()[::-1][0:top_results]
# print(max_indx)
new_df = df.loc[max_indx]
# print(new_df[["title", "number", "text"]])

prompt = f'''I am teaching JavaScript in my Sigma web development course. Here are video subtitle chunks containing video title, video number, start time in seconds, end time in seconds, the text at that time:

{new_df[["title", "number", "start", "end", "text"]].to_json(orient="records")}
---------------------------------
"{question}"
User asked this question related to the video chunks, you have to answer in a human way (dont mention the above format, its just for you) where and how much content is taught in which video (in which video and at what timestamp) and guide the user to go to that particular video. If user asks unrelated question, tell him that you can only answer questions related to the course
'''

with open("prompt.txt", 'w')as f:
  f.write(prompt)

response = inferance(prompt)["response"]
print(response)

with open("response.txt", 'w') as f:
  f.write(response)


# for index, row in new_df.iterrows():
#   print(index, row["title"], row["number"], row["text"])