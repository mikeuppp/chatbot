import ast
import os

questions = []
answers = []

# Read the dataset from a local file placed next to this script
data_file = os.path.join(os.path.dirname(__file__), "qa_Electronics.json")

with open(data_file, encoding="utf-8") as f:
  for line in f:
    data = ast.literal_eval(line)
    questions.append(data["question"].lower())
    answers.append(data["answer"].lower())

from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

vectorizer = TfidfVectorizer(stop_words="english")
X_questions = vectorizer.fit_transform(questions)

def conversation(user_input):
  global vectorizer, answers, X_questions

  X_user_input = vectorizer.transform(user_input)
  similarity_matrix = cosine_similarity(X_user_input, X_questions)
  max_similarity = np.amax(similarity_matrix)
  angle = np.rad2deg(np.arccos(max_similarity))

  if angle > 60:
    return "sorry, I did not quite understand that"
  else:
    index_max_similarity = np.argmax(similarity_matrix)
    return answers[index_max_similarity]

def main():
  usr = input("Please enter your username: ")
  print("Q&A support: Hi, welcome to Q&A support. How can I help you?")
  while True:
    user_input = input("{}: ".format(usr))
    if user_input.lower() == "bye":
      print("Q&A support: bye!")
      break
    else:
      print("Q&A support: " + conversation([user_input]))

main()