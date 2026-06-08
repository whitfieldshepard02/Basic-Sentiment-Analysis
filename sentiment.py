import csv
from unittest.mock import sentinel
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


sentiments = []
wordSentiments = []
lines = []

tones = ["positive", "neutral", "negative"]
numTones = [4, 2, 0]


# I removed most of the file path because it will differ for everyone and a security risk
with open("train.csv", newline='', encoding="latin-1") as file:
    reader = csv.reader(file)
    
    for row in reader:
        wordSentiments.append(row[3])
        sentiments.append(0)
        lines.append(row[1])

for i in range(len(wordSentiments)-1):
    if(wordSentiments[i] == "positive"):
        sentiments[i] = 4
    elif(wordSentiments[i] == "neutral"):
        sentiments[i] = 2
    else:
        sentiments[i] = 0
        
        
    

X_train, X_val, Y_train, Y_val = train_test_split(lines, sentiments, test_size=.2, random_state=42, stratify=sentiments)
vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=.9)

X_train_vec = vectorizer.fit_transform(X_train)
X_val_vec = vectorizer.transform(X_val)

clf = LogisticRegression(max_iter=5000)
clf.fit(X_train_vec, Y_train)

from sklearn.metrics import classification_report, accuracy_score

Y_pred = clf.predict(X_val_vec)

print("Accuracy:", accuracy_score(Y_val, Y_pred))
print(classification_report(Y_val, Y_pred, labels=numTones, target_names=tones))

def predict(text):
    vec = vectorizer.transform([text])
    pred_id = clf.predict(vec)[0]
    if(pred_id == 4):
        pred_id = "positive"
    elif(pred_id == 2):
        pred_id = "neutral"
    else:
        pred_id = "negative"
    return pred_id

print(predict("Great job!"))
print(predict("I hate you"))
print(predict("Fix this now"))
sentence = ""
while True:
    sentence = input("Write a sentence: ")
    if(sentence == "quit"):
        break
    else:
        print(predict(sentence))
