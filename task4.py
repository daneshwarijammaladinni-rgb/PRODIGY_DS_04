import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob
import re

# Load dataset
df = pd.read_csv("twitter_training.csv", header=None)
df.columns = ["ID", "Topic", "Sentiment", "Text"]

# Remove irrelevant rows
df = df[df["Sentiment"] != "Irrelevant"]

# Text cleaning function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return text

df["Clean_Text"] = df["Text"].apply(clean_text)

# Sentiment polarity using TextBlob
def get_polarity(text):
    return TextBlob(text).sentiment.polarity

df["Polarity"] = df["Clean_Text"].apply(get_polarity)

# Sentiment label based on polarity
def sentiment_label(score):
    if score > 0:
        return "Positive"
    elif score < 0:
        return "Negative"
    else:
        return "Neutral"

df["Predicted_Sentiment"] = df["Polarity"].apply(sentiment_label)

# -----------------------------
# Visualizations
# -----------------------------

# Sentiment distribution
plt.figure(figsize=(6, 4))
sns.countplot(x="Predicted_Sentiment", data=df)
plt.title("Overall Sentiment Distribution")
plt.show()

# Sentiment by topic
plt.figure(figsize=(8, 5))
sns.countplot(x="Topic", hue="Predicted_Sentiment", data=df)
plt.xticks(rotation=45)
plt.title("Sentiment by Topic")
plt.show()

# Polarity distribution
plt.figure(figsize=(8, 4))
sns.histplot(df["Polarity"], bins=30, kde=True)
plt.title("Sentiment Polarity Distribution")
plt.show()