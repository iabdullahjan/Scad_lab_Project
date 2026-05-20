from flask import Flask, render_template, request, jsonify
import numpy as np
import networkx as nx
import re
import nltk
from nltk.corpus import stopwords
from sklearn.metrics.pairwise import cosine_similarity
import threading

# Download stopwords automatically
nltk.download('stopwords')

app = Flask(__name__)

# ==============================
# READ ARTICLE
# ==============================

def read_article(text):

    sentences = []

    article = re.sub(r'[^a-zA-Z.]', ' ', text)

    article = article.split(".")

    for sentence in article:

        if len(sentence.strip()) == 0:
            continue

        sentences.append(sentence.strip().split(" "))

    return sentences


# ==============================
# SENTENCE SIMILARITY
# ==============================

def sentence_similarity(sent1, sent2, stop_words=None):

    if stop_words is None:
        stop_words = []

    sent1 = [w.lower() for w in sent1]
    sent2 = [w.lower() for w in sent2]

    all_words = list(set(sent1 + sent2))

    vector1 = [0] * len(all_words)
    vector2 = [0] * len(all_words)

    for w in sent1:
        if w in stop_words:
            continue
        vector1[all_words.index(w)] += 1

    for w in sent2:
        if w in stop_words:
            continue
        vector2[all_words.index(w)] += 1

    return cosine_similarity([vector1], [vector2])[0][0]


# ==============================
# BUILD SIMILARITY MATRIX
# ==============================

def build_similarity_matrix(sentences, stop_words):

    similarity_matrix = np.zeros((len(sentences), len(sentences)))

    for idx1 in range(len(sentences)):
        for idx2 in range(len(sentences)):

            if idx1 == idx2:
                continue

            similarity_matrix[idx1][idx2] = sentence_similarity(
                sentences[idx1],
                sentences[idx2],
                stop_words
            )

    return similarity_matrix


# ==============================
# GENERATE SUMMARY
# ==============================

def generate_summary(text, top_n=2):

    stop_words = stopwords.words('english')

    summarize_text = []

    sentences = read_article(text)

    # Safety checks
    if len(sentences) == 0:
        return "No valid sentences found."

    if top_n > len(sentences):
        top_n = len(sentences)

    sentence_similarity_matrix = build_similarity_matrix(
        sentences,
        stop_words
    )

    sentence_similarity_graph = nx.from_numpy_array(
        sentence_similarity_matrix
    )

    scores = nx.pagerank(sentence_similarity_graph)

    ranked_sentence = sorted(
        (
            (scores[i], s)
            for i, s in enumerate(sentences)
        ),
        reverse=True
    )

    for i in range(top_n):
        summarize_text.append(
            " ".join(ranked_sentence[i][1])
        )

    return ". ".join(summarize_text)


# ==============================
# THREADING FUNCTION
# ==============================

def threaded_summary(text, num_sentences, result_holder):

    result_holder['summary'] = generate_summary(
        text,
        num_sentences
    )


# ==============================
# HOME PAGE
# ==============================

@app.route("/")
def home():

    return render_template("index1.html")


# ==============================
# FORM SUBMIT
# ==============================

@app.route("/templates", methods=["POST"])
def original_text_form():

    text = request.form["input_text"]

    number_of_sent = request.form["num_sentences"]

    # Error handling
    if text.strip() == "":

        return render_template(
            "index1.html",
            title="Text Summarizer",
            original_text="",
            output_summary="Please enter some text.",
            num_sentences=1
        )

    try:

        number_of_sent = int(number_of_sent)

    except:

        number_of_sent = 2

    result_holder = {}

    # Threading
    thread = threading.Thread(
        target=threaded_summary,
        args=(text, number_of_sent, result_holder)
    )

    thread.start()

    thread.join()

    summary = result_holder["summary"]

    return render_template(
        "index1.html",
        title="Text Summarizer",
        original_text=text,
        output_summary=summary,
        num_sentences=number_of_sent
    )


# ==============================
# API ROUTE FOR POSTMAN
# ==============================

@app.route('/api/summarize', methods=['POST'])
def api_summarize():

    data = request.json

    text = data.get('text', '')

    num_sentences = int(
        data.get('num_sentences', 2)
    )

    if text.strip() == '':

        return jsonify({
            'error': 'Text is required'
        })

    summary = generate_summary(
        text,
        num_sentences
    )

    return jsonify({
        'summary': summary
    })


# ==============================
# MAIN
# ==============================

if __name__ == "__main__":
app.run(host="0.0.0.0", port=7860)