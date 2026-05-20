import unittest

from app import (
    read_article,
    sentence_similarity,
    generate_summary
)

# =========================
# UNIT TESTING CLASS
# =========================

class TestTextSummarizer(unittest.TestCase):

    # =========================
    # TEST read_article()
    # =========================

    def test_read_article(self):

        text = (
            "Artificial Intelligence is amazing. "
            "Python is easy to learn."
        )

        result = read_article(text)

        self.assertTrue(len(result) > 0)

    # =========================
    # TEST sentence_similarity()
    # =========================

    def test_sentence_similarity(self):

        sent1 = ["AI", "is", "good"]

        sent2 = ["AI", "is", "awesome"]

        result = sentence_similarity(sent1, sent2)

        self.assertTrue(result >= 0)

    # =========================
    # TEST generate_summary()
    # =========================

    def test_generate_summary(self):

        text = (
            "Artificial Intelligence is transforming industries. "
            "Machine learning helps automate tasks. "
            "AI is used in healthcare and education."
        )

        summary = generate_summary(text, 2)

        self.assertTrue(len(summary) > 0)


# =========================
# MAIN
# =========================

if __name__ == '__main__':

    unittest.main()