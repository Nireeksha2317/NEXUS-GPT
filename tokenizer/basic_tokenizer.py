
import re

# =====================================
# NEXUS GPT - SPECIAL TOKENIZER
# =====================================

class BasicTokenizer:

    def __init__(self):

        self.special_tokens = [
            "<PAD>",
            "<UNK>",
            "<BOS>",
            "<EOS>"
        ]

        self.word_to_id = {}
        self.id_to_word = {}

    # Split words and punctuation separately
    def tokenize(self, text):

        return re.findall(r"\w+|[^\w\s]", text.lower())

    # Build vocabulary
    def build_vocabulary(self, text):

        tokens = self.tokenize(text)

        unique_tokens = sorted(set(tokens))

        # Add special tokens first
        for token in self.special_tokens:

            token_id = len(self.word_to_id)

            self.word_to_id[token] = token_id
            self.id_to_word[token_id] = token

        # Add normal tokens
        for token in unique_tokens:

            if token not in self.word_to_id:

                token_id = len(self.word_to_id)

                self.word_to_id[token] = token_id
                self.id_to_word[token_id] = token

    # Convert text into numerical IDs
    def encode(self, text):

        tokens = self.tokenize(text)

        token_ids = []

        # Beginning of sequence
        token_ids.append(self.word_to_id["<BOS>"])

        for token in tokens:

            token_id = self.word_to_id.get(
                token,
                self.word_to_id["<UNK>"]
            )

            token_ids.append(token_id)

        # End of sequence
        token_ids.append(self.word_to_id["<EOS>"])

        return token_ids

    # Convert numerical IDs back into text
    def decode(self, token_ids):

        tokens = []

        for token_id in token_ids:

            token = self.id_to_word[token_id]

            if token in ["<PAD>", "<BOS>", "<EOS>"]:
                continue

            tokens.append(token)

        # Reconstruct punctuation
        text = ""

        for token in tokens:

            if token in [".", ",", "!", "?", ";", ":"]:
                text += token

            elif text:
                text += " " + token

            else:
                text = token

        return text


# =====================================
# TEST TOKENIZER
# =====================================

tokenizer = BasicTokenizer()

training_text = """
I love artificial intelligence.
GPT is a language model.
I am building my own GPT.
Wow!
"""

tokenizer.build_vocabulary(training_text)

sentence = "I love GPT!"

tokens = tokenizer.tokenize(sentence)

encoded = tokenizer.encode(sentence)

decoded = tokenizer.decode(encoded)

print("========== NEXUS GPT TOKENIZER ==========")

print("Original Text:", sentence)
print("Tokens:", tokens)
print("Vocabulary:", tokenizer.word_to_id)
print("Encoded IDs:", encoded)
print("Decoded Text:", decoded)
