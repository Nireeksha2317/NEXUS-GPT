
import json
from pathlib import Path
from collections import Counter


class ByteLevelBPETokenizer:

    def __init__(self):

        self.learned_merges = []
        self.token_to_id = {}
        self.id_to_token = {}
        self.vocabulary = []


    # ==========================================
    # STEP 1: COUNT ADJACENT TOKEN PAIRS
    # ==========================================

    def get_pair_counts(self, words):

        pair_counts = Counter()

        for word in words:

            for i in range(len(word) - 1):

                pair = (word[i], word[i + 1])

                pair_counts[pair] += 1

        return pair_counts


    # ==========================================
    # STEP 2: MERGE SELECTED TOKEN PAIR
    # ==========================================

    def merge_pair(self, words, pair):

        merged_words = []

        for word in words:

            new_word = []

            i = 0

            while i < len(word):

                if (
                    i < len(word) - 1
                    and word[i] == pair[0]
                    and word[i + 1] == pair[1]
                ):

                    new_token = word[i] + word[i + 1]

                    new_word.append(new_token)

                    i += 2

                else:

                    new_word.append(word[i])

                    i += 1

            merged_words.append(new_word)

        return merged_words


    # ==========================================
    # STEP 3: TRAIN TOKENIZER
    # ==========================================

    def train(self, corpus, num_merges=5):

        print("========== BYTE-LEVEL BPE TRAINING ==========")

        # Convert text into UTF-8 byte tokens

        words = [
            [(byte,) for byte in word.encode("utf-8")]
            for word in corpus
        ]

        self.learned_merges = []

        # Learn frequent pairs

        for merge_number in range(num_merges):

            pair_counts = self.get_pair_counts(words)

            if not pair_counts:
                break

            best_pair = max(
                pair_counts,
                key=pair_counts.get
            )

            self.learned_merges.append(best_pair)

            words = self.merge_pair(words, best_pair)

            print(
                f"Merge {merge_number + 1}:",
                best_pair
            )

        # Build vocabulary

        vocabulary = set()

        # Add all 256 individual byte tokens

        for byte in range(256):

            vocabulary.add((byte,))

        # Add all intermediate learned tokens

        for pair in self.learned_merges:

            vocabulary.add(pair[0] + pair[1])

        # Add final training tokens

        for word in words:

            for token in word:

                vocabulary.add(token)

        self.vocabulary = sorted(vocabulary)

        # Create token-to-ID mapping

        self.token_to_id = {
            token: index
            for index, token in enumerate(self.vocabulary)
        }

        # Create ID-to-token mapping

        self.id_to_token = {
            index: token
            for token, index in self.token_to_id.items()
        }

        print("Vocabulary size:", len(self.vocabulary))

        print("Training completed!")


    # ==========================================
    # STEP 4: ENCODE TEXT
    # ==========================================

    def encode(self, text):

        tokens = [
            (byte,)
            for byte in text.encode("utf-8")
        ]

        # Apply learned merges in training order

        for pair in self.learned_merges:

            new_tokens = []

            i = 0

            while i < len(tokens):

                if (
                    i < len(tokens) - 1
                    and tokens[i] == pair[0]
                    and tokens[i + 1] == pair[1]
                ):

                    merged_token = tokens[i] + tokens[i + 1]

                    new_tokens.append(merged_token)

                    i += 2

                else:

                    new_tokens.append(tokens[i])

                    i += 1

            tokens = new_tokens

        # Convert tokens into numerical IDs

        token_ids = [
            self.token_to_id[token]
            for token in tokens
        ]

        return token_ids


    # ==========================================
    # STEP 5: DECODE TOKEN IDs
    # ==========================================

    def decode(self, token_ids):

        decoded_bytes = []

        for token_id in token_ids:

            token = self.id_to_token[token_id]

            decoded_bytes.extend(token)

        decoded_text = bytes(decoded_bytes).decode("utf-8")

        return decoded_text


    # ==========================================
    # STEP 6: SAVE TOKENIZER
    # ==========================================

    def save(self, file_path):

        tokenizer_data = {

            "learned_merges": [
                [
                    list(pair[0]),
                    list(pair[1])
                ]
                for pair in self.learned_merges
            ],

            "vocabulary": [
                list(token)
                for token in self.vocabulary
            ]
        }

        file_path = Path(file_path)

        file_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(file_path, "w", encoding="utf-8") as file:

            json.dump(
                tokenizer_data,
                file,
                indent=4
            )

        print("\nTokenizer saved successfully!")


    # ==========================================
    # STEP 7: LOAD TOKENIZER
    # ==========================================

    def load(self, file_path):

        file_path = Path(file_path)

        with open(file_path, "r", encoding="utf-8") as file:

            tokenizer_data = json.load(file)

        # Restore learned merge rules as tuples

        self.learned_merges = [
            (
                tuple(pair[0]),
                tuple(pair[1])
            )
            for pair in tokenizer_data["learned_merges"]
        ]

        # Restore vocabulary as tuples

        self.vocabulary = [
            tuple(token)
            for token in tokenizer_data["vocabulary"]
        ]

        # Rebuild token-to-ID mapping

        self.token_to_id = {
            token: index
            for index, token in enumerate(self.vocabulary)
        }

        # Rebuild ID-to-token mapping

        self.id_to_token = {
            index: token
            for token, index in self.token_to_id.items()
        }

        print("Tokenizer loaded successfully!")


if __name__ == "__main__":

    # Train and save the original tokenizer

    tokenizer = ByteLevelBPETokenizer()

    corpus = ["low", "lower", "lowest"]

    tokenizer.train(corpus)

    tokenizer.save("tokenizer/saved_tokenizer.json")

    # Create a completely new tokenizer

    loaded_tokenizer = ByteLevelBPETokenizer()

    # Load saved data without training again

    loaded_tokenizer.load(
        "tokenizer/saved_tokenizer.json"
    )

    # Test the loaded tokenizer

    test_texts = [
        "lower",
        "Hello GPT!",
        "Hello 😊",
        "ನಮಸ್ಕಾರ",
        "Hello ನಮಸ್ಕಾರ 😊",
        "unseenword123"
    ]

    print("\n========== LOADED TOKENIZER TESTS ==========")

    for test_text in test_texts:

        original_ids = tokenizer.encode(test_text)

        loaded_ids = loaded_tokenizer.encode(test_text)

        decoded_text = loaded_tokenizer.decode(loaded_ids)

        print("\nOriginal text:", test_text)

        print("Original IDs:", original_ids)

        print("Loaded IDs:", loaded_ids)

        print("Decoded text:", decoded_text)

        print(
            "IDs match:",
            original_ids == loaded_ids
        )

        print(
            "Round-trip successful:",
            decoded_text == test_text
        )
