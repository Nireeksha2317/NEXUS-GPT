
from collections import Counter

print("========== NEXUS GPT: BYTE-LEVEL BPE ==========")

# STEP 1: Training corpus
corpus = ["low", "lower", "lowest"]

# STEP 2: Convert text into UTF-8 byte IDs
words = [
    [(byte,) for byte in word.encode("utf-8")]
    for word in corpus
]

print("\nInitial byte representation:")

for word in words:
    print(word)

def get_pair_counts(words):

    pair_counts = Counter()

    for word in words:
        for i in range(len(word) - 1):
            pair = (word[i], word[i + 1])
            pair_counts[pair] += 1

    return pair_counts



def merge_pair(words, pair):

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

                # Combine original byte sequences
                new_token = word[i] + word[i + 1]

                new_word.append(new_token)

                i += 2

            else:

                new_word.append(word[i])

                i += 1

        merged_words.append(new_word)

    return merged_words



# Train BPE
num_merges = 5
learned_merges = []

print("\n========== BYTE-LEVEL BPE TRAINING ==========")

for step in range(num_merges):

    pair_counts = get_pair_counts(words)

    if not pair_counts:
        break

    best_pair = max(pair_counts, key=pair_counts.get)

    words = merge_pair(words, best_pair)

    learned_merges.append(best_pair)

    print(f"\nMerge {step + 1}: {best_pair}")
    print("Updated words:", words)


print("\n========== LEARNED MERGES ==========")

for merge in learned_merges:
    print(merge)

print("\n========== FINAL TOKEN REPRESENTATION ==========")

for word in words:
    print(word)

# STEP 5: Build vocabulary


# Build vocabulary with all 256 possible byte tokens


# Build vocabulary with all 256 byte tokens
# and every token created during BPE training

vocabulary = set()

# Add all individual byte tokens
for byte in range(256):
    vocabulary.add((byte,))

# Add every intermediate and final token
for pair in learned_merges:
    merged_token = pair[0] + pair[1]
    vocabulary.add(merged_token)

# Add tokens remaining in the final training words
for word in words:
    for token in word:
        vocabulary.add(token)

vocabulary = sorted(vocabulary)

token_to_id = {
    token: index
    for index, token in enumerate(vocabulary)
}

id_to_token = {
    index: token
    for token, index in token_to_id.items()
}

print("\nVocabulary size:", len(vocabulary))



def encode(text, learned_merges, token_to_id):

    tokens = [
        (byte,)
        for byte in text.encode("utf-8")
    ]

    for pair in learned_merges:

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

    token_ids = [
        token_to_id[token]
        for token in tokens
    ]

    return token_ids


# Decode token IDs back into text

def decode(token_ids, id_to_token):

    decoded_bytes = []

    for token_id in token_ids:

        token = id_to_token[token_id]

        decoded_bytes.extend(token)

    decoded_text = bytes(decoded_bytes).decode("utf-8")

    return decoded_text


# Test multiple text inputs

test_texts = [
    "lower",
    "Hello GPT!",
    "Hello 😊",
    "ನಮಸ್ಕಾರ",
    "Hello ನಮಸ್ಕಾರ 😊",
    "unseenword123"
]

print("\n========== BYTE-LEVEL BPE TESTS ==========")

for test_text in test_texts:

    encoded_ids = encode(
        test_text,
        learned_merges,
        token_to_id
    )

    decoded_text = decode(
        encoded_ids,
        id_to_token
    )

    print("\nOriginal text:", test_text)
    print("Encoded IDs:", encoded_ids)
    print("Decoded text:", decoded_text)
    print(
        "Round-trip successful:",
        decoded_text == test_text
    )


