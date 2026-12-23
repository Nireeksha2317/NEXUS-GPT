
from collections import Counter
import re

print("========== NEXUS GPT: BPE TOKENIZER ==========")


# ==========================================
# STEP 1: TRAINING CORPUS
# ==========================================

corpus = ["low", "lower", "lowest"]

# Split each training word into characters
words = [list(word) for word in corpus]

print("\nInitial character representation:")

for word in words:
    print(word)


# ==========================================
# STEP 2: COUNT ADJACENT PAIRS
# ==========================================

def get_pair_counts(words):

    pair_counts = Counter()

    for word in words:

        for i in range(len(word) - 1):

            pair = (word[i], word[i + 1])
            pair_counts[pair] += 1

    return pair_counts


# ==========================================
# STEP 3: MERGE SELECTED PAIR
# ==========================================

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

                new_word.append(pair[0] + pair[1])
                i += 2

            else:

                new_word.append(word[i])
                i += 1

        merged_words.append(new_word)

    return merged_words


# ==========================================
# STEP 4: TRAIN BPE
# ==========================================

num_merges = 5

learned_merges = []

for step in range(num_merges):

    pair_counts = get_pair_counts(words)

    if not pair_counts:
        break

    best_pair = max(pair_counts, key=pair_counts.get)

    words = merge_pair(words, best_pair)

    learned_merges.append(best_pair)

    print(f"\nMerge {step + 1}: {best_pair}")
    print("Updated words:", words)


print("\n========== LEARNED BPE MERGES ==========")

for merge in learned_merges:
    print(merge)


print("\n========== FINAL TOKEN REPRESENTATION ==========")

for word in words:
    print(word)


# ==========================================
# STEP 5: APPLY LEARNED MERGES
# ==========================================

def encode_word(word, merges):

    tokens = list(word)

    for pair in merges:

        new_tokens = []
        i = 0

        while i < len(tokens):

            if (
                i < len(tokens) - 1
                and tokens[i] == pair[0]
                and tokens[i + 1] == pair[1]
            ):

                new_tokens.append(pair[0] + pair[1])
                i += 2

            else:

                new_tokens.append(tokens[i])
                i += 1

        tokens = new_tokens

    return tokens


# ==========================================
# STEP 6: BUILD VOCABULARY
# ==========================================

# Include final merged tokens
vocabulary = set(
    token
    for word in words
    for token in word
)

# Include individual characters from training data
for word in corpus:
    vocabulary.update(word)

# Include whitespace and punctuation
vocabulary.update([" ", ",", "!", ".", "?", "'"])

# Unknown token
vocabulary.add("<UNK>")

# Sort vocabulary for consistent IDs
vocabulary = sorted(vocabulary)

token_to_id = {
    token: index
    for index, token in enumerate(vocabulary)
}

id_to_token = {
    index: token
    for token, index in token_to_id.items()
}

print("\n========== BPE VOCABULARY ==========")
print("Vocabulary:", vocabulary)
print("Token to ID:", token_to_id)


# ==========================================
# STEP 7: ENCODE TEXT INTO TOKEN IDs
# ==========================================

def encode(text, merges, token_to_id):

    # Separate words, whitespace and punctuation
    parts = re.findall(r'\w+|[^\w\s]|\s+', text.lower())

    token_ids = []

    for part in parts:

        # Preserve spaces and punctuation
        if part.isspace() or not part.isalnum():

            if part in token_to_id:
                token_ids.append(token_to_id[part])
            else:
                token_ids.append(token_to_id["<UNK>"])

            continue

        # Apply BPE merges to words
        tokens = encode_word(part, merges)

        for token in tokens:

            if token in token_to_id:
                token_ids.append(token_to_id[token])

            else:
                # Fall back to individual characters
                for character in token:

                    if character in token_to_id:
                        token_ids.append(token_to_id[character])

                    else:
                        token_ids.append(token_to_id["<UNK>"])

    return token_ids


# ==========================================
# STEP 8: DECODE TOKEN IDs
# ==========================================

def decode(token_ids, id_to_token):

    tokens = [
        id_to_token[token_id]
        for token_id in token_ids
    ]

    return "".join(tokens)


# ==========================================
# STEP 9: TEST THE TOKENIZER
# ==========================================

test_texts = [
    "low",
    "lower",
    "lowest",
    "low, lower!",
    "lowly",
    "low xyz"
]

print("\n========== TOKENIZER TESTS ==========")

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
    print("Round-trip successful:", decoded_text == test_text.lower())


print("\n========== NEXUS GPT BPE TOKENIZER READY ==========")
