
print("========== NEXUS GPT: BYTE TOKENIZER ==========")

test_texts = [
    "Hello GPT!",
    "Hello 😊",
    "ನಮಸ್ಕಾರ",
    "Hello ನಮಸ್ಕಾರ 😊"
]

for text in test_texts:

    encoded_bytes = text.encode("utf-8")
    byte_ids = list(encoded_bytes)

    decoded_bytes = bytes(byte_ids)
    decoded_text = decoded_bytes.decode("utf-8")

    print("\nOriginal text:", text)
    print("Byte IDs:", byte_ids)
    print("Number of bytes:", len(byte_ids))
    print("Decoded text:", decoded_text)
    print("Round-trip successful:", decoded_text == text)
