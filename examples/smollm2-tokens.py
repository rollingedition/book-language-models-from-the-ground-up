"""Encodes three product names with SmolLM2's tokenizer and with the store's, then counts the tokens per validation name
and per word each way. Read the tokens per validation name, which the prose cites."""
from tokenizers import Tokenizer

from lib import bpe
from lib.store import load_products

smollm2 = Tokenizer.from_file("data/smollm2-tokenizer/tokenizer.json").compile()   # the book's pinned copy, read from examples/; compile() gives the tokenizer that encodes
store = bpe.store_tokenizer()

print("SmolLM2 vocabulary:", f"{smollm2.get_vocab_size():,}")
for name in ["set of 2 barstools", "6.5 qt . slow cooker", "48 '' wide genuine leather wingback chair"]:
    print(name)
    print("  SmolLM2:", " ".join(smollm2.tokenize(name)))   # tokenize gives the pieces as text; encode(name).ids would give their numbers
    print("  store:  ", " ".join(store.encode(name)))

names = load_products("validation")["name"]
print("tokens per validation name, SmolLM2:", round(sum(len(smollm2.encode(n).ids) for n in names) / len(names), 2))
print("tokens per validation name, store:", round(sum(len(store.encode(n)) for n in names) / len(names), 2))
print("tokens per validation name, words:", round(sum(len(n.split()) for n in names) / len(names), 2))   # split() on spaces: the store's words
print("sled at the start of a text:", " ".join(smollm2.tokenize("sled coffee table")))
print("sled after a space:", " ".join(smollm2.tokenize(" sled coffee table")))   # the same name, after a space
words_total = sum(len(n.split()) for n in names)
print("SmolLM2 tokens per word:", round(sum(len(smollm2.encode(n).ids) for n in names) / words_total, 2))
