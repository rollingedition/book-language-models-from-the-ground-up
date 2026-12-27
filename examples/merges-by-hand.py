"""Applies SmolLM2's learned merges by hand, earliest first, to the pieces its pre-tokenizer's steps make of three product names.
The example asserts that the tokens match the library's, which the prose cites."""
import json
import re

from tokenizers import Tokenizer

smollm2 = Tokenizer.from_file("data/smollm2-tokenizer/tokenizer.json").compile()   # the book's pinned copy, read from examples/; only a compiled tokenizer encodes
spec = json.load(open("data/smollm2-tokenizer/tokenizer.json", encoding="utf-8"))
rank = {tuple(m.split(" ")): i for i, m in enumerate(spec["model"]["merges"])}   # lower rank: learned earlier; the file stores each merge as "a b"

# GPT-2's word pattern: a contraction's end, letters or punctuation with the space before them, or spaces. Digits are already apart.
WORDS = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?(?:[^\w\s]|_)+|\s+(?!\S)|\s+|\d")


def pre_tokenize(text):                              # the file's two steps, for one line of plain ASCII text
    parts = re.findall(r"\d|\D+", text)              # Digits: each digit on its own, and the text between digits
    pieces = [piece for part in parts for piece in WORDS.findall(part)]
    return [piece.replace(" ", "Ġ") for piece in pieces]   # ByteLevel's mapping: of these names' bytes, only the space changes


def merge(piece):                                    # apply the learned merges, earliest first, until none applies
    syms = list(piece)
    while len(syms) > 1:
        pairs = [(rank.get(p, len(rank)), i) for i, p in enumerate(zip(syms, syms[1:]))]   # a pair with no merge ranks after all of them
        best, i = min(pairs)                         # the earliest-learned pair; on a tie, the leftmost
        if best == len(rank):
            break
        syms[i:i + 2] = [syms[i] + syms[i + 1]]      # the symbols at i and i + 1, joined into one
    return syms


for name in ["set of 2 barstools", "sled coffee table", "6.5 qt . slow cooker"]:
    by_hand = [token for piece in pre_tokenize(name) for token in merge(piece)]
    print(name, "->", " ".join(by_hand))
    assert by_hand == smollm2.tokenize(name)         # the library's tokens for the same name
steps = [step["type"] for step in spec["pre_tokenizer"]["pretokenizers"]]
assert spec["pre_tokenizer"]["pretokenizers"][0]["individual_digits"]   # the Digits step comes first, and splits digits one at a time
print("pre-tokenizer steps:", ", ".join(steps))
