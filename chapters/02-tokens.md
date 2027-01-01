---
chapter_id: tokens
---

# Tokens

By the end of this chapter you can build a byte-pair encoding tokenizer from scratch, choose its vocabulary size by measuring what each size costs, and read the tokenizer of an open language model well enough to apply its merges by hand. Every model in the rest of the book reads the store's text through the tokenizer you build here.

The store sells furniture and home goods online, and its product names and descriptions have to be cut into pieces before any model can read them. [Chapter 1](#predicting-the-next-word) cut the product names into words, because the text already has spaces between words and around punctuation. That choice was quick and it fell short in two ways. The bigram model couldn't give any probability to a word it never saw in training, such as `barstools`, and that broke it. And it treated `chair` and `chairs`, or `48` and `49`, as unrelated words, with nothing learned about one carried over to the other.

A **token** is the unit of text a language model reads and writes: a word, part of a word or a punctuation mark, as cut by the model's tokenizer. Model limits and prices are counted in tokens. The choice of tokens is also behind the first of the two problems, so this chapter fixes the tokens. The second needs more than tokens can give, and [chapter 4](#words-as-vectors) takes it up. The chapter measures three ways to cut the store's text into tokens: words, characters, and the middle ground that most open generative models use, byte-pair encoding. Then it opens one of those models' tokenizers and takes it apart.

## Words leave gaps {#words-leave-gaps}

Cutting text into words gives a model tokens that carry meaning, which is why [chapter 1](#predicting-the-next-word) started there. The cost is the vocabulary. A **vocabulary**, for a language model, is the fixed set of tokens, words or pieces of words, that it can read and predict. It's built from training text, so a word that first appears later may be missing from it. When every token is a whole word, a missing word is out of reach. An **out-of-vocabulary** (OOV) word is one that isn't in the fixed list of words a model was built with, so the model has no entry for it. Systems swap it for a placeholder or split it into smaller known pieces. In text with names, numbers and new products, there are always some. [Chapter 1](#smooth-unseen-pairs) swapped them for `<unk>`; this chapter works towards splitting them.

The validation names are the 10% of the store's products that no model learns from, kept aside to show how a model handles text it hasn't seen. Those names show how far words fall short. Count the validation words the training names never use, and sort them into rare words and ordinary ones:

[Example: unseen-words](../examples/unseen-words.py)

Of the validation words, {{out:unseen-words:share never seen in training}} never occur in training, and {{out:unseen-words:share of them that are rare words, most often product lines' names}} of those are rare words, most often product lines' names, which [chapter 1](#load-the-store-text) prints as `[name]`. The rest are ordinary words that happen to miss the training names, such as `neutral` and `noise-free`. A word-level model can't predict any of them, can't score text that contains them without special handling, and can't relate `noise-free` to `noise` and `free`, which it knows well.

A larger training set would shrink the gap but never close it, because the catalog keeps adding product lines. Of the {{out:unseen-words:different words in training names}} different words in the training names, {{out:unseen-words:words seen once in training}} occur only once, which is common for product lines and model numbers, and a word seen once gives a model almost nothing to learn from anyway.

**Working rule:** Measure the out-of-vocabulary rate of your text on held-out data before choosing word tokens. As a rule of thumb, if more than a percent or two of held-out words are unseen, as in the store's names, don't use words as tokens. Word tokens remain reasonable for text with a closed vocabulary, such as a fixed set of commands.

## Characters cover everything {#characters-cover-everything}

Going to the other extreme fixes the gap. If every character is a token, the vocabulary is tiny and almost nothing is out of it: a new product line is spelled with the same letters as an old one. The price is length. Each word becomes several tokens, so the model has more steps to predict, and the context it needs, such as the start of a product's name, is many more tokens back.

Test whether characters close the gap for the store's names. Compare the characters in training and validation names, and count the validation names' tokens both ways:

[Example: character-tokens](../examples/character-tokens.py)

Characters rarely miss, but they make the text long. Only {{out:character-tokens:validation characters never seen in training}} characters in the validation names never appear in the training names. As words, the validation names are {{out:character-tokens:validation tokens as words}} tokens; as characters, {{out:character-tokens:validation tokens as characters}}, or {{out:character-tokens:characters per word}} characters for each word, counting the spaces. A model reading characters has to predict `c`, `o`, `f`, `f`, `e`, `e` before it gets to the point where a word model starts: knowing that `table` is likely next.

Characters also leave a last, small gap. The {{out:character-tokens:validation characters never seen in training}} unseen characters are a soft hyphen and a `t` with a cedilla, and a character tokenizer can't spell a word that contains one. Open models close that gap by working with bytes instead. A **byte** is a unit of eight bits that can hold one of 256 values. UTF-8, the usual text encoding, stores every character in every language as one to four bytes, so 256 symbols, one for each value, are enough to spell any text. A vocabulary that starts from all 256 therefore leaves no character out ([Radford et al., 2019](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf), section 2.2), and the tokenizer read later in this chapter starts there.

Longer sequences cost in two ways. Every step a model takes is computation, so {{out:character-tokens:characters per word}} times as many steps means at least {{out:character-tokens:characters per word}} times the work, and more for the models of later chapters, whose cost grows faster than the length. And every model in this book looks back over a limited window of tokens; in characters, that window covers that many times fewer words.

**Working rule:** Use characters as tokens only for small experiments, or as a fallback inside a larger scheme, as the next sections do. Check how many characters per word your text has, since that factor multiplies every sequence length and every training step.

## Merge the most frequent pair, again and again {#merge-frequent-pairs}

Words are too coarse and characters too fine, so the method most open generative models use, SmolLM2 among them, sits between them. **Byte-pair encoding**, or BPE, is a way to cut text into tokens. It starts from single characters or bytes and repeatedly merges the adjacent pair that occurs most often in the training text, so that common words end up as one token while rare ones stay in pieces. It began as a data-compression method, which Sennrich, Haddow and Birch adapted to cut words into pieces for translation models ([Sennrich et al., 2016](https://aclanthology.org/P16-1162/)). This chapter's version starts from characters, and the algorithm is short:

1. Spell every word in the training text as characters, and mark its end with `</w>`, so a merge never joins one word to the next.
2. Count every adjacent pair of symbols, weighting each word by how often it occurs.
3. Merge the most frequent pair into one new symbol everywhere, and add it to the vocabulary.
4. Repeat from step 2, as many times as the vocabulary size you want.

Once the merges are learned, you have a tokenizer. A tokenizer is the fixed procedure that cuts text into tokens, the units a language model reads, and turns the model's output back into text. Models use different ones, so the same text can give different token counts. A BPE tokenizer is the list of merges, in the order they were learned, applied to the characters it starts from. To encode a word, spell it as characters and apply the merges in the same order.

Eight merges, run by hand on the training names, are enough to show every step. Each merge prints as it happens, and the last line shows how `table` is spelled after all eight:

[Example: merge-pairs-by-hand](../examples/merge-pairs-by-hand.py)

The first merges attach the end marker to common last letters, such as `e` with `</w>`, because so many of the store's words end in `e`, `r` or `d`. Then common pieces inside words appear, such as `in`, `an` and `st`. After eight merges, `table` is spelled `t a b l e</w>`: still mostly characters. With thousands of merges, common words such as `table` become single tokens, while rare words stay split into pieces that other words share.

That's the idea that solves [chapter 1](#predicting-the-next-word)'s first problem. Frequent words get their own tokens, so sequences stay short. Rare and new words are spelled from pieces the model has seen, so any word spelled with characters the training text contains is in reach. BPE doesn't solve the second problem: as the [next section](#train-the-store-tokenizer) shows, a frequent word and its plural can each become a whole token with nothing in common.

**Working rule:** Learn merges from the training split only, as you would any other model, and keep the order of the merges, since encoding depends on it. Break ties between equally frequent pairs by a fixed rule, so the same text always gives the same tokenizer.

## Train the store's tokenizer {#train-the-store-tokenizer}

The algorithm in the [previous section](#merge-frequent-pairs) recounts every pair after every merge, which is fine for eight merges and too slow for thousands. The book's shared module `lib.bpe` runs the same algorithm, but counts pairs once and, after each merge, updates only the words the merge changed, keeping the counts in a heap so the most frequent pair is always on top. It learns thousands of merges in seconds, and gives the same merges the plain version does: the hand-written example asserts that its eight merges match `lib.bpe.train`.

The store's tokenizer learns 4,000 merges from the training names and descriptions together, because the book's models will learn from both. Five short texts, two product names and three pairs of words, show what it does with an unseen word and with similar ones:

[Example: store-tokenizer](../examples/store-tokenizer.py)

Common words come out whole, and an unseen word still gets a spelling. `sled coffee table` is three tokens, one per word. The word `barstools`, which [chapter 1's](#unseen-pairs-break-the-model) bigram model couldn't handle because the training names never contain it, comes out as `bar` and `stools</w>`, two pieces the tokenizer knows well. The training text holds {{out:store-tokenizer:different words in training text}} different words, and the tokenizer's vocabulary has {{out:store-tokenizer:tokens in the vocabulary}} tokens: the {{out:store-tokenizer:characters and the end marker}} characters of the training text and the end marker, one new token for each of the 4,000 merges, and `<unk>`, which stands for any character the training text never contained.

The last three lines of the output show what BPE doesn't do. `chair` and `chairs` are both common, so each became a whole token, and the two tokens share nothing. `48` is one token and `49` two, `4` and `9</w>`. And `noise-free` splits into pieces that share nothing with `noise`. Tokens give every word a spelling, not a meaning; relating them is the job of [chapter 4](#words-as-vectors).

A model still has to learn what a new product line is, but it can at least predict one, and give it a probability.

**Working rule:** Train the tokenizer on the same text your model will learn from, here names and descriptions together, so frequent words in that text become single tokens. Build it once and use it for every model you compare; the book's models all read the store's text through `lib.bpe.store_tokenizer()`.

## Choose how many merges {#choose-how-many-merges}

[The previous section](#train-the-store-tokenizer) used 4,000 merges; this one shows why. The number of merges sets the vocabulary size, and it's the one real choice in a BPE tokenizer. More merges make sequences shorter, which saves computation. But each new token covers rarer text, and a token the training text shows only a few times gives a model too little to learn from: the same problem as rare words, in a new place.

Learning 16,000 merges once and reading the first 0, 1,000, 2,000, 4,000, 8,000 and 16,000 of them gives six tokenizers. The first k merges of a longer run are exactly the merges a k-merge run would learn. Each one gets three measures: the different tokens the training text uses, the tokens each validation word becomes, and the share of those different tokens that the training text shows fewer than 20 times. The first and the last of those are about token types. A **token type** is a distinct token, counted once however often it appears. Cut into words, the sentence "the cat saw the dog" has five tokens but four token types, because "the" appears twice. Before reading the table, decide what each end should show:

[Example: vocabulary-size](../examples/vocabulary-size.py)

The store's tokenizer sits where sequences are short and few tokens are rare. At 4,000 merges, a validation word takes {{out:vocabulary-size:tokens per word at 4,000 merges}} tokens on average, and {{out:vocabulary-size:rare token types at 4,000 merges}} of the token types are rare, about as few as at 2,000.

With no merges, every token is a character, so tokens are frequent but words are long: a word takes more than five tokens, and {{out:vocabulary-size:rare token types with characters only}} of the token types are rare, because the descriptions contain unusual characters. With many merges, words are short but rare types pile up: from 8,000 merges the rare share climbs, and at 16,000 it's {{out:vocabulary-size:rare token types at 16,000 merges}}, because most of the extra merges cover words the training text barely contains.

{{fig:merges-trade-off}} draws both measures for {{out:figure-merges-trade-off:settings drawn}} settings, from no merges to 16,000, with tokens per word above and the share of rare token types below, on one merge axis.

![Tokens per word falls steeply and then flattens, while the share of rare token types falls to a low point and then climbs](../examples/figures/merges-trade-off.svg "Tokens per word, and the share of rare token types, for 0 to 16,000 merges")

[Example: figure-merges-trade-off](../examples/figure-merges-trade-off.py)

Tokens per word falls steeply and then flattens, and the rare share falls to a low and then climbs, with no reversal across the grid. The low sits at {{out:figure-merges-trade-off:merges with the fewest rare token types}} merges. The finer grid also shows where the climb steepens, which the vocabulary-size example's settings don't: the steepest rise per merge runs from {{out:figure-merges-trade-off:steepest rise in rare token types starts at merges}} to {{out:figure-merges-trade-off:steepest rise in rare token types ends at merges}} merges, where the share reaches {{out:figure-merges-trade-off:rare token types at 12,000 merges}}. That is the trade-off: fewer merges leave longer words, and more merges leave more rare types.

The vocabulary size also sets part of the model's size. A neural language model, from [chapter 5](#a-neural-language-model) on, stores a vector of numbers for every token in its vocabulary, and scores every token in the vocabulary at every step it predicts. A vocabulary four times as large means four times as many of those vectors to learn, and four times as many scores to compute at every step, whatever the text. For the small models this book trains on a laptop, that cost matters as much as sequence length.

So the store's tokenizer uses 4,000 merges: past that, each merge buys little length and adds a token that the book's small models can't learn well. Large open models use vocabularies of tens of thousands of tokens or more, SmolLM2's has {{out:smollm2-tokens:SmolLM2 vocabulary}}, because they learn from far more text, so even their rarer tokens occur often enough.

**Working rule:** Choose the number of merges by measuring, on your training text, the share of rare token types, and on held-out text, the tokens per word; stop where tokens per word stops falling much and rare types start climbing. Scale the vocabulary with the training text; as a rule of thumb, a small model on a few million words wants thousands of merges, not tens of thousands.

## Read an open model's tokenizer {#read-an-open-tokenizer}

Open language models ship their tokenizer as a file beside their weights. Reading one shows the same ideas at a larger scale, plus a few choices the store's tokenizer didn't have to make. This book uses SmolLM2, an open language model by Hugging Face whose weights and tokenizer anyone can download, under the Apache 2.0 licence ([model card](https://huggingface.co/HuggingFaceTB/SmolLM2-360M)). The book keeps a copy of its tokenizer file in `examples/data/smollm2-tokenizer/`, fetched at a pinned revision by `prep/smollm2_tokenizer.py`, so the examples run offline. The examples read it with the tokenizers library, {{version:tokenizers}}, the library the file was made for.

Encode three product names both ways, and count each tokenizer's tokens per validation name:

[Example: smollm2-tokens](../examples/smollm2-tokens.py)

SmolLM2's vocabulary has {{out:smollm2-tokens:SmolLM2 vocabulary}} tokens, against the store tokenizer's {{out:store-tokenizer:tokens in the vocabulary}}, because it was trained on far more text than furniture names. Three differences in its output are worth naming:

- **Spaces are part of tokens.** `Ġ` stands for a space: `Ġtable` is "table" with the space before it. Instead of marking where a word ends, as the store's `</w>` does, this tokenizer keeps each word's leading space, so the text can be rebuilt exactly, spaces included.
- **Every digit is its own token.** `48` becomes `4` and `8`, and `6.5` becomes `6`, `.` and `5`. Splitting digits stops the vocabulary from filling with numbers, each seen a few times, and treats all numbers the same way.
- **A word at the start of a text has no space before it, so it's a different token.** SmolLM2's vocabulary has `Ġsled` as one token, but not `sled` without the space, so a name that starts with `sled` gets `s` and `led`, as the last lines of the output show. And `barstools`, which SmolLM2's vocabulary lacks as a whole word, splits into `bar`, `st` and `ools`, as the first lines show.

A tokenizer trained on your own text does slightly better on it. The store's tokenizer uses {{out:smollm2-tokens:tokens per validation name, store}} tokens per validation name and SmolLM2's uses {{out:smollm2-tokens:tokens per validation name, SmolLM2}}, against {{out:smollm2-tokens:tokens per validation name, words}} words. The edge is partly because the store's tokenizer doesn't split numbers into digits, and partly because SmolLM2 spends a separate `Ġ` token before every number that follows a space and splits each name's first word, which has no space before it.

**Working rule:** Use an open model's tokenizer exactly as shipped, whenever you use one; a model only understands the tokens it was trained on. Count tokens with that tokenizer, not words, whenever you budget for context length or cost. When you train your own model on narrow text, train your own tokenizer on that text.

## Apply SmolLM2's merges by hand {#apply-merges-by-hand}

SmolLM2's tokenizer file looks like a black box until you see that it holds the same thing the store's tokenizer does: a list of merges, in order. The file, `tokenizer.json`, has three parts that matter here. The first works before any merging. A pre-tokenizer is an early stage of a tokenizer: it splits text into rough pieces, such as words and punctuation, before the main step turns each piece into tokens. No token can then cross from one piece to the next. Here the main step is merging, and the pre-tokenizer's own steps, which the example prints by name, split digits apart one at a time, then split words with their leading spaces and map every byte to a printable character, which is where `Ġ` comes from. The pattern that finds the words is GPT-2's, and so is that mapping, its `bytes_to_unicode` ([GPT-2's encoder](https://github.com/openai/gpt-2/blob/master/src/encoder.py)). The second part is a list of merges, ranked by when they were learned, and the third is the vocabulary, which gives each token its number.

Check the file's merges: cut three product names into pieces with the pre-tokenizer's two steps, merge the pieces by hand, earliest-learned pair first as the [store's tokenizer](#train-the-store-tokenizer) does, and compare the result with the library's tokens:

[Example: merges-by-hand](../examples/merges-by-hand.py)

The tokens made by hand match the library's for all three names, which the example asserts. That's all SmolLM2's tokenizer does to these names; it also defines special tokens, matched before any of these steps. It differs from the store's in its pre-tokenizer and its training text, but it encodes text by repeatedly merging the earliest-learned pair, as the store's does.

The match is worth checking because subtle differences in how text is split matter downstream. A model trained on one tokenizer and fed another's tokens reads nonsense without raising an error, since every token number is valid. The same thing happens, and is harder to spot, when one version of a tokenizer differs from another in how it handles spaces or digits.

**Working rule:** Treat a tokenizer as part of a model: version it with the model, load it from the model's own files, and test it on your own text whenever you upgrade either one. When two tokenizers disagree on even one token for the same text, find out why before you trust anything a model built on them says.

## What goes wrong in production {#tokens-in-production}

Tokens decide what a model can see, and most tokenizer problems show up far from the tokenizer:

- **A mismatched tokenizer fails silently.** A model given another tokenizer's token numbers reads valid numbers that mean the wrong things, and produces confident nonsense. Ship the tokenizer file with the model, and test them together.
- **Costs are counted in tokens.** Context limits and per-token prices apply to tokens, not words. The store's names take {{out:smollm2-tokens:SmolLM2 tokens per word}} tokens per word in SmolLM2's tokenizer; text full of numbers, codes or another language takes more. Measure your own text.
- **Numbers are hard.** A tokenizer that splits digits apart makes a model reason about `48` as two tokens; one that doesn't gives `48` and `49` unrelated tokens. Either way, expect models to handle sizes and quantities worse than words, and check them separately.
- **Special tokens can be typed.** A special token is an entry in a language model's vocabulary that marks structure instead of standing for text, such as the end of a document or the start of a turn in a conversation. Open models write it as a string, such as `<|endoftext|>`. If text a user typed contains such a string and the tokenizer turns it into the special token, the model reads a control signal the user shouldn't be able to send. Check how your tokenizer handles special-token strings in untrusted text.
- **New text drifts from the training text.** A tokenizer trained on last year's catalog splits this year's product lines into more pieces. Measure tokens per word on new text from time to time; a steady rise means the tokenizer is falling behind its text.

## What this chapter decided {#tokens-decisions}

- **The book's models read the store's text as byte-pair encoding tokens.** Words left {{out:unseen-words:share never seen in training}} of validation words out of the vocabulary, and characters made sequences {{out:character-tokens:characters per word}} times as long as words. BPE avoids both: any word spelled with characters the training text contains can be encoded, and common words are single tokens. It doesn't relate words to each other, such as `chair` and `chairs`; that's [chapter 4](#words-as-vectors)'s job.
- **The store's tokenizer learns 4,000 merges from the training split's names and descriptions,** in `lib.bpe.store_tokenizer()`. At that size, a word averages {{out:vocabulary-size:tokens per word at 4,000 merges}} tokens, and few token types are too rare to learn. More merges shorten sequences a little and add many rare tokens.
- **Each word ends with `</w>`, so merges never cross words.** Open models such as SmolLM2 attach the space to the next word instead; both keep word boundaries visible to the model.
- **Open models are always used with their own tokenizers.** A model only understands the token numbers it was trained on, so [chapter 10](#inside-an-open-model) reads SmolLM2's model with the tokenizer this chapter took apart, and every recording of an open model in this book names the tokenizer it used.
- **Perplexities from different tokenizers aren't comparable.** A model that predicts more, smaller tokens takes more steps and has a different perplexity on the same text, so every comparison of models in this book uses the store's tokenizer, and [chapter 3](#counting-further-back) starts that comparison over on its tokens.
