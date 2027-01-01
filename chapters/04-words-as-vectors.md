---
chapter_id: words-as-vectors
---

# Words as vectors

By the end of this chapter you can turn every token of the store's text into a short vector of numbers, so that tokens used in similar ways get similar vectors, by two methods: compressing counts of which tokens appear together, and training a small model to predict each token's neighbours. You'll measure what those vectors know, where they fail, and how they let a model relate text it has never seen to text it has.

[Chapter 3](#counting-further-back) ended on a limit that counting can't get past. Its 4-gram model had seen `patio bar stool` many times, and suggested `stool` after `patio bar`. After `outdoor bar`, which no training name contains, it fell back to generic suggestions, because a count of one context tells it nothing about another. A shopper, or any reader, knows that `outdoor` and `patio` mean nearly the same thing to the store, and a model needs some way to know it too.

Vectors give it one. A vector is a list of numbers, which can be pictured as a point in space: two vectors with similar numbers sit close together. When each word's vector is worked out from how the word is used, closeness between vectors shows how alike two words are. This chapter gives one to every token, and arranges them so that tokens used alike sit close together.

Vectors need text that shows how words get used, and the store, an online seller of furniture and home goods, has plenty of it in its catalog's names and descriptions. Its training split, the 80% of products that models learn from, holds {{out:cooccurrence-counts:training tokens}} tokens of that text, and every vector in this chapter comes from it alone, through the store's tokenizer from [chapter 2](#tokens).

## One-hot vectors know nothing {#one-hot-vectors-know-nothing}

Every model so far has treated tokens as names: `patio` is one entry in a table and `outdoor` another, with nothing linking them. Vectors can say the same thing. **One-hot** encoding turns a category into numbers: each possible value gets its own position, which holds 1 for the value present and 0 for all the others. A model can then use the category without treating it as an amount. Here the categories are tokens, so each token gets a vector as long as the vocabulary, with a 1 in its own position and 0 everywhere else.

Comparing two such vectors shows how little they know. **Cosine similarity** measures how alike two vectors are by the cosine of the angle between them: 1 when they point the same way, 0 at right angles and −1 when they point in opposite directions. It's often used to compare texts that have been turned into vectors. This book uses it to compare tokens. It ignores how long the vectors are and compares only their directions.

Give the 2,000 most frequent tokens of the training text one-hot vectors, and compare `patio` with `outdoor`, with `sofa` and with itself. Those 2,000 are about half of the store tokenizer's vocabulary, which keeps every matrix in this chapter small enough to compute in seconds:

[Example: one-hot-vectors](../examples/one-hot-vectors.py)

A one-hot encoding says the two outdoor words are exactly as unrelated as a patio and a sofa. The cosine similarity of `patio` and `outdoor` is {{out:one-hot-vectors:cosine(patio, outdoor)}}, and so is that of `patio` and `sofa`. Only a token compared with itself scores {{out:one-hot-vectors:cosine(patio, patio)}}. Each vector has {{out:one-hot-vectors:numbers in each vector}} numbers. The 2,000 tokens that get vectors make up {{out:one-hot-vectors:share of training tokens with a vector}} of the training text; the rest are rarer, and this chapter leaves them out. Every pair of different tokens sits at right angles to every other, so nothing learned about one can carry over to another.

That's the same flaw as [chapter 3](#counting-further-back)'s counts, in another form. A model that reads one-hot vectors has to learn about every token separately, from the contexts that token itself appears in. Rare tokens get little, and unseen combinations get nothing.

**Working rule:** Don't feed one-hot vectors to a model that needs to relate tokens to each other. Use them only as an index, as the next sections do, to look up a learned vector for each token.

## Describe a token by the tokens around it {#describe-by-neighbours}

The way out is to describe a word by the company it keeps. Two words that appear among the same neighbours, such as `patio` and `outdoor`, which both turn up near `furniture`, `chair` and `umbrella`, are likely to mean similar things, even if they rarely appear together. So describe each token by its neighbours: count, for every pair of tokens, how often one appears near the other. How near is a choice. A **co-occurrence window** is the number of words on either side of a word that count as its neighbours when you tally which words appear together. Here it's two tokens either side, and it never reaches across the gap between two products' texts. Each token's row of counts is then a vector of what it appears near.

Count co-occurrences in the training split's names and descriptions, and list what sits most often near `patio`:

[Example: cooccurrence-counts](../examples/cooccurrence-counts.py)

Of the {{out:cooccurrence-counts:tokens near patio, counting repeats}} tokens within two places of `patio`, counting a token again each time it appears there, the most frequent are disappointing: a comma, `or`, `with`, `your` and a full stop, before the first word with anything to do with patios, `furniture`. Those tokens appear near almost everything, because they're everywhere. A row of raw counts mostly says how common each neighbour is, not what's special about the token whose row it is.

So raw counts make poor vectors. Two tokens that both appear often will look alike because they share the same frequent neighbours, commas and `with`, whatever they mean. What matters is which neighbours a token has more often than you'd expect from how common those neighbours are.

**Working rule:** Count co-occurrence within a small window, two to five tokens, in text the model will learn from, and never across document boundaries. Don't use the raw counts as vectors: reweight them, as the next section does, so frequent neighbours stop dominating.

## Weigh co-occurrence by surprise {#weigh-by-surprise}

The fix compares each count with what chance would predict. If `patio` and `furniture` appeared independently of each other, they'd co-occur about as often as their separate frequencies imply. **Pointwise mutual information**, or PMI, compares how often two words appear together with how often they would by chance: it's the logarithm of the ratio between the two. It's positive for words that appear together more than chance predicts, and negative for those that do so less. In symbols, for tokens a and b ([Church and Hanks, 1990](https://aclanthology.org/J90-1003/)):

PMI(a, b) = log [ P(a, b) / (P(a) · P(b)) ]

where P(a, b) is the share of all co-occurrence counts that are of a and b together, and P(a) and P(b) are each token's share. This chapter keeps only the scores above zero. **Positive PMI** (PPMI, from pointwise mutual information) is a score of how much more often two words appear together than chance would predict, with every negative score set to zero. Negative scores are dropped because a pair that scores below chance has usually been seen too rarely to trust. The book's shared module `lib.vectors` computes it from the co-occurrence counts of the [previous section](#describe-by-neighbours), in three lines: the count chance would predict for each pair, the log of the real count over it, and zero wherever that's negative or the pair never occurs:

```python
expected = counts.sum(1, keepdims=True) * counts.sum(0, keepdims=True) / total
pmi = np.log(counts / expected)
return np.where(counts > 0, np.maximum(pmi, 0), 0.0)
```

Reweighting is meant to stop frequent neighbours dominating, so swap the raw counts for PPMI and list `patio`'s strongest neighbours again:

[Example: ppmi-neighbours](../examples/ppmi-neighbours.py)

The commas are gone. The strongest neighbours of `patio` by PPMI are `porch`, `deck`, `backyard`, `sectional`, `furniture` and `garden`: words a person would associate with a patio, ranked by how much more often than chance they appear near it. Most pairs of tokens appear together no more often than chance, which is why {{out:ppmi-neighbours:share of PPMI entries that are zero}} of the PPMI matrix is zero.

PPMI vectors are already useful: two tokens with similar PPMI rows have similar distinctive neighbours. But each vector is still 2,000 numbers long, mostly zeros, and two tokens with related but not identical neighbours, say `deck` and `porch`, can share few nonzero entries.

**Working rule:** Reweight co-occurrence counts with positive PMI before using them as vectors. Expect PMI to overrate pairs of rare tokens, whose few co-occurrences look far above chance; that's one reason to keep only frequent tokens, as this chapter does, or to require a minimum count.

## Compress counts into dense vectors {#compress-into-dense-vectors}

A [PPMI vector](#weigh-by-surprise) of 2,000 numbers, mostly zeros, has a lot of room and little information. Compressing it into a short, dense vector keeps the strongest patterns of co-occurrence, drops the noise, and puts tokens with related neighbours close together even when they share few exact neighbours. The tool for that comes from linear algebra. **Singular value decomposition** (SVD) is a way to break a table of numbers into a set of directions, ordered by how much of the data each explains. Keeping only the first few gives a smaller table that loses as little as possible. Applied to the PPMI rows, it finds the directions that reconstruct them best, so that the first 64 together reconstruct them best of any 64, and weights each by how much of the rows it explains. A token's 64 weighted coordinates along those directions are its new vector.

Vectors like these have a name. An **embedding**, in language processing, is a vector, a list of numbers, that stands for a word, a piece of a word or a longer text. It's worked out from text, so that words used in similar ways get similar vectors. Where a PPMI row is mostly zeros, an embedding is dense, with few or none. The method `lib.vectors.svd_vectors` computes the embeddings, scales each to unit length, and `lib.vectors.nearest` finds the tokens with the highest cosine similarity to any vector.

Six tokens' four nearest neighbours show what the 64 numbers keep:

[Example: svd-neighbours](../examples/svd-neighbours.py)

Every token now has {{out:svd-neighbours:dimensions per token}} numbers, and its neighbours read like a thesaurus built for a furniture store. `patio` and `outdoor` are each other's nearest neighbour, at a cosine similarity of {{out:svd-neighbours:cosine(patio, outdoor)}}, where their one-hot vectors scored zero. `sofa` sits beside `sectional`, `chaise` and `loveseat`; `oak` beside `walnut` and `espresso`, a wood finish; `blue` beside other colours; and `48` beside other sizes in inches.

{{fig:token-map}} draws a handful of these tokens from each of several kinds of word, chosen by hand: each kind starts from one of the tokens above and adds others of its kind. The first of the figure's own directions, not the SVD's, splits the groups: the centres of seating and outdoor lie on one side and those of materials and colours on the other. A direction's sign is a convention, so only the split counts: the centre of seating is at {{out:figure-token-map:centre of seating, first direction}}, and that of materials at {{out:figure-token-map:centre of materials, first direction}}.

![The centres of the seating and outdoor groups fall on one side of the figure's first direction, those of materials and colours on the other](../examples/figures/token-map.svg "Each token's vector as a point, on the two directions along which the vectors spread most. Markers show each group.")

[Example: figure-token-map](../examples/figure-token-map.py)

The picture is a partial view. Judged in all {{out:svd-neighbours:dimensions per token}} dimensions, the average cosine similarity between two tokens from the same group is {{out:figure-token-map:mean cosine within a group}}, and between tokens from different groups {{out:figure-token-map:mean cosine between groups}}. The two drawn directions hold {{out:figure-token-map:variance held by the two drawn directions}} of these vectors' variance, the total spread of the vectors around their average, so the picture leaves out the rest; the similarities are the better test.

None of that was taught. The method never saw a definition of `sofa`, a list of colours or a hint that `48` is a number. It found that these tokens appear among the same kinds of neighbours in the store's text, and the SVD put them close together because of it. That's the property [chapter 3](#counting-further-back)'s counts lacked: whatever a model learns about `patio bar stool` can now carry over, through the embeddings, to `outdoor bar stool`.

**Working rule:** Compress PPMI with SVD to between 50 and 300 dimensions, and check the result the way this section does: list a handful of tokens' nearest neighbours and read them. If the neighbours are mostly frequent function words, the reweighting went wrong; if they're unrelated, the window or the vocabulary is too small.

## Learn vectors by predicting neighbours {#learn-by-predicting-neighbours}

The other way to get embeddings is to learn them by prediction, which is how every neural language model in this book gets its own. **Skip-gram with negative sampling**, used in word2vec, is a way to learn a vector for each word from text. It trains a small model to tell a word's real neighbours from words drawn at random, so that words with similar neighbours end up with similar vectors. Here the words are tokens, and each gets two vectors, one for when it's the centre token and one for when it's a neighbour ([Mikolov et al., 2013a](https://arxiv.org/abs/1301.3781); [Mikolov et al., 2013b](https://arxiv.org/abs/1310.4546)).

For a token and one of its real neighbours, the model scores the pair by the dot product of their vectors, and the score then has to become a probability. The logistic function, or sigmoid, turns any number into one between 0 and 1, so that a score can be read as a probability: 0 gives one half, large positive numbers give nearly 1 and large negative ones nearly 0. In symbols, σ(s) = 1 / (1 + e⁻ˢ). The model then nudges the vectors so that this probability rises.

Real pairs alone aren't enough, because the model also needs pairs to score low. A **noise token** is a token drawn at random from the vocabulary and used as a wrong answer when training word embeddings. The model learns to score real neighbours high and noise tokens low, a method called negative sampling. Each real pair comes with a few noise tokens, whose probability the model nudges down. Repeated over millions of pairs, these nudges bring tokens with the same neighbours together. That's no coincidence: Levy and Goldberg showed that skip-gram with negative sampling, trained this way, in effect factorizes a PMI matrix, shifted down by the log of the number of noise tokens, much as the [SVD](#compress-into-dense-vectors) factorizes PPMI ([Levy and Goldberg, 2014](https://papers.nips.cc/paper_files/paper/2014/hash/b78666971ceae55a8e87efb7cbfd9ad4-Abstract.html)).

Both nudges lower a single number. The skip-gram loss is the error that training lowers when word embeddings are learned by predicting each word's neighbours. With negative sampling, it's low when the model rates real neighbours as likely and randomly drawn words as unlikely. For one pair, it's the surprise at the real neighbour plus the surprise at each noise token's not being one. Write v for the centre token's vector, u for the real neighbour's, and uₙ for each noise token's, with σ the logistic function:

L = −log σ(v·u) − Σₙ log σ(−v·uₙ)

and `lib.skipgram.step` lowers it with three lines of [gradient descent](#take-gradient-descent-steps), where `real` is σ(v·u), `fake` holds σ(v·uₙ) for each noise token, and `rate` is the [step size](#take-gradient-descent-steps):

```python
np.add.at(inputs, centre, -rate * grad_v)                               # move v: towards u, away from each uₙ
np.add.at(outputs, context, -rate * (real - 1)[:, None] * v)            # move u towards v
np.add.at(outputs, noise, -rate * fake[:, :, None] * v[:, None, :])     # move each uₙ away from v
```

Run three updates on one real pair, `patio` and `umbrella`, with `sofa` and `48` as noise tokens. The centre vectors start small and random and the neighbour vectors at zero, as `lib.skipgram.train` starts them:

[Example: skipgram-step](../examples/skipgram-step.py)

Training pulls real neighbours together and pushes random tokens apart, and three updates show it in miniature. Before any update, the neighbour vectors are zero, so every score is zero, and σ(0) is one half: the model knows nothing. After three, `umbrella` scores {{out:skipgram-step:P(umbrella is a real neighbour of patio), after 3 steps}} as a neighbour of `patio`, up from {{out:skipgram-step:P(umbrella is a real neighbour of patio), before}}, and `sofa` and `48` have dropped to {{out:skipgram-step:P(sofa, 48 are real neighbours), after 3 steps}}. That's all training does, millions of times over.

**Working rule:** When you train embeddings, start the second set of vectors at zero and the first at small random values, as `lib.skipgram.train` does, and draw noise tokens in proportion to their frequency raised to the power 0.75, which Mikolov et al. found works better than plain frequency. Check one update by hand before running millions: a probability moving the wrong way means the [gradient](#compute-gradients)'s sign is wrong.

## Compare learned vectors with counted ones {#compare-learned-and-counted}

Training skip-gram on all the store's training text runs millions of updates, and its exact result depends on the machine's floating-point arithmetic, which varies slightly between processors. So it runs once, in `recordings/skipgram.py`, with the book's own code and a fixed seed, and the examples read its saved vectors. Its manifest records the settings: a window of two tokens, 64 dimensions, five noise tokens per pair and two passes over the text. One setting is fixed in `lib.skipgram` rather than recorded: pairs centred on very frequent tokens, such as commas, are mostly skipped, with a threshold of 10⁻⁴, which keeps them from dominating training ([Mikolov et al., 2013b](https://arxiv.org/abs/1310.4546), who suggest around 10⁻⁵ for larger text).

Ask the recorded skip-gram vectors for the same six tokens' neighbours, and compare them with the [SVD's](#compress-into-dense-vectors):

[Example: skipgram-neighbours](../examples/skipgram-neighbours.py)

The model learned to tell real neighbours from noise: its training [loss](#compute-gradients) fell from {{out:skipgram-neighbours:training loss, first batch}} on the first batch to {{out:skipgram-neighbours:training loss, last 100 batches}} on the last hundred. Its neighbours agree with the SVD's on most tokens, `sofa` with `sectional` and `chaise`, `oak` with `walnut` and `espresso`, colours with colours, sizes with sizes, and differ in emphasis on others: skip-gram puts `outdoor` closest to `indoor`, because the two words appear in the same positions in descriptions such as `indoor or outdoor use`.

That difference is worth noticing. Vectors built from neighbours put together words used in the same places, and opposites often are: `indoor` and `outdoor` here, and, in the [next section](#analogies-and-where-they-fail), `small`, whose nearest neighbours include `larger` as well as `smaller`. Similar vectors mean similar use, not similar meaning.

**Working rule:** Treat counted embeddings (PPMI and SVD) and learned ones (skip-gram) as close alternatives: on a few million tokens they give similar neighbours, and counted ones are deterministic and fast. Prefer learned embeddings when they're part of a larger model you're training anyway, as in every later chapter of this book. Never read a high similarity as synonymy without checking for opposites.

## Analogies, and where they fail {#analogies-and-where-they-fail}

Embeddings famously support analogies by arithmetic: if the difference between `chair` and `chairs` is a direction that means "plural", then adding it to `table` should land near `tables`. An analogy, for word vectors, is a question of the form: a is to b as c is to what? It's answered by the word, other than those three, whose vector is nearest to b − a + c, and it tests whether the vectors capture relationships between words. Leaving the question's own tokens out of the search follows [Mikolov et al. (2013a)](https://arxiv.org/abs/1301.3781). It's a neat test, and a good place to see the vectors' limits.

Three analogies on the [skip-gram vectors](#compare-learned-and-counted) show where the arithmetic holds and where it breaks, and the nearest neighbours of three tokens they raise show why:

[Example: analogies](../examples/analogies.py)

Only the first analogy gets the answer you'd expect: `chair` is to `chairs` as `table` is to `tables`, the top answer. The second fails because `lamps` isn't among the 2,000 tokens that have vectors, so the right answer can't be found at all, and the arithmetic returns whatever is nearest. The third fails differently. `light` is in the vocabulary, but `black` is to `white` as `dark` is to `brown`, by the vectors' reckoning. The neighbour lists show why: `light` sits with `lights`, `bulb`, `dimmable` and `candle`, because in the store's text it's mostly a lamp, as in `ceiling light`, not a shade, while `dark` sits with `brown`, `walnut` and `espresso`, the finishes it describes. And `small` sits with `larger` as well as `smaller`: size words appear in the same places, whichever size they name.

Analogies are a demonstration, not a measure. They work for relationships the text expresses consistently and often, such as plurals of common words, and fail for rare words, for words with several senses, and for relationships the text rarely spells out. A model doesn't use analogies; it uses the vectors' positions, and those carry the same strengths and blind spots.

**Working rule:** Don't judge embeddings by analogies; judge them by how much they help the task they're for, as the next section and every later chapter do. When an analogy fails, check whether the answer is in the vocabulary and whether the words mean what you assume in your text.

## Find similar names with vectors {#find-similar-names}

Embeddings for tokens give, with one more step, embeddings for whole texts: average the vectors of a text's tokens, scale the result to unit length, and similar texts get similar vectors. That's a rough version of what search engines call semantic retrieval, finding texts by meaning rather than by matching words, which this book's companion, *A Primer on Search Relevance*, builds properly with a trained model ([semantic retrieval](https://rollingedition.com/primer-on-search-relevance/semantic-retrieval)). Here it tests the one thing this chapter set out to fix: [chapter 3's](#autocomplete-with-more-context) counted model can't relate `outdoor bar` to `patio bar`.

Averaging every training name's skip-gram vectors turns each name into one vector. Rare words, most often a product line's name, print as `[name]`, as [chapter 1](#load-the-store-text) explained. Two queries show what that buys: `outdoor bar`, the prefix that stumped [chapter 3](#counting-further-back)'s 4-gram model, and `patio umbrella`:

[Example: name-vectors](../examples/name-vectors.py)

The averaged vectors put two `patio bar stool` names among the closest to `outdoor bar`, and neither contains the word `outdoor`. That model couldn't make that link, because it had counts for `patio bar stool` and none for `outdoor bar`. The link runs through `outdoor` and `patio`, whose vectors are close. For `patio umbrella`, the closest names are patio and outdoor products, and the top one is an umbrella cover, but none of them is an umbrella itself: averaging lets `patio` outweigh `umbrella`.

Averaging is crude: it forgets word order, so `bar stool` and `stool bar` get the same vector, and it lets frequent tokens drown out the one that matters. But it shows the property every later model in this book is built on: a model that reads embeddings instead of one-hot tokens can carry what it learned about one phrase over to another.

**Working rule:** Average token embeddings when you need a quick, order-free representation of short texts, and expect it to find related items but rank them loosely. For real semantic retrieval, use a model trained for it, as the Primer does. For language modeling, give the model the embeddings themselves and let it learn how to combine them, which [chapter 5](#a-neural-language-model) starts doing.

## What goes wrong in production {#vectors-in-production}

Embeddings carry their training text's habits into everything that uses them:

- **Similar use isn't similar meaning.** `indoor` and `outdoor` sit close together. A system that treats close vectors as interchangeable will happily swap opposites; check the nearest neighbours of the words your product depends on.
- **Rare and new tokens get poor vectors, or none.** This chapter kept 2,000 tokens. A token outside that list has no vector, and a token seen a handful of times has a noisy one. The store's tokenizer has more than twice that many tokens, and a rare word that the tokenizer splits into pieces gets a vector only from those of its pieces that are among the 2,000; a model that learns its own embeddings, as every later chapter's does, covers the whole vocabulary.
- **Vectors reflect the text they came from.** The store's text describes `light` as a lamp, so its vector sits with lighting. Embeddings trained on one domain carry its senses, and its biases, into another.
- **Ship the vectors, not the recipe.** Training embeddings by gradient descent gives slightly different vectors on different processors, which is why this book records them. Store the vectors you ship, with the code and settings that made them.
- **Embeddings go stale.** New product lines and words appear in the catalog; retrain or extend embeddings when the vocabulary drifts, and check neighbour lists for the tokens that matter after each retrain.

## What this chapter decided {#vectors-decisions}

- **Tokens are compared by the cosine similarity of their vectors.** It ignores length and compares direction, and it's what `lib.vectors.nearest` returns. Every vector is scaled to unit length first, so the cosine is a plain dot product and frequent tokens, whose raw vectors are longer, don't win by size.
- **Counted embeddings come from positive PMI compressed with SVD,** over a window of two tokens and the 2,000 most frequent tokens, in `lib.vectors`. On the store's text they put `patio` next to `outdoor`, which one-hot vectors couldn't.
- **Learned embeddings come from skip-gram with negative sampling,** trained once in `recordings/skipgram.py` with the book's own code and a fixed seed, because their exact values depend on the machine. They agree with the counted ones on most tokens.
- **Similar vectors mean similar use.** Opposites such as `indoor` and `outdoor` get close vectors, and analogies work only for relationships the text expresses often, so the book judges embeddings by how much they help a task, never by analogies.
- **Every later model learns its own embeddings,** as part of predicting the next token, starting with [chapter 5](#a-neural-language-model)'s neural language model. This chapter's vectors show that embeddings carry knowledge from one context to another, and the rest of the book's models put that to work.
