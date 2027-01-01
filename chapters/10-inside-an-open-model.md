---
chapter_id: inside-an-open-model
---

# Inside an open model

By the end of this chapter you can read an open language model with what this book has built: count where its parameters go, work out what it costs to run, score text with it fairly against a model with a different tokenizer, find the attention patterns of chapter 6 in its heads, test what it copies, and learn what its size buys on the store's text, and what it doesn't.

[Chapter 9](#choosing-the-next-token) ended with descriptions from the store's own model that need checking before anyone reads them. That model is the small transformer that chapters 6 to 9 built, trained and used on one furniture and home-goods catalog.

**SmolLM2-360M** is a small open language model from Hugging Face with about 360 million parameters, released under the Apache 2.0 licence. It's small enough to run on a laptop without a graphics card. It continues text, and wasn't trained to follow instructions. It's built from the same parts as the store's model, as [chapter 7](#the-transformer-block) showed. But small is relative: it has more than two hundred times as many parameters, and was trained on 4 trillion tokens ([model card](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/blob/f8027fd0eaeea54caa13c31d31b9fdc459c38b49/README.md)) of web text, code, mathematics and synthetic textbooks ([Allal et al., 2025](https://arxiv.org/abs/2502.02737), section 6). The question this chapter asks is whether a free, downloadable model trained on that much more text could do the jobs of the store's own model: suggesting the next word in the search box, and predicting descriptions. [Chapter 2](#read-an-open-tokenizer) read SmolLM2's tokenizer; this chapter reads the model.

Running SmolLM2 needs PyTorch and a download of about {{out:open-model-memory:SmolLM2-360M, weights in 16-bit numbers, in GB}} gigabytes, its weights stored as 16-bit numbers, so it ran once, like the [book's other recorded results](#train-with-pytorch).

This chapter reads the model as it was before any tuning; [chapter 11](#from-predicting-to-following) reads its tuned version. A **base model** is a language model that has been trained only to predict the next token, before any further training to follow instructions or chat. Given a question, it tends to continue the text, not answer it. The store's model was trained that way too.

The script `recordings/open_model.py` loaded the base model at a pinned revision. A pinned revision is one exact version of a repository, such as a published model's files, named by its full commit hash instead of a branch or tag. It makes sure that a later download gets the same files. The script ran the model on the store's text and saved what this chapter reads: every weight's shape, its scores on the store's validation names and descriptions, its heads' attention habits, [chapter 6](#attention)'s copying test and [chapter 8](#training-a-small-model)'s search-box prefixes. A second script, `recordings/open_model_family.py`, downloaded only the configuration files of SmolLM2's three sizes, also at pinned revisions. The examples read both recordings, in `examples/data/recorded/`, through `lib.open_model`.

## Count the parameters at scale {#parameters-at-scale}

The parts are familiar, so the first question is where the parameters sit. [Chapter 7](#count-the-parameters) counted the store's model by part: {{out:transformer-parameters:total}} parameters, {{out:transformer-parameters:embedding's share of the total}} of them in the embedding table it shares with its output.

Run the same count on SmolLM2's recorded weights, and watch which part now holds the most:

[Example: open-model-parameters](../examples/open-model-parameters.py)

The balance has shifted from the store's model. The feed-forward layers hold {{out:open-model-parameters:feed-forward}} of SmolLM2's {{out:open-model-parameters:total}} parameters. The embedding table, still shared with the output, holds {{out:open-model-parameters:embedding (shared with the output)}}, attention {{out:open-model-parameters:attention}}, and the normalization gains almost nothing. The blocks grow with the number of layers times the square of the width, and the embedding table, for a fixed vocabulary, only with the width, so as a model grows, the blocks take over.

Attention holds fewer parameters than {{out:open-model-parameters:query heads}} full heads would, because the heads are grouped. **Grouped-query attention** is a form of attention in which several query heads share one set of keys and values. It shrinks the store of keys and values that a model keeps while generating, so long texts take less memory. Here each layer has {{out:open-model-parameters:query heads}} query heads but only {{out:open-model-parameters:key and value heads}} heads of keys and values, each shared by {{out:open-model-family:SmolLM2-360M, query heads per key and value head}} query heads ([Ainslie et al., 2023](https://arxiv.org/abs/2305.13245)). The weights show it. One layer's query weights have the shape {{out:open-model-parameters:one layer's query weights}}, and its key weights {{out:open-model-parameters:one layer's key weights}}, a third as many numbers. Per layer, with the head size being the width divided by the number of query heads:

attention parameters = 2 × width² + 2 × width × key and value heads × head size

for the query and output weights, then the key and value weights. A [later section](#cost-to-run) measures what the sharing saves during generation, when a model keeps every layer's keys and values for every earlier token; Ainslie and colleagues found it costs little in quality.

**Working rule:** Count an open model's parameters by part from its weights before you use it, and read the shapes for its design choices: tied embeddings, grouped keys and values, a gated feed-forward layer. Expect the blocks, not the embeddings, to hold most of a large model's parameters.

## Compare a family's sizes {#grow-the-same-design}

SmolLM2 comes in three sizes, each built from the same parts, and their configurations show how a model's makers spend more parameters. Each configuration file gives the layers, the width, the heads and the feed-forward width, and those are enough to count every parameter, part by part, with the arithmetic of [chapter 7](#count-the-parameters) and the formula above. `lib.open_model.parameters` does it.

Count all three sizes from their recorded configurations, and check the 360M count against the weights the first recording saved:

[Example: open-model-family](../examples/open-model-family.py)

The count from the 360M model's configuration matches its recorded weights exactly, {{out:open-model-family:SmolLM2-360M, parameters}} counted against {{out:open-model-family:SmolLM2-360M, parameters in the recorded weights}} recorded. Width, not depth, is where most of the largest model's extra parameters went: SmolLM2-1.7B has {{out:open-model-family:SmolLM2-1.7B, layers}} layers, fewer than either smaller size's {{out:open-model-family:SmolLM2-135M, layers}} and {{out:open-model-family:SmolLM2-360M, layers}}, at a width of {{out:open-model-family:SmolLM2-1.7B, width}}, much wider than either's {{out:open-model-family:SmolLM2-135M, width}} and {{out:open-model-family:SmolLM2-360M, width}}.

The embedding table's share falls as the models grow, from {{out:open-model-family:SmolLM2-135M, embedding's share}} to {{out:open-model-family:SmolLM2-360M, embedding's share}} to {{out:open-model-family:SmolLM2-1.7B, embedding's share}}, because all three share one vocabulary while their blocks grow. And the largest differs in more than size. It doesn't group keys and values, and has {{out:open-model-family:SmolLM2-1.7B, query heads per key and value head}} query head per key and value head, where the two smaller ones share each among {{out:open-model-family:SmolLM2-360M, query heads per key and value head}}. Its feed-forward layer is {{out:open-model-family:SmolLM2-1.7B, feed-forward width}} wide, four times its width, where the 360M model's is {{out:open-model-family:SmolLM2-360M, feed-forward width}}, 8/3 of its width. And its rotary positions turn more slowly, with a base of {{out:open-model-family:SmolLM2-1.7B, RoPE base}} against {{out:open-model-family:SmolLM2-360M, RoPE base}}.

**Working rule:** Count a model's parameters from its configuration, and check the count against its weights; a mismatch means you've misread a detail. Compare a family's sizes to see how its makers scaled the design, and don't assume a larger model differs from a smaller one only in size.

## Count what it costs to run {#cost-to-run}

Parameters set what a model can learn; they also set what it costs to run. Its weights have to sit in memory, at two bytes each in 16-bit formats, the form SmolLM2's weights are stored in ([model card](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/blob/f8027fd0eaeea54caa13c31d31b9fdc459c38b49/README.md)). Generation adds a second cost, which [chapter 9](#decoding-in-production) noted. The **key and value cache**, or KV cache, is memory in which a language model keeps each layer's keys and values for the tokens already processed. Generating the next token then doesn't recompute them, but the cache grows with the length of the text. Each token adds:

cache per token, in bytes = layers × 2 × key and value heads × head size × 2

counting a key and a value per layer, and two bytes per number.

Budgeting needs, for each size, the weights, the cache per token and the cache for the longest text the models are set up for, {{out:open-model-memory:longest text, in tokens}} tokens, with and without grouped keys and values:

[Example: open-model-memory](../examples/open-model-memory.py)

Grouping keys and values keeps the 360M model's cache small. It takes {{out:open-model-memory:SmolLM2-360M, key and value cache per token, in KB}} kilobytes per token, so one text of the longest length needs {{out:open-model-memory:SmolLM2-360M, cache for the longest text, in GB}} gigabytes, a third of the {{out:open-model-memory:SmolLM2-360M, cache for the longest text without grouping, in GB}} it would need without grouping.

A service writing many descriptions at once keeps one cache per text, so with long texts the caches can outgrow the weights. The 1.7B model, which doesn't group keys and values, needs {{out:open-model-memory:SmolLM2-1.7B, key and value cache per token, in KB}} kilobytes per token, and {{out:open-model-memory:SmolLM2-1.7B, cache for the longest text, in GB}} gigabytes for one long text, about half its {{out:open-model-memory:SmolLM2-1.7B, weights in 16-bit numbers, in GB}} gigabytes of weights.

For the smallest size, grouping decides whether one long text's cache outgrows the weights. Without grouping, SmolLM2-135M's cache passes its weights at {{out:figure-kv-cache-grows:text length at which the cache without grouping passes the weights, in tokens}} tokens, inside the longest text; with grouping, it doesn't reach them within that text. {{fig:kv-cache-grows}} draws both caches against text length, each growing in a straight line, with the weights as the dashed line: the ungrouped line crosses it part way along, and the grouped line stays under it to the end.

![Without grouping, the smallest model's cache passes its weights part way through the longest text; grouped, it stays under them](../examples/figures/kv-cache-grows.svg "SmolLM2-135M's key and value cache against text length, with and without grouping, beside its weights' memory")

[Example: figure-kv-cache-grows](../examples/figure-kv-cache-grows.py)

**Working rule:** Budget a model's memory as its weights plus one cache per text in progress, computed from its configuration. Prefer models that group keys and values when you serve long texts or many at once, and cap the text length you allow to what you've budgeted for.

## Score the store's text with a general model {#score-the-store-text}

A model with two hundred times the parameters, trained on more than a million times as many tokens as the store's catalog holds, might be expected to predict the store's text better than the store's own small model. Testing that takes care, because the two models use different tokenizers: SmolLM2's vocabulary of {{out:open-model-parameters:vocabulary}} tokens splits text differently from the store's, so their [perplexities per token](#score-with-perplexity) count different things. What they share is the text. **Perplexity per word** measures how well a language model predicts a text, lower being better, averaged over words instead of tokens. Because models split text into tokens differently, it lets models with different tokenizers be compared. It divides a model's total log-probability of a text by the number of words in it, instead of by its number of tokens, before turning it back into a count. In symbols, for a text of W words whose tokens the model gives probabilities p₁ to pₙ, however many tokens that takes:

perplexity per word = exp(−(log p₁ + … + log pₙ) / W)

Dividing each model's total by the same number of words puts both on one scale, however many tokens each spent.

Each model scores the same events. For a name, the store's model starts from `<s>` and SmolLM2 from its own start token, `<|endoftext|>`, and both predict the name's words and then its end: `<sep>` for the store's model, a newline for SmolLM2. For a description, both are given the name and predict the description's words and its end. The names are the first {{out:open-model-on-the-store:validation names scored}} validation names, and the descriptions are [chapter 8's](#compare-on-descriptions) {{out:open-model-on-the-store:descriptions scored}} products. The recording also scored each name after a label, `Product name: `, to test whether telling SmolLM2 what it's reading helps.

Which model scores the store's names better per word, and by how much? Decide before reading on. Then compute the store's model's scores in NumPy, read SmolLM2's from the recording, and compare them per token and per word:

[Example: open-model-on-the-store](../examples/open-model-on-the-store.py)

The small model wins on both kinds of text, by a wide margin on names. Per word, the store's model scores {{out:open-model-on-the-store:names, per-word perplexity, the store's model}} on the names against {{out:open-model-on-the-store:names, per-word perplexity, SmolLM2-360M}} for SmolLM2, and {{out:open-model-on-the-store:descriptions, per-word perplexity, the store's model}} on the descriptions against {{out:open-model-on-the-store:descriptions, per-word perplexity, SmolLM2-360M}}. Per token, on these names, the store's model scores {{out:open-model-on-the-store:names, per-token perplexity, the store's model}} and SmolLM2 {{out:open-model-on-the-store:names, per-token perplexity, SmolLM2-360M}}. Per token hides the gap, because SmolLM2 spends more tokens on each of the store's words.

Telling SmolLM2 it's reading a product name doesn't close the gap. After the label, it scores {{out:open-model-on-the-store:names after a label, per-word perplexity, SmolLM2-360M}} per word, no better than without. So the gap isn't that SmolLM2 doesn't know a name is coming; it's the names themselves. Our judgement, untested here, is that two features of the store's text account for much of it: many names begin with a product line's made-up name, which the store's model has seen across its catalog, and the store's text is lowercased with spaces around its punctuation, unlike most of what SmolLM2 learned from.

The lesson isn't that small models are better. A model predicts best the kind of text it learned from: SmolLM2 knows far more English than the store's model, and little of the store's habits. Teaching it those habits takes further training on the store's text, which [chapter 11](#adapt-a-model) describes.

**Working rule:** Compare models with different tokenizers per word, or per character, on exactly the same text and events, never per token. Before choosing a large general model over a small one trained on your own text, measure both on your text; size doesn't make up for text unlike anything the model learned from.

## Find the same heads at scale {#same-heads-at-scale}

[Chapter 6](#attend-to-the-previous-token) measured the store's model's heads by their habits, against an [even spread](#attend-to-the-previous-token), which puts 1 / (i + 1) of a position's weight on each of the i + 1 tokens position i can see. The same measures work on any model, and SmolLM2 has {{out:open-model-heads:heads in all}} heads to measure.

Look at each head's recorded average weight on the previous token and on the first token, over the first {{out:open-model-heads:texts averaged}} of the {{out:open-model-on-the-store:descriptions scored}} products scored above, each text a name, a newline and its description. The even spread is averaged the same way, so the two can be set side by side:

[Example: open-model-heads](../examples/open-model-heads.py)

A few heads specialize sharply. {{out:open-model-heads:heads with more than half their weight on the previous token}} heads put more than half their weight on the previous token, and the strongest puts {{out:open-model-heads:the most weight a head puts on the previous token}} there, against an even spread's {{out:open-model-heads:an even spread's weight on the previous token, and on the first}}. The store's model's most previous-token head, measured the same way, put {{out:previous-token-heads:its weight on the previous token}} on the previous token. With hundreds of heads, a model can afford to give a few of them one narrow job.

The first token's weight is the larger surprise. In the first four layers, heads put {{out:open-model-heads:average weight on the first token, layers 1 to 4}} of their weight on it on average; from layer 5 on, {{out:open-model-heads:average weight on the first token, layers 5 to 32}}, against an even spread's {{out:open-model-heads:an even spread's weight on the previous token, and on the first}}, and {{out:open-model-heads:heads with more than half their weight on the first token}} heads put more than half there. That's the [attention sink](#reach-past-the-window) that Xiao and colleagues found in large models ([Xiao et al., 2024](https://arxiv.org/abs/2309.17453)). They explain it by softmax: a head with nothing useful to attend to still has to put its weight somewhere, and the first token is always there. [Chapter 6](#reach-past-the-window) found the pattern only weakly in the store's model, whose description tokens put {{out:attention-reaches-back:all layers, weight on <s> and <sep>}} of their attention on its two markers, against an even spread's {{out:attention-reaches-back:an even spread's weight on <s> and <sep>}}.

In {{out:figure-first-token-sinks:layers from 5 on in which most heads do}} layers past the fourth, most heads put more than half their weight on the first token. {{fig:first-token-sinks}} draws each head as a dot at its layer, at its weight on the first token. The dashed line is the even spread, a reference to read the dots against, not a fit to them: the highest dot in layers 1 to 4 sits at {{out:figure-first-token-sinks:highest first-token weight, layers 1 to 4}}, and the highest from layer 5 on at {{out:figure-first-token-sinks:highest first-token weight, layers 5 to 32}}.

![Heads in the first four layers put little weight on the first token; from layer 5 on, most heads in most layers put more than half there](../examples/figures/first-token-sinks.svg "Each head's average weight on the first token, by layer, against the even spread")

[Example: figure-first-token-sinks](../examples/figure-first-token-sinks.py)

**Working rule:** Describe a large model's heads by the same measured averages you'd use on a small one, compared with an even spread. Expect a few specialized heads and many that put their weight on the first token, and keep that token when you cut a model's context to save memory.

## Test copying at scale {#copying-at-scale}

[Chapter 6](#test-what-the-model-copies) showed the store's model copying `cover` from a product's name into its description, by changing the name and watching the prediction follow. The same test asks whether SmolLM2 does it too. Whether its training text held this product's text can't be checked, and the test doesn't need it: if SmolLM2 predicted `cover` from memory of the product, taking `cover` out of the name wouldn't move it.

Check SmolLM2's recorded probabilities of `cover` and `set` at one point in the description of `double chaise patio furniture cover`, after `this outdoor patio furniture`, with the name as sold, without `cover`, and ending in `set`:

[Example: open-model-copying](../examples/open-model-copying.py)

Both models copy the next word of an earlier phrase when the phrase repeats. With the name as sold, SmolLM2 gives `cover` {{out:open-model-copying:SmolLM2-360M, name as sold, P(cover)}}. Take `cover` out of the name and it falls to {{out:open-model-copying:SmolLM2-360M, name without cover, P(cover)}}; end the name in `set` and `set` gets {{out:open-model-copying:SmolLM2-360M, name ending in set, P(set)}}.

The store's model behaved the same way, with {{out:copy-from-the-name:name as sold, P(cover)}}, {{out:copy-from-the-name:name without cover, P(cover)}} and {{out:copy-from-the-name:name ending in set, P(set)}} for the name ending in `set`. That copying is the behaviour of [induction heads](#read-trained-heads), heads that find an earlier copy of the current token and attend to what followed it. Olsson and colleagues found them in every model they studied with more than one layer ([Olsson et al., 2022](https://arxiv.org/abs/2209.11895)).

So copying isn't something scale adds; the store's {{out:transformer-parameters:layers}}-layer model learned it too. For a store like this one, the habit is useful and risky at once: a model that copies words from the product's name stays on the product, and one that copies from the wrong product's text spreads its mistake.

**Working rule:** Test a behaviour by changing the input and watching the output, and run the same test on every model you compare. When two models of very different sizes share a behaviour, it's a basic one; look for what differs elsewhere.

## Suggest the next word at scale {#suggestions-at-scale}

The search box is where the store's text matters most. [Chapter 8](#autocomplete-in-the-search-box) found the store's model alone giving `stool` a probability of {{out:transformer-autocomplete:P(stool | outdoor bar), transformer}} after `outdoor bar`, and the mix of the store's model and its counts, the model the search box serves, {{out:transformer-autocomplete:P(stool | outdoor bar), half and half}}.

Here are SmolLM2's three likeliest next tokens after the same five prefixes, each given with nothing before it, the way the store's model got them:

[Example: open-model-autocomplete](../examples/open-model-autocomplete.py)

SmolLM2's suggestions read like general English, not like the store's search box. After `outdoor bar`, `patio bar`, `kitchen bar` and `wine bar`, its likeliest next token is a newline: it takes each prefix as a complete line, likely because short lines like these end in a newline in much of the text it learned from. Its probability of `stool` after `outdoor bar` is {{out:open-model-autocomplete:P(stool | outdoor bar), SmolLM2-360M}}. After `bar` alone, it suggests pieces of longer words, such as `ry` and `ley`, as in `barry` or `barley`. None of that is wrong English; it's the wrong text. A search box needs the store's habits, and the store's own models have them. A search box also has to answer within a keystroke, and the store's model runs a small fraction of SmolLM2's arithmetic per token.

**Working rule:** Don't put a general model in front of shoppers without measuring its suggestions on your own prefixes against what you have. Where a model trained on your text suggests better, keep it, and measure a general model on the jobs where its broader knowledge could matter.

## Set the two models side by side {#side-by-side}

With every measure taken, the two models can be compared in one table. The store's model is the book's own, measured in chapters 6 to 8; SmolLM2-360M is read from its recordings in this chapter.

| | The store's model | SmolLM2-360M |
| --- | --- | --- |
| Parameters | {{out:transformer-parameters:total}} | {{out:open-model-parameters:total}} |
| Layers and width | {{out:transformer-parameters:layers}} layers, {{out:transformer-parameters:width}} wide | {{out:open-model-parameters:layers}} layers, {{out:open-model-parameters:width}} wide |
| Query heads, and key and value heads, per layer | {{out:transformer-parameters:heads}} and {{out:transformer-parameters:heads}} | {{out:open-model-parameters:query heads}} and {{out:open-model-parameters:key and value heads}} |
| Vocabulary | {{out:transformer-parameters:vocabulary}} | {{out:open-model-parameters:vocabulary}} |
| Text, in tokens: the catalog, or tokens trained on | {{out:training-batches:tokens in them}}, the store's catalog | 4 trillion, mostly general text |
| Per-word perplexity on the store's names | {{out:open-model-on-the-store:names, per-word perplexity, the store's model}} | {{out:open-model-on-the-store:names, per-word perplexity, SmolLM2-360M}} |
| Per-word perplexity on the store's descriptions | {{out:open-model-on-the-store:descriptions, per-word perplexity, the store's model}} | {{out:open-model-on-the-store:descriptions, per-word perplexity, SmolLM2-360M}} |
| P(`cover`) when the description repeats the name | {{out:copy-from-the-name:name as sold, P(cover)}} | {{out:open-model-copying:SmolLM2-360M, name as sold, P(cover)}} |
| The most weight one head puts on the previous token | {{out:previous-token-heads:its weight on the previous token}} | {{out:open-model-heads:the most weight a head puts on the previous token}} |

Read down the columns and the pattern of this chapter shows. SmolLM2 is far larger on every measure of size, and both models have learned the same basic behaviours, copying and attending to the previous token. Everything about the store's own text favours the small model, because that's all it learned. The store's choice isn't between a small model and a big one; it's which job each does.

**Working rule:** Set every model you're choosing between side by side on the measures that matter for your jobs, with the same text and the same tests in every column. Choose a model per job, not one model for everything.

## What goes wrong in production {#open-models-in-production}

An open model brings its makers' choices with it, and they don't announce themselves:

- **Its text isn't your text.** SmolLM2 scored the store's names far worse than the store's own small model, and a label didn't help. Measure any model on your own text before you trust it there.
- **Its tokenizer isn't yours.** Per-token numbers from two tokenizers can't be compared; score per word or per character, on the same events.
- **A model's details have to match the code that runs it.** Grouped keys and values, a RoPE base of {{out:open-model-family:SmolLM2-360M, RoPE base}} and tied embeddings are all in SmolLM2-360M's configuration. [Chapter 7](#measure-mismatched-details) measured what a wrong RoPE base costs: a little accuracy and no error. Load models with the code their makers publish, at a pinned version, or check every detail against it.
- **Revisions change.** A model's repository can be updated under the same name. Pin the revision, as `recordings/open_model.py` does, and record it with every result.
- **The first token matters.** Most of SmolLM2's later heads lean on the first token. Keep it when you trim context, and never let a pipeline drop it silently.
- **Size sets speed.** Every generated token runs every layer, so a model a few hundred times larger takes a few hundred times the arithmetic per token. Measure the time per token on the machine you'll serve from, at the text lengths you'll serve, before you promise a response time.
- **Licence and terms travel with the model.** SmolLM2 is Apache 2.0; other open models carry other terms. Check the licence of the exact model and revision before you build on it.

## What this chapter decided {#open-model-decisions}

- **The book's open model is SmolLM2-360M, read from two recordings** at pinned revisions: its run on the store's text, and the configurations of its family. Every example runs without PyTorch or a download, and the results can be checked against what was recorded.
- **Models with different tokenizers are compared per word,** on the same text and the same events: each name's words and its end, from the start token; each description's words and its end, given the name.
- **On the store's text, the store's small model beats SmolLM2,** {{out:open-model-on-the-store:names, per-word perplexity, the store's model}} against {{out:open-model-on-the-store:names, per-word perplexity, SmolLM2-360M}} per word on names, and {{out:open-model-on-the-store:descriptions, per-word perplexity, the store's model}} against {{out:open-model-on-the-store:descriptions, per-word perplexity, SmolLM2-360M}} on descriptions. The search box keeps the mix of the store's model and its counts that [chapter 8](#autocomplete-in-the-search-box) chose.
- **Heads are compared across models by the same measures,** against an even spread. SmolLM2 shows both of [chapter 6](#attention)'s patterns, more sharply: a few heads that specialize in the previous token, and many that put their weight on the first token.
- **Copying from earlier in a text is basic,** shared by a {{out:transformer-parameters:layers}}-layer model and a {{out:open-model-parameters:layers}}-layer one, and tested the same way in both.
- **A model's cost is counted from its configuration before it's served:** its weights, plus one key and value cache per text in progress. Among the SmolLM2 sizes, grouped keys and values cut the 360M model's cache to a third.
