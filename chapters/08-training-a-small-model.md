---
chapter_id: training-a-small-model
---

# Training a small model

By the end of this chapter you can train a small transformer from start to finish and judge the result. You'll turn texts into batches, update the weights with AdamW, set the step size's schedule, read the training curve, measure the model fairly against the counted baseline, and find out what more width, more text and more training buy at this scale, and find where the model beats counting and where it needs counting beside it.

[Chapter 7](#the-transformer-block) assembled the store's model and used its trained weights to check every part. This chapter asks where those weights came from: one training run, recorded in `recordings/transformer.py`. That run taught the model to predict each next token of the store's catalog: the names and descriptions of the furniture and home goods it sells online. The chapter then measures the model on the two jobs it's for: suggesting the next word of a product name in the search box, and predicting descriptions, where text runs long enough for distant context to matter.

As in [chapter 5](#train-with-pytorch), training ran once, in PyTorch. The examples read what it saved: the weights, the curves and the settings, recorded in the run's manifest. To train it yourself, install `recordings/requirements.txt` in its own environment, which adds PyTorch's CPU build, and run `python recordings/transformer.py` from the book's folder: it writes the same files to `examples/data/recorded/transformer/`, and runs on a laptop's processor.

## Turn products into batches {#turn-products-into-batches}

Training starts by turning the store's catalog into numbers the model can learn from. Each product becomes one text: the start marker, the name, the separator `<sep>`, the description and the end marker, tokenized by the [store's tokenizer](#train-the-store-tokenizer). A text longer than the model's limit is cut. Each training step takes a [batch](#take-gradient-descent-steps) of texts at once, so the arithmetic runs on whole matrices, and texts of different lengths are filled out to the longest in the batch with a padding token.

Each text then gives the model one prediction per position. **Inputs**, in training a language model to predict the next token, are a text's tokens without the last one. Each is paired with the token that follows it, the answer the model is trained to give, and the last token has none. Those answers are what the loss is measured against. **Targets** are the correct outputs a model is trained to predict. For a language model they're the training text moved along by one token, so that at each position the target is the token that comes next. So the targets are the text's tokens without the first, and position i is trained to predict token i + 1.

Thanks to the [causal mask](#hide-the-future), one forward pass makes every one of those predictions at once. The loss is averaged over the targets that aren't padding: the padding costs computation but teaches nothing.

Padding is the cost to watch, so build one shuffled epoch's batches as the training script does, and count how much of each batch is padding:

[Example: training-batches](../examples/training-batches.py)

The training split holds {{out:training-batches:training texts}} texts and {{out:training-batches:tokens in them}} tokens. That count includes each text's start, separator and end markers, which [chapter 4's count](#describe-by-neighbours) of {{out:cooccurrence-counts:training tokens}} tokens leaves out, and excludes what the length limit cuts; only {{out:training-batches:texts cut at the length limit, 160 tokens}} of the texts are cut.

Each batch holds {{out:training-batches:texts per batch}} texts, so one pass over the training texts, an [epoch](#stop-at-the-best-epoch), takes {{out:training-batches:steps per epoch}} steps, and the recorded run took {{out:training-batches:steps in the recorded run}} steps over {{out:training-batches:epochs in the recorded run}} epochs.

Over one shuffled epoch, {{out:training-batches:share of targets that are padding, over one shuffled epoch}} of the targets are padding, between {{out:training-batches:least and most padding in a batch}} depending on the batch, because one long description sets the width of every shorter text beside it. Each batch is a rectangle: one row per text, one column per position.

Padding on that scale is waste: nearly half of each forward pass computes predictions the loss then ignores. It doesn't change what the model learns, since padding never counts, but it nearly doubles the cost of each step.

There are two ways to cut that waste. In training a language model, **packing** is placing several short texts end to end in one fixed-length sequence, so that less of each batch is wasted on padding. Krell and colleagues, who found padding up to half of all tokens in common datasets, proposed it with the attention kept from crossing between the texts in a row ([Krell et al., 2021](https://arxiv.org/abs/2107.02027)). Putting texts of similar length in the same batch reduces padding too.

**Working rule:** Build batches as inputs and shifted targets, mask padding out of the loss, and shuffle the texts each epoch with a fixed seed, so the run can be repeated. Measure the share of padding in your batches; if it's large, pack texts or group them by length before you buy a bigger machine.

## Update with AdamW and clipped gradients {#update-with-adamw}

With batches in hand, each step is the loop of [chapter 5](#take-gradient-descent-steps): forward pass, loss, [gradients](#compute-gradients), update. These lines of `recordings/transformer.py` are the whole of it, run once per batch:

```python
        ids = pad([train[i] for i in order[start:start + SETTINGS["batch"]]])
        logits = model(ids[:, :-1])
        loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), ids[:, 1:], ignore_index=index[PAD])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
```

The first three lines are the [previous section](#turn-products-into-batches): a padded batch, inputs without the last token, and a loss over the shifted targets that ignores padding. Two lines differ from [chapter 5](#a-neural-language-model).

[Chapter 5](#train-with-pytorch) used Adam; this script uses AdamW. **AdamW** is an optimizer for training neural networks. It is Adam, which scales each weight's update separately, with weight decay, a small pull of every weight towards zero, applied directly to the weights instead of through the gradient. Loshchilov and Hutter showed that applying the decay this way works better with Adam than adding it to the loss ([Loshchilov and Hutter, 2019](https://arxiv.org/abs/1711.05101)).

**Weight decay** is a training technique that shrinks every weight of a model slightly at each step, in proportion to its size. It keeps weights from growing large, which helps the model avoid memorizing its training data. Here each step reduces a weight by its value times the step size times a decay factor, {{out:learning-rate-schedule:weight decay}} ([PyTorch's AdamW](https://docs.pytorch.org/docs/2.14/generated/torch.optim.AdamW.html)), so a weight stays large only while the training text keeps pushing it there. That makes decay a form of [regularization](#stop-at-the-best-epoch), which chapter 5's window model lacked.

The training script also clips the gradients before each update. **Gradient clipping** is a training safeguard that shrinks the gradients, the signals that update a model's weights, whenever their combined size passes a set limit. It stops one unusual batch from making an update so large that it harms the model. Here the size is a length, measured as if every gradient were one long vector, and when it exceeds 1.0 the script scales them all down to that length ([PyTorch's clip_grad_norm_](https://docs.pytorch.org/docs/2.14/generated/torch.nn.utils.clip_grad_norm_.html)). Pascanu and colleagues proposed clipping for exactly that: rare, very large gradients that would otherwise undo much of what training had learned ([Pascanu et al., 2013](https://arxiv.org/abs/1211.5063)).

**Working rule:** Use AdamW with a modest weight decay, and clip gradients by their combined length. Keep the training step short enough to read whole, so that every choice in it is visible: what the loss ignores, what the optimizer decays and what gets clipped.

## Warm up, then decay the step size {#warm-up-then-decay}

The last line of the loop, `scheduler.step()`, changes the step size after every batch. A **schedule**, or learning-rate schedule, is a plan for how large each update to a model's weights should be as training goes on. A common one rises over the first steps, then falls slowly so that the model settles. The store's model was trained with one of that kind, in two parts.

The rise comes first. **Warm-up** is the opening stretch of training in which the learning rate rises gradually from near zero to its full value. It keeps the first updates small, when they're at their least reliable. Here the step size rises in a straight line for the first {{out:learning-rate-schedule:warm-up steps}} steps, to a peak of {{out:learning-rate-schedule:peak step size}}, as in the transformer paper's schedule ([Vaswani et al., 2017](https://arxiv.org/abs/1706.03762), section 5.3). In Adam's first steps, its running average of squared gradients rests on only a few batches, so its step sizes vary widely; Liu and colleagues showed that warm-up works by reducing that variance ([Liu et al., 2020](https://arxiv.org/abs/1908.03265)).

Then comes the fall. **Cosine decay** is a learning-rate schedule: after any warm-up, the size of each training step falls along half a cosine curve from its peak to a small value. Large early steps cover ground, and small late ones let the model settle. Here the small value is a tenth of the peak, reached at the last step ([Loshchilov and Hutter, 2017](https://arxiv.org/abs/1608.03983)). Settling means coming to rest in a low point of the loss instead of bouncing around it. In symbols, after the warm-up:

rate = peak × (0.1 + 0.9 × ½ (1 + cos(π × progress)))

where progress runs from 0 at the end of the warm-up to 1 at the last step.

Whether the schedule matches the run's is checkable: compute it by hand from the recorded settings, and set it against the step sizes the training script saved every tenth step:

[Example: learning-rate-schedule](../examples/learning-rate-schedule.py)

The hand calculation matches every saved step size. The step size starts at {{out:learning-rate-schedule:step size at step 0}}, peaks at {{out:learning-rate-schedule:step size at step 200}} at the warm-up's end, and is {{out:learning-rate-schedule:step size at step 17,135}} at the last step, a tenth of that peak.

{{fig:learning-rate-schedule}} draws that schedule at every step of the run, with the saved step sizes over it. The top panel shows the whole run, where the warm-up is a sliver at the left edge; the bottom panel zooms in on it. The warm-up is {{out:figure-learning-rate-schedule:share of the run spent warming up}} of the run. The decay fills the rest of the run: the step size first falls to half its peak at step {{out:figure-learning-rate-schedule:first step at or below half the peak}}, and from there to the last step it never rises, staying at or below half the peak for the last {{out:figure-learning-rate-schedule:share of the run from that step to the last}} of the run.

![The step size rises in a straight line to its peak, then falls along a curve that stays below half the peak for the last part of the run](../examples/figures/learning-rate-schedule.svg "The step size at every step of the run, with the saved step sizes over it and the warm-up zoomed in below")

[Example: figure-learning-rate-schedule](../examples/figure-learning-rate-schedule.py)

The decay matters. The comparison run trained for four epochs at the same width, with the same seed and the same batches, so its schedule finished its decay at step {{out:width-data-and-steps:width 128, 4 epochs, steps}}, and at that step it scored {{out:width-data-and-steps:width 128, 4 epochs, perplexity on names}} on the validation names. The recorded run was still near its peak step size at that step, and scored {{out:transformer-training-curve:validation perplexity on names, epoch 4}}. Same data, same steps: the difference is the decay.

**Working rule:** Warm the step size up over the first few hundred steps, then decay it, and match the schedule's length to the run's. Save the step size as training runs, as the training script does, and check it against the schedule you meant: a schedule bug looks like a training problem, and is far easier to find this way.

## Read the training curve {#read-the-training-curve}

With its batches, updates and schedule set, the store's model trained for {{out:training-batches:epochs in the recorded run}} epochs, and the script measured it on the validation split after each one, on names and descriptions separately. It kept the weights from the epoch with the lowest validation loss on names and descriptions added together, as [chapter 5](#stop-at-the-best-epoch) kept its best epoch.

Read as [perplexity](#score-with-perplexity) per token, the recorded curves, epoch by epoch, look like this:

[Example: transformer-training-curve](../examples/transformer-training-curve.py)

Validation perplexity falls until epoch {{out:transformer-training-curve:epoch kept, the lowest name and description losses added together}}, the epoch kept, and then levels off: the last epoch is no better. At the kept epoch it is {{out:transformer-training-curve:validation perplexity on names, kept epoch}} on names and {{out:transformer-training-curve:validation perplexity on descriptions, kept epoch}} on descriptions. As in [chapter 5](#a-neural-language-model), epoch 1's training perplexity is above validation, because it averages over the epoch's first batches, when the model knew nothing. The training column mixes names and descriptions, as the training text does, so it shows the trend, not a number to set beside either validation column.

[Chapter 5](#a-neural-language-model)'s window model stopped improving after epoch {{out:training-curve:epoch kept}}; this model kept improving for far longer. The two runs differ in several ways that could explain it. This model learned from names and descriptions, {{out:training-batches:tokens in them}} tokens, against the window model's {{out:more-text-of-another-kind:training tokens, names}} from names alone; its step size decays; it has weight decay; and attention applies the same weights at every position. The run doesn't separate those reasons. What it does show is the gap between training and validation, which grows every epoch: by the end, the model predicts its training texts far better than new ones, so it's starting to memorize.

Descriptions score lower than names, but that doesn't mean the model is better at descriptions. Each kind of text has its own predictability: descriptions repeat phrases from their templates and their names, and names pack a new product into a few words. Perplexities compare models on the same text, never texts with each other.

**Working rule:** Record validation loss per epoch on each kind of text you care about, and keep the best epoch's weights. Read the gap between training and validation as the warning, not the training loss alone. Never compare perplexities across different kinds of text.

## Compare with the baseline on names {#compare-on-names}

With the training read, the result can be measured. The strongest counted model for names is the [4-gram baseline](#the-baseline) trained on the training names. It scores {{out:transformer-on-names:validation perplexity on names, transformer share 0.0}} on the validation names, the book's yardstick: every model since [chapter 3](#counting-further-back) has been scored on them. The same 4-gram trained on whole texts, names and descriptions, scores {{out:transformer-on-descriptions:this 4-gram, trained on whole texts, validation perplexity on names}} on them, because descriptions dilute its counts of how names run.

The comparison has to count the same predictions. The 4-gram predicts each name's tokens and then its end marker; the transformer predicts each name's tokens and then `<sep>`, which plays the same part, since it marks where the name ends. A name needs nothing after it, so the transformer reads the name alone. Both models score the same {{out:transformer-on-names:validation tokens scored, each name's end included}} predictions.

Make a guess first: can the transformer alone beat the counted baseline that chapter 5's window model couldn't? Then score both models, and mixtures of the two, the way [chapter 5](#mix-with-the-counts) did:

[Example: transformer-on-names](../examples/transformer-on-names.py)

Mixed half and half, the transformer and the counts score {{out:transformer-on-names:validation perplexity on names, transformer share 0.5}} on names, the best of any model in this book on names. Alone, the transformer scores {{out:transformer-on-names:validation perplexity on names, transformer share 1.0}}, slightly worse than the baseline's {{out:transformer-on-names:validation perplexity on names, transformer share 0.0}}.

The transformer alone is far better than [chapter 5's](#a-neural-language-model) window model, which scored {{out:neural-vs-baseline:window model validation perplexity}}, and the mix beats chapter 5's best mix, {{out:mix-neural-and-counts:validation perplexity, network share 0.2}}.

So on names, counting is still hard to beat alone, for the reason [chapter 5](#a-neural-language-model) gave: names are short and formulaic, and three tokens of context see most of what a name holds. But the transformer is wrong in different places from the counts, and the mix gains from both. The share was chosen on the validation names, so the gain is slightly optimistic; the test names stay untouched for the book's final comparison.

**Working rule:** Compare a new model with the strongest baseline you can build on exactly the same predictions, including how each marks the end of a text. When a learned model and a counted one are close, mix them, and choose the share on held-out text.

## Compare on descriptions {#compare-on-descriptions}

The [names comparison](#compare-on-names) favours counting, because names are short. Descriptions run many times longer, and [chapter 6](#test-what-the-model-copies) showed the model copying from the name many tokens back, so this is where its longer reach should pay. A fair baseline here is a 4-gram trained on the same texts the transformer learned from, the name, `<sep>` and description joined, and scored on the same tokens: each description's tokens and its end, with the same text before them.

Put the longer reach to the test on descriptions: fit the 4-gram on every training text, then score it, the transformer and an even mix on the descriptions of the first 500 validation products, leaving out texts cut at the length limit and products with no description. It also splits the tokens, as [chapter 5](#compare-with-the-baseline) did, by whether their three-token context occurs in the training texts:

[Example: transformer-on-descriptions](../examples/transformer-on-descriptions.py)

On descriptions, the transformer beats counting alone: it scores {{out:transformer-on-descriptions:transformer, validation perplexity on descriptions}} on the {{out:transformer-on-descriptions:description tokens scored}} description tokens of {{out:transformer-on-descriptions:products scored}} products, against the 4-gram's {{out:transformer-on-descriptions:4-gram baseline, validation perplexity on descriptions}}. It is the first learned model in this book to beat a counted model of the same text on its own.

The split shows where they differ. {{out:transformer-on-descriptions:description tokens whose 3-token context is in the training texts}} of the tokens have a context the training texts contain, and on those the two models tie: {{out:transformer-on-descriptions:4-gram, seen contexts}} for the 4-gram, {{out:transformer-on-descriptions:transformer, seen contexts}} for the transformer. On the rest, the transformer scores {{out:transformer-on-descriptions:transformer, unseen contexts}} where the 4-gram scores {{out:transformer-on-descriptions:4-gram, unseen contexts}}. Descriptions are formulaic enough that counts do as well as the transformer wherever they have seen the context; where they haven't, the transformer reads further back and relates what it sees to what it learned, and the counts can only back off.

That's also why the mix works so well. Half and half, the two score {{out:transformer-on-descriptions:half and half, validation perplexity on descriptions}}, far below either alone: on any one token, at least one of the two is often confident and right, and the even mix keeps half of that probability, enough to avoid the worst surprises of each.

**Working rule:** Measure a model on the kind of text it will predict, against a baseline that sees the same text, and expect the ranking to change from one kind of text to another. Split the comparison by seen and unseen contexts to see where each model wins. Try a mix before concluding that either model is enough: the mix gained more than any change to either model that this chapter measured.

## What width, data and steps buy {#what-width-data-and-steps-buy}

The recorded model is one choice among many: {{out:transformer-parameters:width}} numbers wide, trained on all the training text for {{out:training-batches:epochs in the recorded run}} epochs. Studies of much larger models found that loss falls smoothly as models get bigger, see more text and train longer, and that bigger models learn more from each token they see ([Kaplan et al., 2020](https://arxiv.org/abs/2001.08361)). For a fixed budget of computation, Hoffmann and colleagues found that model size and training text should grow together ([Hoffmann et al., 2022](https://arxiv.org/abs/2203.15556)). And Muennighoff and colleagues found that repeating the same text for up to about four epochs is nearly as good as new text, with less gained from each further repetition ([Muennighoff et al., 2023](https://arxiv.org/abs/2305.16264)). Whether any of that holds at this toy scale is something to measure, not assume.

So the training script recorded seven cheaper runs beside the main one, each changing one thing:

- three widths, 64, 128 and 256, each trained for four epochs, with every head kept {{out:trained-attention:dimensions per head}} numbers wide;
- random quarters and halves of the training products, each trained for four epochs;
- the same quarter and half trained for as many steps as all the data's four epochs, by repeating them more often.

Which change buys the most? Read the eight runs side by side, each one's size, steps and perplexities at its best and last epochs:

[Example: width-data-and-steps](../examples/width-data-and-steps.py)

**Width** helps a lot, at a price. With the same steps, the names' perplexity falls from {{out:width-data-and-steps:width 64, 4 epochs, perplexity on names}} at width 64 to {{out:width-data-and-steps:width 128, 4 epochs, perplexity on names}} at 128 and {{out:width-data-and-steps:width 256, 4 epochs, perplexity on names}} at 256. On names, the widest model, trained for four epochs, even beats the recorded model trained for sixteen, {{out:width-data-and-steps:width 128, 16 epochs, perplexity on names}}. But width 256 has {{out:width-data-and-steps:width 256, 4 epochs, parameters}} parameters against {{out:width-data-and-steps:width 128, 4 epochs, parameters}} at width 128, and each step costs about that much more.

**New text** helps at no extra cost per step. With the same steps, a random quarter of the products scores {{out:width-data-and-steps:a quarter of the data, 16 epochs, perplexity on names}} on names at its best, half {{out:width-data-and-steps:half the data, 8 epochs, perplexity on names}}, and all of them {{out:width-data-and-steps:width 128, 4 epochs, perplexity on names}}. Doubling the text from half to all gained less than doubling the width from 128 to 256, but it cost no extra computation, and the first doubling, from a quarter to half, gained more than either.

**Repetition** helps for a while, then hurts. A quarter of the text seen four times scores {{out:width-data-and-steps:a quarter of the data, 4 epochs, perplexity on names}}; seen more often, it improves until epoch {{out:width-data-and-steps:a quarter of the data, 16 epochs, best epoch}}, then gets worse, ending at {{out:width-data-and-steps:a quarter of the data, 16 epochs, perplexity on names, last epoch}} after sixteen passes: the model memorizes what it has seen too often. Repeated text never caught up with new text at the same number of steps.

**More steps** help least. The recorded model's sixteen epochs improve on four, {{out:width-data-and-steps:width 128, 16 epochs, perplexity on names}} against {{out:width-data-and-steps:width 128, 4 epochs, perplexity on names}} on names, for four times the steps.

These runs also show the limits of this book's scale. The store's training text is fixed at what its catalog holds, {{out:training-batches:tokens in them}} tokens. SmolLM2-360M, whose design [chapter 7](#the-transformer-block) compared with the store's model, was trained on 4 trillion tokens ([model card](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/blob/f8027fd0eaeea54caa13c31d31b9fdc459c38b49/README.md)), more than a million times as much, which lets a model 960 numbers wide and 32 layers deep keep learning from new text instead of memorizing old.

**Working rule:** Get more text of the kind you'll predict before repeating what you have more than a few times; it costs nothing per step. With computation to spare, try a wider model for fewer epochs before training a narrow one longer, and measure both. Change one thing per run and hold the number of steps fixed where it matters, or the comparison measures two things at once.

## Suggest the next word in the search box {#autocomplete-in-the-search-box}

Averages say how good a model is; the search box shows what that means to a shopper. [Chapter 3's](#autocomplete-with-more-context) 4-gram suggested `&` and `with` after `outdoor bar`, a context no training name contains, and [chapter 5's](#suggest-from-similar-contexts) window model suggested `stool`. A few training descriptions do contain `outdoor bar`, and the transformer learned from them as well as from the names, while the 4-gram learned from names alone.

A shopper would see the transformer's three likeliest next tokens, and those of the half-and-half mix that the [names comparison](#compare-on-names) favoured, after the same five prefixes, each treated as the start of a name. A suggestion of `<sep>` means the model expects the name to end there:

[Example: transformer-autocomplete](../examples/transformer-autocomplete.py)

After `outdoor bar`, the transformer gives `stool` {{out:transformer-autocomplete:P(stool | outdoor bar), transformer}}, where the 4-gram gives it {{out:transformer-autocomplete:P(stool | outdoor bar), 4-gram}}; the mix, at {{out:transformer-autocomplete:P(stool | outdoor bar), half and half}}, still puts it first. The control prefixes show the models aren't suggesting `stool` after every `bar`: after `kitchen bar` and `wine bar` they suggest other continuations, and after `wine bar` both expect, with good reason, that the name may already be complete. After `patio bar`, a context the names contain often, the mix is more confident in `stool` than the transformer alone.

One prefix is an example, not a measure. The measure is the names comparison, and there the mix won. For the search box, that's the model to serve.

**Working rule:** Serve the mix for autocomplete, and test it on rare prefixes as well as common ones, with control prefixes beside each. Treat a single striking suggestion as an illustration of a measured gain, never as the evidence for it.

## What goes wrong in production {#training-in-production}

Training goes wrong in ways that look fine while they happen:

- **Padding wastes computation.** Nearly half of each step's predictions were padding here. Pack texts, or group them by length, before you buy more computation.
- **A schedule bug looks like a model problem.** As a rule of thumb, a warm-up that never ends, or a decay that starts too early, shows up as a loss that falls too slowly; the decay comparison above shows how much a schedule can move the result. Save the step size, and check it against the schedule you meant.
- **Choices made on validation data flatter the result.** The kept epoch and the mixing share were both chosen on the validation split, so its numbers are slightly optimistic. Keep a test split untouched until the end.
- **Repeated text gets memorized.** A small dataset seen many times looks fine on the training loss and poor on new text. Count how many times training sees each text, and prefer new text to more epochs.
- **One model is measured on one kind of text.** The transformer ranked second to the counts on names and first on descriptions. Score every model on each kind of text it will serve before choosing which to deploy.
- **Results depend on the machine.** PyTorch doesn't guarantee identical results across releases or platforms ([Reproducibility](https://docs.pytorch.org/docs/2.14/notes/randomness.html)). Record the weights, the curves and the exact script, as `recordings/transformer.py` does with the script's hash, and keep them together.

## What this chapter decided {#training-decisions}

- **The store's model is trained in one recorded run:** batches of {{out:training-batches:texts per batch}} product texts, AdamW with weight decay {{out:learning-rate-schedule:weight decay}}, gradients clipped, a warm-up of {{out:learning-rate-schedule:warm-up steps}} steps to a peak step size of {{out:learning-rate-schedule:peak step size}}, cosine decay to a tenth, and the weights kept from epoch {{out:transformer-training-curve:epoch kept, the lowest name and description losses added together}} of {{out:training-batches:epochs in the recorded run}}.
- **Every comparison counts the same predictions.** On names, both models predict each name's tokens and its end, against [chapter 3](#counting-further-back)'s names-only baseline, the stronger one for names. On descriptions, a 4-gram trained on the same texts scores the same tokens, with the same text before them.
- **On the validation names, the transformer alone roughly ties the 4-gram baseline, and mixed half and half with it scores {{out:transformer-on-names:validation perplexity on names, transformer share 0.5}},** the best on names in this book so far. The mix is the model the book uses for autocomplete, replacing chapter 5's mix of the window model and the counts.
- **From this chapter on, models are also measured on the validation descriptions.** There the transformer beats the baseline alone, {{out:transformer-on-descriptions:transformer, validation perplexity on descriptions}} against {{out:transformer-on-descriptions:4-gram baseline, validation perplexity on descriptions}}, by winning where the counts haven't seen the context, and the mix scores {{out:transformer-on-descriptions:half and half, validation perplexity on descriptions}}.
- **At this scale, new text is the cheapest gain, width the largest at a price, and repetition helps only for a few passes.** The recorded model stays at width {{out:transformer-parameters:width}}, because every example from [chapter 6](#attention) on reads it and the examples have to run in seconds on a laptop; a wider one would score better.
