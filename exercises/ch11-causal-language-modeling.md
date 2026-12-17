# Chapter 11: Causal Language Modeling: Exercises

Read the chapter online: https://jackluu.io/book/section-3-the-transformer/ch11-causal-language-modeling/

## Try It

`src/examples/ch11_loss_demo.py` isolates three two-choice scenarios (`'A'` vs. `'B'`, where `'A'` is right) so you can watch confidence drive loss directly:

```python
target = torch.tensor([0])
logits_right = torch.tensor([[2.0, 0.0]])
loss_right = F.cross_entropy(logits_right, target)
```

```console
$ python src/examples/ch11_loss_demo.py
Scenario 1: Guessing blindly (50% / 50%)
Loss: 0.6931

Scenario 2: Confident and right (88% for 'A')
Loss: 0.1269

Scenario 3: Confident and wrong (88% for 'B')
Loss: 2.1269
```

In `src/examples/ch11_loss_demo.py`, raise `logits_right` from `[[2.0, 0.0]]` to `[[5.0, 0.0]]` and re-run. Confidence on `'A'` climbs above 99.3%, pulling cross-entropy loss all the way down to `0.0067`.

**In Business**
Cross-entropy loss (often reported in exponentiated form as *perplexity*, $e^{\text}$) is the universal yardstick teams use to compare domain models on held-out company documents. A lower validation loss on your organization's legal or support archive proves quantitatively that the model finds your domain's phrasing less surprising.

**Watch Out**
PyTorch's `F.cross_entropy` expects a 2D prediction table `[N, vocab_size]` paired with a 1D target list `[N]`, not a 3D `[B, T, vocab_size]` tensor, and it already computes `softmax` internally. Always flatten `B * T` rows with `.view(-1, vocab_size)` and pass raw **logits** (never already-softmaxed probabilities!) into `F.cross_entropy`.

## Check Your Understanding

1. For the four-character sequence `"DATA"` (`T = 4`), what are the three-character input `x` and target `y`?
2. Why should you never apply `F.softmax` manually before handing scores to `F.cross_entropy`?
3. If a language model uses a 50,000-subword BPE vocabulary instead of 65 characters, will its untrained starting loss be higher or lower than `4.17`? Why (`ln(50000)`)?

## Assignment

**Assignment 11: One number, two lists**

**About 15 minutes. You change one number and write no new code.** Work in this chapter's Colab notebook or on your own laptop.

1. **Run it.** Run `src/ch10_causal_lm.py` unchanged and copy the three lines `Sequence`, `Input  x`, and `Target y`.
2. **Change one number.** Locate `example_ids = torch.tensor([20, 17, 30, 30, 33, 1, 35, 53, 56, 30])`, replace `1` in the middle with `50`, and run the script again.
3. **Compare.** Does `50` appear at the same index in `Input  x` and `Target y`? Which number in `Input  x` sits directly above `50` in `Target y`? Which end of `Sequence` is dropped from `Input  x`, and which end is dropped from `Target y`?
4. **Explain it.** In two or three plain sentences for a manager, explain how shifting one sequence by one slot lets raw text supply both practice prompts and answer keys simultaneously.

**Hand in:** both three-line sets, your answers to step 3, and your explanation.
