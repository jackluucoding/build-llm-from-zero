# Chapter 15: Greedy and Sampling: Exercises

Read the chapter online: https://jackluu.io/book/section-5-generation/ch15-greedy-and-sampling/

## Try It

`src/examples/ch15_different_prompts.py` tests how different opening speaker cues (`"KING:\n"` vs. `"JULIET:\n"`) steer the exact same trained weights down distinct stylistic paths:

```python
print(generate_sample(model, "KING:\n", encode_fn, decode_fn, cfg, 50))
print(generate_sample(model, "JULIET:\n", encode_fn, decode_fn, cfg, 50))
```

```console
$ python src/examples/ch15_different_prompts.py
--- Prompt: 'KING:\n' ---
KING:
My mine gore to kink on Villence,
For my love grin

--- Prompt: 'JULIET:\n' ---
JULIET:
What reason this bagainVain, I will evers,
As do p
```

## Check Your Understanding

1. Why does picking the locally highest-probability character on every step cause repetitive loops?
2. Which PyTorch function draws a token ID randomly according to a probability vector?
3. Why does the generation loop slice `logits[:, -1, :]` instead of using all `T` rows of `logits`?

## Assignment

**Assignment 15: Which half changes**

**About 15 minutes. You change one number and write no new code.** Work in this chapter's Colab notebook or on your own laptop.

1. **Run it.** Run `src/ch14_generate_greedy.py` unchanged and copy both the `GREEDY` passage and the `SAMPLING` passage.
2. **Change one number.** Find `torch.manual_seed(42)` inside `src/ch14_generate_greedy.py`, change `42` to any other integer, and run the script again.
3. **Compare.** Which passage changed completely, and which passage stayed identical character for character? Which repeated words show the greedy loop most clearly?
4. **Explain it.** In two or three plain sentences for a manager, state which decoding rule you would select for an automated compliance workflow requiring reproducible results and what trade-off comes with that choice.

**Hand in:** both pairs of passages, your answers to step 3, and your explanation.
