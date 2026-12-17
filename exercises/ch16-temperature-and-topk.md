# Chapter 16: Temperature and Top-k: Exercises

Read the chapter online: https://jackluu.io/book/section-5-generation/ch16-temperature-and-topk/

## Try It

Run `src/examples/ch16_explore_temp.py` at `temperature=0.1`. Notice how dividing logits by `0.1` (multiplying gaps by `10x`) makes sampling behave almost identically to Chapter 15's greedy loop:

```console
$ python src/examples/ch16_explore_temp.py
--- Prompt: 'JULIET:\n' ---
Generating with T=0.1...
JULIET:
I will the shall the shall be the son th...
```

## Check Your Understanding

1. Mathematically, why does dividing logits by `0.1` widen the gap between the top candidate and second place instead of shrinking it?
2. Why do we overwrite rejected tail logits with `-inf` instead of `0.0` before calling `softmax`?
3. What goes wrong if someone zeroes out tail probabilities *after* softmax without renormalizing the vector before calling `multinomial`?

## Assignment

**Assignment 16: Turn up the heat**

**About 15 minutes. You change one number and write no new code.** Work in this chapter's Colab notebook or on your own laptop.

1. **Run it.** Run `src/examples/ch16_explore_temp.py` unchanged and copy the text printed after `JULIET:`.
2. **Change one number.** Locate `temperature=0.1` in `src/examples/ch16_explore_temp.py`, change `0.1` to `2.0`, and run the script again. (The printed banner text `Generating with T=0.1...` is a static string, so ignore the label.)
3. **Compare.** Which run repeats the same short words endlessly, and which run dissolves into invented nonsense clusters?
4. **Explain it.** In two or three plain sentences for a manager, explain why neither extreme (`0.1` nor `2.0`) suits a customer-facing assistant and which direction you would move the dial from each extreme.

**Hand in:** both generated texts, your answers to step 3, and your explanation.
