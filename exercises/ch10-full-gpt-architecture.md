# Chapter 10: The Full GPT Architecture: Exercises

Read the chapter online: https://jackluu.io/book/section-3-the-transformer/ch10-full-gpt-architecture/

## Try It

In `src/ch09_gpt_model.py`, add `config.n_layers = 6` right below `config = GPTConfig()` and run the script. Adding two blocks adds `2 x 197,888 = 395,776` parameters (`1,220,608` total) without changing a single input or output tensor shape.

**In Business**
Distinguishing **hyperparameters** (architecture size, context length, vocabulary) from **weights** (the learned numbers inside a trained checkpoint) prevents expensive procurement mistakes. Changing a hyperparameter such as `n_embd` changes matrix dimensions and requires retraining from scratch, whereas updating weights through fine-tuning teaches an existing architecture new domain style without altering its blueprint.

## Check Your Understanding

1. If you feed a sequence of `T = 10` tokens into `GPT`, why does the output carry `10` sets of `65` scores instead of just `1`?
2. What is the difference between a **hyperparameter** (such as `n_layers = 4`) and a **weight**?
3. Why can a negative logit such as `-1.5` never be interpreted directly as a probability without running softmax first?

## Discussion Questions

1. During live generation we inspect only the 65 logits at the final slot (`T - 1`) to pick the next character, yet `GPT.forward` computes logits at all `T` positions. Why is scoring all `T` slots at once a massive efficiency gift during Chapter 13 training while becoming wasted recomputation during naive token-by-token generation?
2. With our 65-character vocabulary, `token_emb` and `lm_head` hold only `8,320` weights each (`2%` of the model). If you kept `n_embd = 128` and swapped in a 100,000-subword vocabulary, how would the parameter balance between embeddings and Transformer blocks flip, and why do many architectures tie `token_emb` and `lm_head` to share one weight matrix?
3. Our untrained `GPT` ran end to end and printed top-five logits (`1.861`, `1.195`, ...) with zero crashes while knowing nothing about language. In traditional software testing, returning well-typed output without throwing an exception often signals success; why is silent statistical nonsense a much harder operational risk to catch in AI deployments?

## Assignment

**Assignment 10: Shorter text, same model**

**About 15 minutes. You change one number and write no new code.** Work in this chapter's Colab notebook or on your own laptop.

1. **Run it.** Run `src/ch09_gpt_model.py` unchanged and copy three lines: `TOTAL`, `Input  shape`, and `Output shape`.
2. **Change one number.** Near the bottom of `src/ch09_gpt_model.py`, locate `B, T = 2, 10`, change `10` to `5` (the length of `"ROMEO"`), and run the script again.
3. **Compare.** Which numbers in `Input  shape` and `Output shape` changed, and which stayed fixed? Did `TOTAL` change? How many sets of 65 logits does the model return per sequence now?
4. **Explain it.** In two or three plain sentences for a manager, explain what the model returns when given a five-character prompt and why feeding a shorter prompt does not shrink the model's parameter count.

**Hand in:** both three-line sets, your answers to step 3, and your explanation.
