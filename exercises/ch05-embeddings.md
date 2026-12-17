# Chapter 5: Embeddings: Exercises

Read the chapter online: https://jackluu.io/book/section-1-foundations/ch05-embeddings/

## Try It

In `src/ch04_embeddings.py`, append a sixth valid ID (`0` to `64`) to both rows of `token_ids` and set `T = 6`. The output tensor grows from `[2, 5, 128]` to `[2, 6, 128]`, while total embedding parameters remain fixed at `24,704` (`8,320 + 16,384`).

**In Business**
Learned vector spaces power modern enterprise search and Retrieval-Augmented Generation (RAG) alongside language modeling. Because phrases with similar meaning land near each other in embedding coordinates, a company knowledge search for *"broken laptop display"* retrieves helpdesk tickets titled *"cracked monitor replacement"* even when the two texts share zero keywords.

**Watch Out**
`nn.Embedding(65, 128)` holds valid rows `0` through `64`, and `nn.Embedding(128, 128)` holds positions `0` through `127`. Passing token ID `65` or feeding a 129-token sequence without cropping triggers an immediate index-out-of-range crash.

## Check Your Understanding

1. Why would feeding raw integer token IDs (`A=13`, `Z=38`) directly into weighted sums mislead a neural network?
2. Why can a Transformer not tell `"dog bites man"` apart from `"man bites dog"` without positional embeddings?
3. Does doubling batch size `B` from `2` to `64` change the number of parameters inside `token_emb`? Why or why not?

## Discussion Questions

1. In Figure 5.5, characters used in interchangeable contexts migrated into nearby regions of the learned embedding map without human labels. When word or subword embeddings train on decades of historical workplace or web text, how can social stereotypes become encoded directly into geometric proximity, and why does deleting one sensitive keyword fail to remove that geometry?
2. Our architecture adds each 128-number token vector directly to a 128-number positional vector (`tok_emb + pos_emb`) instead of concatenating them into 256 numbers. Why might mixing identity and slot coordinates by addition create interference in 2 dimensions yet remain separable across 128 or 4,096 dimensions?
3. Learned positional embeddings allocate a fixed lookup table of `block_size` rows (`0` through `127`). If a legal team asks a model trained on 4,000-token contracts to review a 25,000-token merger agreement, why can an engineer not simply append fresh uninitialized rows to `pos_emb` at deployment time?

## Assignment

**Assignment 5: Bigger ID, bigger numbers?**

**About 15 minutes. You change one number and write no new code.** Work in this chapter's Colab notebook or on your own laptop.

1. **Run it.** Run `src/ch04_embeddings.py` unchanged and copy the `First token's embedding` line showing the first 8 of 128 coordinates.
2. **Change one number.** Find `token_ids = torch.tensor([[3, 14, 7, 2, 50], [10, 22, 45, 1, 8]])`, replace the initial `3` with `38`, and run the script again.
3. **Compare.** Did the eight coordinates change? Are they systematically larger because `38` is more than twelve times `3`? Did any tensor shape or parameter total under `--- Summary ---` change?
4. **Explain it.** In two or three plain sentences for a manager, explain how an embedding table uses a token ID and why the numeric magnitude of the ID does not make its vector larger.

**Hand in:** both `First token's embedding` lines, your answers to step 3, and your explanation.
