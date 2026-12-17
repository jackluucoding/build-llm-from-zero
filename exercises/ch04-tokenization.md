# Chapter 4: Tokenization: Exercises

Read the chapter online: https://jackluu.io/book/section-1-foundations/ch04-tokenization/

## Try It

Run `src/examples/ch04_tokenizer_demo.py` to watch business words turn into integer lists. Notice how repeated letters (`'i'` at `47`, `'l'` at `50`) always map to the same ID regardless of where they sit in the word:

```console
$ python src/examples/ch04_tokenizer_demo.py
Demo: Encoding short business phrases
'invoice'       -> [47, 52, 60, 53, 47, 41, 43]
'URGENT!'       -> [33, 30, 19, 17, 26, 32, 2]
'Hello.'        -> [20, 43, 50, 50, 53, 8]
```

**In Business**
Commercial AI APIs bill customers per million tokens, not per page. Because BPE tokenizers compress common English words into single tokens while splitting rare legal citations, non-Latin scripts, or raw JSON keys into many subword fragments, tokenizer efficiency directly governs latency, context capacity, and cloud cost.

**Watch Out**
A character-level vocabulary built solely from Shakespeare contains the digit `'3'` (from *Henry VI, Part 3*) and none of the other digits, emojis, or accented letters. Passing `'2'` or `'@'` into `encode` raises a `KeyError` because that symbol has no row in our 65-item codebook. Production BPE tokenizers avoid unknown-character crashes by falling back to raw UTF-8 byte values (`0` to `255`).

## Check Your Understanding

1. Why must raw text be converted into integer IDs before entering a neural network, and why does `sorted(set(text))` need a fixed ordering?
2. What happens if you ask our 65-character Shakespeare tokenizer to encode the digit `'7'` or an emoji, and how does BPE avoid that failure?
3. Why is evaluating a model only on its training set misleading?

## Discussion Questions

1. Production BPE tokenizers learn merges from their training corpus, so common English words often occupy a single token while words in lower-resource languages, medical codes, or regional dialects split into five or six subword pieces. How does that technical compression gap translate into unequal API bills, higher latency, and effectively shorter memory for certain communities?
2. Cutting a single file sequentially places the first 90% into training and the final 10% into validation. If the final 10% happens to come from a single comedy while the first 90% spans histories and tragedies, how could that split distort your estimate of generalization, and how might careless random splitting across overlapping drafts leak answers into the exam?
3. Suppose a team proposes saving compute by lowercasing all corporate documents and stripping punctuation before tokenization. Which everyday summarization tasks might tolerate that shortcut, and which legal, financial, or technical workflows would fail right away?

## Assignment

**Assignment 4: Same word, new numbers**

**About 15 minutes. You change one word and write no new code.** Work in this chapter's Colab notebook or on your own laptop.

1. **Run it.** Run `src/examples/ch04_tokenizer_demo.py` unchanged and copy the three printed rows.
2. **Change one word.** Locate `"URGENT!",`, change `URGENT` to lowercase `urgent` while keeping the exclamation mark (`"urgent!",`), and run the script again.
3. **Compare.** Which numbers changed in the second row, and which single number stayed identical? Two IDs in your new `"urgent!"` row also appear inside `'invoice'`; which two letters do they stand for?
4. **Explain it.** In two or three sentences for a manager, explain why a tokenizer treats `"URGENT!"` and `"urgent!"` as almost completely unrelated number sequences before training teaches the model how they relate.

**Hand in:** both three-row outputs, your answers to step 3, and your explanation.
