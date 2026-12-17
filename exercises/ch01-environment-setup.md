# Chapter 1: Environment Setup: Exercises

Read the chapter online: https://jackluu.io/book/section-1-foundations/ch01-environment-setup/

## Check Your Understanding

1. Why do data science and engineering teams use a virtual environment for each project?
2. How can you tell at a glance in the terminal whether your virtual environment is active?
3. Why does `download_data.py` check a cryptographic fingerprint on the training text?

## Discussion Questions

1. Suppose a teammate reports a strong experimental result and shrugs off discrepancies by saying "it works on my laptop." Which hidden differences in package versions, active environments, or input files could invalidate their conclusion when the code runs on a production server?
2. Pinning an exact library version such as `torch==2.6.0` protects reproducibility today, whereas freezing dependencies indefinitely leaves security fixes and speed improvements behind. How should an analytics team balance strict reproducibility against upgrading libraries over a multi-year project?
3. If an outside vendor delivers a pre-cleaned text corpus with no cryptographic fingerprint and no provenance log, what operational and scientific risks does an organization accept before training even starts?

## Assignment

**Assignment 1: Read your setup check**

**About 15 minutes. You run one script and write no code.** Work in this chapter's Colab notebook or on your own laptop.

1. **Run it.** Execute `src/ch00_setup_check.py` as it comes and copy the printed output.
2. **Read it.** Count the `[OK]` lines and write a short phrase beside each one stating what condition it verified.
3. **Compare.** Compare your output with Step 8 above. Which version numbers differ on your machine, and which numbers match identically?
4. **Explain it.** In two or three plain sentences for a project manager, explain why a team runs an automated environment check before trusting any model results.

**Hand in:** your output, your note on each `[OK]` line, your answers to step 3, and your explanation.
