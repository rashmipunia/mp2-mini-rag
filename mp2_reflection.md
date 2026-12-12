# MP2 Reflection

## Corpus: why I used my own

I used the sales brochure of LIC's Jeevan Utsav (Plan 771), split into 6 PDF parts, instead of the Sherlock Holmes summaries. This is the same plan I used in Mini-Project 1.

I wanted to learn how to extract data from a PDF, and to see on my own documents what kind of chunking is appropriate. I know these documents well, so I can tell when an answer is right or wrong. The brochure also has text, number details and calculations between figures (slabs, percentages, tables), so it gave me a better way to judge the analysis than a story corpus. Because I wanted to practise the Week 8 parsing step, I kept the original PDFs and parse them with PyMuPDF inside the pipeline, instead of converting them to `.txt` first.

## What worked

- **Source match was 5/5:** 2/2 predefined and 3/3 of my own questions. Every answer was cited with the brochure part, section and page.
- **Q2 (grace period) was fully accurate:** 30 days for yearly, half-yearly and quarterly modes, 15 days for monthly, and the policy lapses after that. 4/4 facts matched.
- **Q4 (policy loan) was the best part.** The answer needed two chunks: the loan condition on p.17 and the 9.5% interest rate on p.18. The system retrieved both and combined them correctly (3/3 facts).
- **Q5 chose the right table.** The brochure has two almost identical paid-up income tables, one for Option I (p.14) and one for Option II (p.15). It ranked the Option I table first (score 0.768 vs 0.676), put Rs 3,50,000 in the 6% slab, calculated Rs 21,000 a year, and said the income starts from the year given in Table 1.

## What didn't work

- **Q3 came out wrong because of flattened tables.** The brochure says the maximum Basic Sum Assured is "No Limit", but the answer said Rs 24,00,000. That number comes from a second table about multiples of Rs 25,000 / Rs 1,00,000, whose columns became one line of text after parsing. I knew flattened tables might cause problems. The worst part is that the answer came with a correct, strong reference (Part 1, p.3), which made it look 100% believable.
- **Q1 was only half answered.** It also needed 2 chunks: the "13th policy year" from Table 1 (p.6) and the "10% of Basic Sum Assured" from p.5. Only the table chunk came into the top 3, so it answered from the table and missed the 10% part (1/2 facts).
- **PII scrubbing masked numbers that matter.** While building, the class PHONE regex treated amounts in the benefit-illustration tables as phone numbers and masked them with `<PHONE>` in 14 of the 135 chunks. I added a rule that a number sitting between other numbers is a table figure, which brought it down to 1 chunk. Even then, that one chunk was the IRDAI toll-free helpline, a public number, so when I asked for it the system said "I don't have that information." In a document where numbers matter this much, this should not happen.

## What I'd change (for the capstone)

- **Bigger chunks and better parsing are the top priority,** so that tables keep their rows and columns and an answer is not split across chunks the way Q1 and Q3 were.
- **Implement hybrid BM25 + vector search (W9),** so exact terms and numbers like "10%", "No Limit" or "bonus" are found even when semantic search ranks them lower.
- **Implement PII scrubbing properly for this domain:** keep amounts and public helpline numbers, and only mask real personal data.

## One surprise

Tables behave very differently from plain text. Q4 combined 2 text chunks and gave the right answer. Q1 also needed 2 chunks, one of which was a table, and it failed to put them together. In the same way, the PII regex treated table numbers as phone numbers. In both cases the problem was the table.

## Numbers

| Measure | Result |
|---|---|
| Corpus | 6 PDFs, 135 chunks (1 image-only cover page skipped) |
| Source match | 5/5 |
| Answers | 3 correct (Q2, Q4, Q5), 1 partial (Q1), 1 wrong (Q3) |
| PII | 1/135 chunks scrubbed in the final run (14 table chunks before the domain rule) |
| Latency | 2.2–2.7 s per question (median 2.5 s in `validate`) |
| Cost | about $0.0008 for the 5 answers; the whole project under $0.01 |

## Validate output

Run on Vocareum, 12 Dec 2026 (`python mp2_rag.py validate | tee mp2_validation.txt`):

```
  Validating 2 questions from predefined_questions.jsonl…

  ✓ q1_income_start_year
      Q: For a Jeevan Utsav policy with a 10-year premium paying term, from which policy year does the Regular Income Benefit start, and how much is paid each year?
      Cited: 01_overview_eligibility.pdf, 02_benefits_riders.pdf
      Expected: 02_benefits_riders.pdf
      Facts matched: 1/2
      Latency: 2504ms

  ✓ q2_grace_period_lapse
      Q: How long is the grace period for paying premiums, and what happens if the premium is still not paid after it ends?
      Cited: 03_premiums_revival_paidup.pdf
      Expected: 03_premiums_revival_paidup.pdf
      Facts matched: 4/4
      Latency: 2675ms

  Source-match: 2/2

  Validating 3 questions from learner_questions.jsonl…

  ✓ q3_sum_assured_limits
      Q: What are the minimum and maximum Basic Sum Assured allowed under LIC's Jeevan Utsav?
      Cited: 01_overview_eligibility.pdf
      Expected: 01_overview_eligibility.pdf
      Facts matched: 1/2
      Latency: 2194ms

  ✓ q4_policy_loan_rules
      Q: When can a policyholder take a loan under Jeevan Utsav, and what loan interest rate applies to loans sanctioned between 1st May 2024 and 30th April 2025?
      Cited: 04_surrender_loan_freelook.pdf
      Expected: 04_surrender_loan_freelook.pdf
      Facts matched: 3/3
      Latency: 2431ms

  ✓ q5_paidup_income_option1
      Q: Under Option I (Regular Income Benefit), if a policy becomes paid-up with a Paid-up Sum Assured of Rs 3,50,000, what yearly income is payable and from when does it start?
      Cited: 03_premiums_revival_paidup.pdf, 04_surrender_loan_freelook.pdf
      Expected: 03_premiums_revival_paidup.pdf
      Facts matched: 1/2
      Latency: 2511ms

  Source-match: 3/3
```

Note: "Source match ✓" only checks the cited file. Q3 is ✓ even though its answer is wrong, which is why I also checked every answer by hand against the brochure (full answers in `mp2_qa_pairs.md`).
