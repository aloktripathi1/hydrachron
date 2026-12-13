# Go-to-market: dated, cited role history for due diligence

## The job

Before a bank onboards a customer, approves a loan, or a fund closes a deal, an analyst answers questions like:

- Was this person a minister, MP or party official at any point during this period? (politically exposed person screening)
- Who chaired, owned or directed this company when the contract was signed?
- Did this director sit on the board of that counterparty at the same time? (connected parties, conflicts of interest)

Today that means reading profiles, filings and news, working out date ranges by hand, and writing up a memo with
sources. The facts change: someone who left office last month is in a different risk category from someone in office.

## Why existing tools fall short

- **Screening lists** (watch-list and PEP databases) give a flag and a category, not the dated history and the source
  sentence an auditor asks for. Coverage outside the big markets is thin.
- **Chat-with-documents / vector RAG** returns the paragraph that looks right. It does not compute whether 2019 falls
  inside a 2015-2021 term, and it will happily answer from the wrong year. On TimeQA, that is exactly where it fails.

## What Tenure does

Ingest the documents a team already relies on (profiles, filings, gazettes, news), build a timeline per person and
company, and answer "who held what, when" with:

1. the answer,
2. the path (person, role, organization, valid from/to),
3. the source quote with character offsets,
4. an explicit "nothing held then" when the record has no matching period, instead of a guess.

## Who pays

| Segment | Pain | Buyer |
|---|---|---|
| Banks, NBFCs, fintechs (KYC/AML) | PEP and connected-party checks at onboarding and periodic review | Head of compliance / AML ops |
| Due-diligence and investigations firms | Background reports billed per subject, hours of manual timeline work | Practice lead |
| Law firms (M&A, disputes) | Officer and ownership history at a date | Knowledge / litigation support |
| Newsrooms, OSINT teams | Who was connected to whom, when | Investigations editor |

## Pricing hypotheses (to validate)

- Per check (API): priced below the analyst time it replaces for a single subject timeline.
- Per seat for investigation teams, with private document ingestion.
- Enterprise: on-premise HydraDB (object storage keeps the graph cheap to host per client).

## What to validate this week

Three to five conversations with compliance analysts: how many subjects per week, minutes per subject today, which
sources they trust, and whether a sourced, dated answer is accepted in their audit file as is.
