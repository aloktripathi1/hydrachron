i built a thing that remembers when things stopped being true

rag has a blind spot and it took me a hackathon to see it clearly.

ask a vector database "which team did this footballer play for between april 1987 and november 1988" and it finds the paragraph that smells right. a paragraph about his career. maybe the wrong player with a similar bio. it hands that to an llm, and the llm has to do the date math in its head. that is the part llms are worst at.

so i built hydrachron. the tagline is "every head remembers when". (the hydra had a lot of heads. get it.)

how it works, in one breath: every wikipedia page goes through one extraction call that writes down stints. who, what relation, which object, start, end, and the quote that proves it. those become edges in a graph (selfgraph, the open source graph layer from the hydradb folks), and each edge knows when it started and when it stopped. then a question is just a graph read: this person, this relation, this window. the graph hands back what overlaps. no similarity search, no llm date arithmetic.

the benchmark is timeqa, hard mode, the official test split. 3,078 questions over 749 real wikipedia pages. the hard questions never repeat the dates in the text. the page says "played for port until 1989" and the question says "between april 1987 and november 1988". about 15% of the questions have no answer at all.

two stories about where the graph should earn it. these are mechanisms shown on an example from the unit tests, not measured error counts. the measured counts go in the results section once the test run is in:

story one, the stint that ended. a page says he joined a club in 1985 and left in 1989. a vector search for "1991" still happily returns that paragraph, because the embedding does not know a stint is a closed interval. in the graph the stint ends in january 1989, so the range read for 1991 simply does not return it. what it returns instead is the second stint at the same club, which the rag context missed because it lived in another paragraph.

story two, the question with no answer. when the graph knows three stints for a person and none overlaps the window, it does not guess. it says nothing held then, and shows you the timeline as proof. rag has to be talked into refusing. the llm sees a context full of plausible dates and picks one.

the same graph is a due diligence tool. "was this person a director at any point while the deal happened" is a window query, and "who else sat on that board in 2005" is a co-tenure query across every document. the demo has both, plus a kyc mode.

how i kept it honest:

- same text for everyone: the 749 pages, split into timeqa's own 20,557 passages
- same model for every system, and it is a cheap one: mistral small 3.2 on openrouter, picked from the live price list to fit a 2 dollar budget
- same prompt, same top 8 passages, same scoring code, copied verbatim from the timeqa repo
- tuned on 300 seeded dev questions only. test ran once. i did not look at test errors and change code
- a hard spend cap in the llm wrapper. cached calls are free, and the running total prints after every system
- the gold annotated graph is reported as a ceiling, never as the result. it scores 98.2 em, which tells you the graph read and the abstain rule are sound when the graph is right. the gap to the real system is extraction error

results table (official test split, 3,078 questions, em with 95% bootstrap ci):

| system | em | abstain recall | $/question |
|---|---|---|---|
| vector rag | [fill from results/test/RESULTS.md] | | |
| hybrid rag (bm25 + dense + rerank) | [fill] | | |
| hydrachron | [fill] | | |
| gold graph (ceiling, not a result) | 98.2 | 96.6 | 0 |

the paired mcnemar p-value of hydrachron against the best baseline goes right under that table, plus the one-off build cost spread over all questions.

what i did not do: i could not run the hydradb node on my machine (no docker, no root), so every number is on embedded kuzu through the same selfgraph store interface. the config switch is one line. also timeqa is wikipedia, not a kyc file, and 28% of it is sports. i say that in the readme too.

code, the demo, and `make eval` so you can rerun every number: github.com/aloktripathi1/tenure
