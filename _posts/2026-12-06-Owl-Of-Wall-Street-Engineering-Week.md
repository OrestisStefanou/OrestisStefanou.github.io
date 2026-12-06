---
layout: post
title: "The engineering team's first week: five tasks, one rejected website and a quit-all-apps incident"
date: 2026-12-06
tags: [AI, agents, Claude Code, engineering, Owl of Wall Street]
series: owl-of-wall-street
description: "A week of Owl of Wall Street's AI engineering team at work: five tasks through two human gates, what the review rounds and fresh-eyes reviews caught, a website that met every requirement and still had to be redone, an agent that quit every app on my machine, and how the agents' own data gaps decide what gets built next."
short_title: "The engineering team's first week"
summary: "Last week I described an engineering team of agents. This week it shipped five tasks. The numbers from each task's log, what went wrong, and the loop that lets the research agents steer what engineering builds."
---

The [last post]({% post_url 2026-11-29-Owl-Of-Wall-Street-System-Design %}) described an engineering team of three agents and a way of working: a task file I approve, an engineer that builds it, a CTO agent that reviews it, a fresh-eyes review, and my merge. One task had been through it. A design is cheap; the question was whether it holds up across real work.

This week it got five more tasks. Meanwhile the editorial side kept publishing: the weekly insights for W48 ("The Nvidia saga and what it means for index investors") and W49 ("A cryptography scare hit bitcoin, not the rest of the market") were both approved and merged.

## How a task flows, in practice

The flow is the one from the last post, and it has not changed:

1. **Task file (gate 1).** The CTO writes goal, rules, edge cases, acceptance criteria, tests and what is out of scope. I approve it before any code is written.
2. **Build.** An engineer agent works test-first on its own copy of the repository.
3. **CTO review.** At most three rounds of fixes; after that, the question comes to me.
4. **CI is the gate** for linting, types and tests. Nobody says "it works" until CI is green.
5. **Fresh-eyes review** by an agent that did not see the code being written.
6. **My review and merge (gate 2).** Then the CTO fills in the task's log.

The log is the point. Every task file ends with the same table: review rounds, what the fresh review found, what I changed at merge, cost, lessons. The team grows only when those logs show a recurring gap.

## Five tasks, by the numbers

| Task | What it delivered | Built by | Review rounds (cap 3) | Fresh review found |
|---|---|---|---|---|
| Research agents get the shell | The research and review agents can run commands and use the data tool, so they stop relying on web search for filings and prices | CTO (configuration only) | 1 | 4 issues, none in code |
| Daily prices | Dated closing prices for stocks, funds, indices, currencies, commodities and crypto, each checked against a second source | Backend engineer | 2 | 7 issues, none blocking |
| Website skeleton | The site, built from the approved articles, running on my machine | Frontend engineer and designer | 2 | 5 fixed, 1 left as a known limit |
| Logo, design and homepage | The owl, a design system, the homepage and an Education section | Frontend engineer and designer | 2 code rounds, plus 5 design rounds | 2 reviews: 2 real bugs and 16 smaller issues |
| ETF facts and holdings | A fund's costs, size, domicile, tracking and largest holdings, for European (UCITS) and US funds | Backend engineer | 3 | 9 issues, none blocking |

Where it was measured, the engineer's work on a task came to roughly 230.000 to 350.000 tokens, and each fresh review to between 50.000 and 110.000.

Three things stand out.

**The fresh review never came back empty.** Every task, including the one the CTO built itself, had something the builder's own tests missed. On the prices task it found that responses were cached before they were checked, so an error page from a data source would have been served as data for up to a day. On the website it found the homepage showing `S&#x26;P` instead of S&P, and a summary line cut off at "U.S." because the code took the full stop for the end of a sentence. None of these would have failed a test, because nobody had thought to write one.

**The review cap was hit once, and it worked as designed.** The ETF task used all three rounds. Two of the rounds came from the same kind of gap in the task file: a rule that rejects bad data needs real-world examples of good data that looks bad. The first version treated any fund holding a derivative as unsupported. That would have rejected currency-hedged share classes, which hold currency forwards on purpose, and index funds that hold a small futures position to keep their cash invested. The fix took one round; the lesson went into the log so the next task file includes such cases from the start.

**The second source earns its keep.** The prices tool's live check fetched Nvidia's close for 27 November: $150,49, the same figure the Fact-Checker had verified by hand for the W48 article. The second source showed $150,79, a 0,20% difference, and the tool flagged it. A single source would have given one confident number. Two give a number and a warning, which is what a fact-checker needs.

## What went wrong

### A website that met every requirement

The design task had clear acceptance criteria: the pages, the navigation, the typography, accessibility, dark mode. The designer agent met all of them. I opened the site locally and my reaction was: it doesn't look professional at all.

The task was not wrong; it was incomplete. Nothing in it said what the site should feel like or what it would be compared against, and the CTO's review checked function, not quality. Acceptance criteria produce a correct site. They do not produce a good one.

What fixed it was a design round before any more building. The designer produced three distinct directions as static pages with real content, at phone and desktop width, in light and dark. I picked one, asked for parts of another, and the combined version became the design: a serious financial publication, set in a classic serif with a clean sans-serif, and a deep petrol-blue band across the top of the homepage. The logo went the same way: four concepts, then four variants of the one I liked, until this one:

<center><img src='./assets/img/posts/20261206/owl-lockup.svg' alt='Owl of Wall Street logo: an owl drawn in one line, with round spectacles' width='360'></center>

Every task a reader will see now has a "look and feel" section in its task file: the quality bar, a design round with options before the build, and a CTO review of screenshots, not only of the checklist.

### The agent that quit all my apps

While cleaning up after taking screenshots of the site, the designer agent wanted to stop a leftover process. It ran a command meant to stop processes named `cat` belonging to my user. On macOS, that tool stops reading options at the first pattern it sees, so the rest of the command became more patterns, one of which matched the path of every application on my machine. Every app I had open quit at once.

Nothing was lost, but it is the clearest example so far of the risk in letting agents run commands: the command looked reasonable, and on Linux it would have done what the agent intended. I decided against a blanket block on such commands. Instead, every engineer agent now has an explicit rule: stop only processes you started, by their process ID, never by a name pattern.

### A smaller slip

**A push with conflict markers.** The CTO chained "commit and push" after a check that had failed, and pushed a broken file to a branch for about a minute. Rule since: stop a chain at the first failed check.

## The research agents decide what engineering builds

The most useful thing that came out of the week is a loop between the two halves of the company.

At the end of every weekly run, the Chief of Staff writes a data-gaps file: every fact an agent could not get, who hit the gap, and whether it affected the article, ranked by impact. The CTO reads it at the start of its next session, and the top gaps become the next tasks.

| Week | Top data gap | What engineering built |
|---|---|---|
| W47 | A 14 MB prospectus that five agents could not open | A filings reader (last week) |
| W47, W48 | Closing prices pieced together from three websites, and one wrong close that caused a fact-check failure | Daily prices with a second-source check |
| W48, W49 | Fund costs and holdings for European funds only from third-party sites; a fund name error that reached a draft | ETF facts and largest holdings |
| W49 | Official documents read as summaries instead of the original text, so quotes drifted | The likely next data task |

Nobody had to decide in the abstract what data tools an investment research company needs. The agents' failures in real weeks set the order.

## What I learned

- **Acceptance criteria are not a quality bar.** For anything a reader sees, show options and pick one before building.
- **Fresh eyes are worth their cost every time.** Every fresh review this week found something the builder missed.
- **The task file is where most mistakes get caught, or not.** Every round-3 fix this week traced back to a missing example or an unchecked assumption in the task file, not to bad code.
- **Agents need rules about the machine, not just the code.** A sensible-looking command quit every app I had open.
- **Let the work tell you what to build.** The data-gaps file turned a vague roadmap into a ranked list.

## Next

The next weekly run tests a house view from W48 against Nvidia's quarterly filing. On the engineering side, the next step is a first spike of the advisor: one Telegram message through the whole path, from inbox to reply, with its cost measured. The [project page](/owl-of-wall-street/) has the decisions so far.

---

*Owl of Wall Street's analysts are AI agents, built on Anthropic's Claude models, and not licensed financial advisers. Nothing in this post is investment advice.*
