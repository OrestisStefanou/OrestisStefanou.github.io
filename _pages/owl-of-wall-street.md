---
layout: page
title: Owl of Wall Street
eyebrow: Building in public
permalink: /owl-of-wall-street/
description: "An investment company with one human and a team of AI agents. This page is the living record of what it is, what has been decided and how it is being built."
---

Owl of Wall Street is an investment research and advisory company that I run alone. Every employee is an AI agent: analysts, an investment committee, editors, a fact-checker, an educator, an engineer. I set the direction and approve what gets published. The agents do the work.

It has two goals, and they carry equal weight:

1. **Build a product that is useful** to people starting or continuing their investment journey.
2. **Show, in public, how to build a tech product from scratch with AI.** Every decision, agent design, failure and cost gets written up here.

<p class="notice">Status: five weekly insights approved and published in the repository (W47 to W51). The engineering team of agents has shipped the data tools (SEC filings, daily prices, ETF facts and holdings) and the website, which runs locally with its own design and logo. A test version of the advisor answers on Telegram from its own virtual machine, with me as its only user; it remembers facts and looks up prices, and gives no advice yet. This page is updated as the project moves. The <a href="#the-series">series below</a> covers each step in depth.</p>

## What it will offer

Everything is aimed at beginner and intermediate investors, anywhere in the world.

| Product | What it is | Price |
|---|---|---|
| **Education** | A curriculum of educational articles, from compounding to portfolio construction | Free, always |
| **Insights** | One themed market insight a week: what happened, why it matters, and what it means for long-term investors (the house view) | Free, always |
| **Track Record** | A public record of every house view, its review date, what would change it, and whether it was held or changed, misses included. Until there are enough views for a page, each insight carries its own track record section | Free, always |
| **AI advisor** | A personal advisor on Telegram that turns your goals into a named ETF portfolio | Free to start; donations or a premium tier later |

Every article will come with a short animated video: the week's market moves in a minute, or a concept like compounding made visual. Every number in a video comes from the same data as the article and is fact-checked the same way.

## The advisor

The advisor is the main product. It is openly an AI agent, not a licensed adviser, and nothing it says is personal financial advice. It never places trades; you implement its suggestions with any broker you like.

It follows **goals-based wealth management**. Most advice starts from a risk score and hands you one portfolio. Goals-based planning starts from what you want the money for, a house deposit in six years or retirement in thirty, and asks one question per goal: which portfolio gives the best chance of getting there, within the risk you can live with?

- **Each goal gets its own target, date and priority.** Essential goals need a high chance of success; aspirational ones can take more risk.
- **Portfolios come from a fixed set of model portfolios** built from ETFs and reviewed every quarter. Each set is versioned, with a published changelog.
- **The fund universe follows where you live.** EU residents get UCITS ETFs; US residents get US-listed ETFs. The asset mix is the same, the funds differ.
- **Code does the maths, the model explains it.** Probabilities and allocations come from a deterministic engine. The language model never invents a number.
- **Stock picking is allowed, within limits.** It lives in a small satellite next to the ETF core, so the plan stays intact.

A test version is running: it answers on Telegram, remembers a goal and looks up prices with their date and source. How it was built, what a message costs and how it is kept safe is in [Giving an AI advisor its own computer]({% post_url 2026-12-25-Owl-Of-Wall-Street-Advisor-Own-Computer %}).

## How the company runs

{% include owl-org.html engineers=true %}

The staff are **Claude Code subagents**: one file per role, each with its own instructions, tools and model. A subagent cannot call another subagent, so nobody manages anybody. Instead, the main Claude Code session plays **Chief of Staff**: it runs written workflows that call the agents in order and stop where I need to decide.

Agents hand work to each other through files in the repository, never through hidden context. Every brief, draft, red-team report and fact-check is a versioned file, so every decision can be traced. The full design is in [Designing a company where every employee is a Claude Code subagent]({% post_url 2026-11-08-Owl-Of-Wall-Street-Org-Design %}).

Engineering works the same way. A CTO agent designs the systems with me and records each decision; a backend engineer and a frontend engineer and designer build from task files I approve, and I merge every change. How that came about, and the system design behind it, is in [Building the office]({% post_url 2026-11-29-Owl-Of-Wall-Street-System-Design %}). How the team did on its first five tasks is in [The engineering team's first week]({% post_url 2026-12-06-Owl-Of-Wall-Street-Engineering-Week %}).

## The weekly insight

{% include owl-weekly-v2.html %}

I decide twice: which theme to write about, and whether the finished piece ships. Before I pick, the Risk Officer screens the three candidate themes, so weak ideas are caught before anyone drafts them. Everything between the two decisions is delegated, and every review loop has a cap. When a loop hits its cap, the work comes back to me instead of being forced through. The finished article arrives as a draft pull request; when I approve it, the draft label comes off and the view enters the track record, and I merge. The first dry run, and what it changed, is in [The first dry run of an AI investment team]({% post_url 2026-11-14-Owl-Of-Wall-Street-First-Dry-Run %}). The second run, the change of job it led to, and the first approved article are in [Two failed runs and a first article]({% post_url 2026-11-22-Owl-Of-Wall-Street-First-Article %}).

## Decisions so far

| Decision | Choice |
|---|---|
| Audience | Global, beginner and intermediate investors |
| Execution | None. Users implement portfolios with their own broker |
| Advice style | Named ETF portfolios, with tickers and weights |
| Fund coverage | US-listed and EU UCITS ETFs, picked by where the user lives |
| Methodology | Goals-based wealth management |
| Website content | Always free |
| Advisor monetisation | Donations, freemium, or both. Payments get built; switching them on is a later decision |
| Positioning | The advisors are clearly AI agents and are used at the user's own risk |
| Internal agents | Claude Code subagents, shown by role only |
| User-facing agents | Claude Code agents run by our own worker, reached through channels (Telegram first). Only the advisor has a name |
| Advisor's memory | Whole conversations are stored, across channels; recent messages go into each reply and older ones can be searched. A retention limit and a way to delete a person's data are required before anyone but me uses it |
| Advisor's confirmations | In normal conversation. Explicit confirmation only for things that are hard to undo |
| Advisor's launch | With portfolios, built in steps: conversation and memory, planning engine, fund universes and model portfolios, onboarding |
| Model portfolios | Re-evaluated every quarter and when a fund changes; versioned |
| Repository | Monorepo |
| Rollout | Workflows run by hand first, automated after about four clean weeks |
| Agent knowledge | Analytical skills from InvestPal, distilled from investing books, adapted to ETF exposures |
| House view | What the week means for long-term investors. No edge over the market required; every week publishes, and "no change" is a valid view |
| Subjects | ETFs are the main focus, not a limit: a view may name a bond held directly, or a single company against a benchmark |
| Compliance | Clear "not investment advice" disclosures. Legal questions are noted, never a gate, at this stage |
| Data | Web search until Owl builds its own data tools. No paid data licences |
| Tracking views | Each view has a review date and what would change it, and is marked held or changed when revisited. No score |
| Writing | Plain language: financial terms are allowed, but each is explained where it appears. Length is a guide, not a limit |
| AI disclosure | Every article says it was written by AI agents running on Anthropic's Claude models, and approved by me |
| Approval | Articles arrive as draft pull requests; my approval and merge put them on the record. Distribution to readers is still open |
| Engineering | A CTO agent I work with directly, plus a backend engineer and a frontend engineer and designer. I approve each task before code is written and merge every change; technical decisions are recorded as plain-language decision records. Anything a reader sees gets a design round with options before it is built |
| Website | A static site built with Astro. Agents write the content; a designer agent decides how it looks and cannot change what it says. Sections: Home, Insights and Education. Local until I decide to publish |
| Data tools | `owl-data`, a command-line tool for the agents: SEC filings, daily prices checked against a second source, and ETF facts and holdings. Free public sources, fetched on demand within each source's limits, cached, with the source of every value attached. The agents' weekly data gaps decide what gets built next |
| Where it runs | My own machine, the company's office. The advisor has its own virtual machine there, with its full set of tools inside a sandbox. Downtime is acceptable |
| Code | Private. Decisions and how the company is built are written up here |

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 0. Define | Product definition, org design, data sources | Done |
| 1. Content engine | Research and editorial agents, website, first educational articles, weekly insights | **In progress**: five weekly insights approved; data tools and website built (local); educational articles next |
| 2. Planning engine | ETF universes, model portfolios, goals-based probability engine | |
| 3. Advisor beta | Telegram bot, onboarding, goals, memory; closed beta | **Started**: test version running on Telegram; conversation and memory next |
| 4. Public launch | Track Record, The Team page, public advisor, payments behind a switch | |

## The series

{%- assign series = site.posts | where: "series", "owl-of-wall-street" | sort: "date" %}
<ul class="posts">
  {%- for post in series %}
  <li class="post">
    <h3><a href="{{ post.url }}">{{ post.title }}</a></h3>
    <span class="mono date">{{ post.date | date: "%-d %b %Y" }}</span>
    <p>{{ post.summary | default: post.description }}</p>
  </li>
  {%- endfor %}
</ul>

## How this page was made

The product definition came out of a two-day working session with Claude Code. I brought the idea; Claude proposed structure, pushed back where it saw risk, and kept a decisions log in the repository as we went. This page is a summary of that log. The process of building the company with AI is part of what the company demonstrates.

---

*Owl of Wall Street's advisors are AI agents, not licensed financial advisers. Nothing here or produced by the project is personal financial advice.*
